//! Unified GIL-free dataset readers (`CogReader`, `ZarrReader`, `StacReader`, `Catalog`,
//! `MosaicReader`) and top-level `open_*` / `read_batch` functions (zero `unsafe`).

use std::sync::Arc;

use cogzilla_catalog::pixel_selection::Selection;
use cogzilla_catalog::{
    CatalogQuery, GeoparquetCatalog, GeoparquetOptions, MosaicJsonCatalog, SceneCatalog,
    is_geoparquet_catalog_uri, load_catalog_json_str, wgs84_bbox_to_3857,
};
use cogzilla_io::ByteStore;
use cogzilla_kernel::{ColormapName, ExprProgram, OutputFormat, ResampleMode};
use cogzilla_tiler::stac::stac_item_from_json;
use cogzilla_tiler::{
    BandSelection, CogReader, DatasetInfo, DatasetReader, MosaicQuery, MosaicReader, OrthoOptions,
    PointOpts, ReadOpts, RenderPlan, RenderStyle, StacReader, TilerContext, TilerError,
    TilerOutputFormat, ZarrOpenOpts, ZarrReader,
};
use cogzilla_tms::{GeoBox, lookup_tms};
use futures_util::stream::{self, StreamExt};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::context::{ContextInner, PyContext, resolve_context};
use crate::error::{catalog_err, io_err, tiler_err, tms_err};
use crate::ffi_buffer::py_buffer_to_bytes;
use crate::geobox::PyGeoBox;
use crate::raster::PyRasterArray;
use crate::store::PyByteStore;
use crate::zonal::{PyTable, py_to_json};

/// Parse a resampling algorithm name (e.g. `"nearest"`, `"bilinear"`, `"cubic"`, `"lanczos"`).
pub fn parse_resample(name: &str) -> PyResult<ResampleMode> {
    match name.to_ascii_lowercase().as_str() {
        "nearest" => Ok(ResampleMode::Nearest),
        "bilinear" => Ok(ResampleMode::Bilinear),
        "cubic" => Ok(ResampleMode::Cubic),
        "cubic_spline" | "cubicspline" => Ok(ResampleMode::CubicSpline),
        "lanczos" => Ok(ResampleMode::Lanczos),
        "average" => Ok(ResampleMode::Average),
        "mode" => Ok(ResampleMode::Mode),
        "gauss" => Ok(ResampleMode::Gauss),
        "rms" => Ok(ResampleMode::Rms),
        "min" => Ok(ResampleMode::Min),
        "max" => Ok(ResampleMode::Max),
        "med" | "median" => Ok(ResampleMode::Med),
        "q1" => Ok(ResampleMode::Q1),
        "q3" => Ok(ResampleMode::Q3),
        "sum" => Ok(ResampleMode::Sum),
        other => Err(PyValueError::new_err(format!(
            "unsupported resample mode '{other}'"
        ))),
    }
}

/// Build [`ReadOpts`] from Python keyword arguments.
pub fn build_read_opts(
    bands: Option<Vec<u16>>,
    expression: Option<&str>,
    resample: &str,
    unscale: bool,
    nodata: Option<f64>,
    ortho_dem: Option<String>,
) -> PyResult<ReadOpts> {
    let selection = if let Some(expr_str) = expression {
        let parts: Vec<&str> = expr_str
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() == 1 {
            let prog = ExprProgram::compile(parts[0])
                .map_err(|e| PyValueError::new_err(format!("invalid expression: {e}")))?;
            BandSelection::Expr(prog)
        } else if parts.len() > 1 {
            let mut progs = Vec::with_capacity(parts.len());
            for p in parts {
                progs.push(
                    ExprProgram::compile(p)
                        .map_err(|e| PyValueError::new_err(format!("invalid expression: {e}")))?,
                );
            }
            BandSelection::ExprMulti(progs)
        } else {
            return Err(PyValueError::new_err("empty expression"));
        }
    } else if let Some(b) = bands {
        BandSelection::Indices(b)
    } else {
        BandSelection::All
    };

    let mut ortho = OrthoOptions::default();
    if let Some(dem_url) = ortho_dem {
        ortho.dem_url = Some(dem_url);
    }

    Ok(ReadOpts {
        bands: selection,
        resample: parse_resample(resample)?,
        unscale,
        nodata_override: nodata,
        return_mask: true,
        ortho,
    })
}

fn build_render_plan(
    info: &DatasetInfo,
    bands: Option<Vec<u16>>,
    expression: Option<&str>,
    format: &str,
    resample: &str,
    rescale: Option<(f32, f32)>,
    colormap: Option<&str>,
    unscale: bool,
    nodata: Option<f64>,
) -> PyResult<RenderPlan> {
    let out_fmt = match format.to_ascii_lowercase().as_str() {
        "auto" => TilerOutputFormat::Auto,
        "png" => TilerOutputFormat::Raster(OutputFormat::Png),
        "jpg" | "jpeg" => TilerOutputFormat::Raster(OutputFormat::Jpeg { quality: 85 }),
        "webp" => TilerOutputFormat::Raster(OutputFormat::Webp { quality: Some(85.0) }),
        "npy" => TilerOutputFormat::Raster(OutputFormat::Npy),
        "tif" | "tiff" | "geotiff" => TilerOutputFormat::GeoTiff(Default::default()),
        "mvt" => TilerOutputFormat::Mvt,
        "geojson" => TilerOutputFormat::GeoJson,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported tile format '{other}'"
            )));
        }
    };
    let cmap = match colormap {
        Some(name) => ColormapName::from_str_opt(name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown colormap '{name}'")))?,
        None => ColormapName::Grayscale,
    };
    let (rmin, rmax) = rescale.unwrap_or((0.0, 255.0));

    let style = if let Some(expr_str) = expression {
        let prog = ExprProgram::compile(expr_str)
            .map_err(|e| PyValueError::new_err(format!("invalid expression: {e}")))?;
        RenderStyle::ExprVm {
            prog,
            rescale: (rmin, rmax),
            colormap: cmap,
        }
    } else if let Some(b) = bands {
        if b.len() == 1 {
            RenderStyle::SingleBand {
                band_1based: b[0],
                rescale: (rmin, rmax),
                colormap: cmap,
            }
        } else if b.len() == 3 {
            RenderStyle::Rgb {
                bands_1based: [b[0], b[1], b[2]],
                rescale_min: [rmin; 3],
                rescale_max: [rmax; 3],
            }
        } else {
            RenderStyle::MultiBand { bands_1based: b }
        }
    } else if info.band_count >= 3 {
        RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [rmin; 3],
            rescale_max: [rmax; 3],
        }
    } else {
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (rmin, rmax),
            colormap: cmap,
        }
    };

    let mut plan = RenderPlan::new(style, out_fmt);
    plan.resample = parse_resample(resample)?;
    plan.unscale = unscale;
    plan.nodata_override = nodata.map(|v| v as f32);
    Ok(plan)
}

fn tile_geobox_for(tms: &str, z: u8, x: u32, y: u32, tile_size: Option<u32>) -> PyResult<GeoBox> {
    let def = lookup_tms(tms)
        .ok_or_else(|| PyValueError::new_err(format!("unknown TileMatrixSet '{tms}'")))?;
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

// ---------------------------------------------------------------------------
// CogReader
// ---------------------------------------------------------------------------

#[pyclass(name = "CogReader")]
#[derive(Clone)]
pub struct PyCogReader {
    pub ctx: ContextInner,
    pub reader: CogReader<PyByteStore>,
}

#[pymethods]
impl PyCogReader {
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        info_to_pydict(py, &self.reader.info())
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
        let reader = self.reader.clone();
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
        let reader = self.reader.clone();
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
        format="png",
        bands=None,
        expression=None,
        resample="bilinear",
        rescale=None,
        colormap=None,
        unscale=false,
        nodata=None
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
    ) -> PyResult<Bound<'py, PyBytes>> {
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        let info = self.reader.info();
        let plan = build_render_plan(
            &info, bands, expression, format, resample, rescale, colormap, unscale, nodata,
        )?;
        let reader = self.reader.clone();
        let out = self
            .ctx
            .run_gil_free(py, async move { reader.render(&gbox, &plan).await }, tiler_err)?;
        Ok(PyBytes::new(py, &out.bytes))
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
        let reader = Arc::new(self.reader.clone());
        self.ctx.run_gil_free(
            py,
            read_batch_async(reader, gboxes, opts, max_concurrency),
            tiler_err,
        )
    }

    #[pyo3(signature = (lon, lat, unscale=false, nodata=None))]
    fn point<'py>(
        &self,
        py: Python<'py>,
        lon: f64,
        lat: f64,
        unscale: bool,
        nodata: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = PointOpts {
            unscale,
            nodata_override: nodata,
            ..PointOpts::default()
        };
        let reader = self.reader.clone();
        let res = self
            .ctx
            .run_gil_free(py, async move { reader.point(lon, lat, &opts).await }, tiler_err)?;
        let d = PyDict::new(py);
        d.set_item("coordinates", res.coordinates.to_vec())?;
        d.set_item("values", res.values)?;
        d.set_item("band_names", res.band_names)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        let info = self.reader.info();
        format!(
            "CogReader(width={}, height={}, bands={})",
            info.width, info.height, info.band_count
        )
    }
}

// ---------------------------------------------------------------------------
// ZarrReader
// ---------------------------------------------------------------------------

#[pyclass(name = "ZarrReader")]
#[derive(Clone)]
pub struct PyZarrReader {
    pub ctx: ContextInner,
    pub reader: Arc<ZarrReader<PyByteStore>>,
}

#[pymethods]
impl PyZarrReader {
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        info_to_pydict(py, &self.reader.info())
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
        let reader = Arc::clone(&self.reader);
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
        nodata=None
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
    ) -> PyResult<PyRasterArray> {
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        let opts = build_read_opts(bands, expression, resample, unscale, nodata, None)?;
        let reader = Arc::clone(&self.reader);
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
        format="png",
        bands=None,
        expression=None,
        resample="bilinear",
        rescale=None,
        colormap=None,
        unscale=false,
        nodata=None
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
    ) -> PyResult<Bound<'py, PyBytes>> {
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        let info = self.reader.info();
        let plan = build_render_plan(
            &info, bands, expression, format, resample, rescale, colormap, unscale, nodata,
        )?;
        let reader = Arc::clone(&self.reader);
        let out = self
            .ctx
            .run_gil_free(py, async move { reader.render(&gbox, &plan).await }, tiler_err)?;
        Ok(PyBytes::new(py, &out.bytes))
    }

    #[pyo3(signature = (
        geoboxes,
        max_concurrency=32,
        bands=None,
        expression=None,
        resample="bilinear",
        unscale=false,
        nodata=None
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
    ) -> PyResult<Vec<PyRasterArray>> {
        let opts = build_read_opts(bands, expression, resample, unscale, nodata, None)?;
        let gboxes: Vec<GeoBox> = geoboxes.into_iter().map(|g| g.inner).collect();
        self.ctx.run_gil_free(
            py,
            read_batch_async(Arc::clone(&self.reader), gboxes, opts, max_concurrency),
            tiler_err,
        )
    }

    fn __repr__(&self) -> String {
        let info = self.reader.info();
        format!(
            "ZarrReader(width={}, height={}, bands={})",
            info.width, info.height, info.band_count
        )
    }
}

// ---------------------------------------------------------------------------
// StacReader
// ---------------------------------------------------------------------------

#[pyclass(name = "StacReader")]
#[derive(Clone)]
pub struct PyStacReader {
    pub ctx: ContextInner,
    pub reader: Arc<StacReader<PyByteStore>>,
}

#[pymethods]
impl PyStacReader {
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        info_to_pydict(py, &self.reader.info())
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
        let reader = Arc::clone(&self.reader);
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
        nodata=None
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
    ) -> PyResult<PyRasterArray> {
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        let opts = build_read_opts(bands, expression, resample, unscale, nodata, None)?;
        let reader = Arc::clone(&self.reader);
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
        format="png",
        bands=None,
        expression=None,
        resample="bilinear",
        rescale=None,
        colormap=None,
        unscale=false,
        nodata=None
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
    ) -> PyResult<Bound<'py, PyBytes>> {
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        let info = self.reader.info();
        let plan = build_render_plan(
            &info, bands, expression, format, resample, rescale, colormap, unscale, nodata,
        )?;
        let reader = Arc::clone(&self.reader);
        let out = self
            .ctx
            .run_gil_free(py, async move { reader.render(&gbox, &plan).await }, tiler_err)?;
        Ok(PyBytes::new(py, &out.bytes))
    }

    #[pyo3(signature = (
        geoboxes,
        max_concurrency=32,
        bands=None,
        expression=None,
        resample="bilinear",
        unscale=false,
        nodata=None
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
    ) -> PyResult<Vec<PyRasterArray>> {
        let opts = build_read_opts(bands, expression, resample, unscale, nodata, None)?;
        let gboxes: Vec<GeoBox> = geoboxes.into_iter().map(|g| g.inner).collect();
        self.ctx.run_gil_free(
            py,
            read_batch_async(Arc::clone(&self.reader), gboxes, opts, max_concurrency),
            tiler_err,
        )
    }

    fn __repr__(&self) -> String {
        format!("StacReader(assets={:?})", self.reader.asset_names)
    }
}

// ---------------------------------------------------------------------------
// Catalog & MosaicReader
// ---------------------------------------------------------------------------

#[pyclass(name = "Catalog")]
#[derive(Clone)]
pub struct PyCatalog {
    pub ctx: ContextInner,
    pub inner: Arc<dyn SceneCatalog>,
    pub uri: String,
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
        let bbox_wgs84 = bbox.unwrap_or([-180.0, -85.051_128_78, 180.0, 85.051_128_78]);
        let bbox_3857 = wgs84_bbox_to_3857(bbox_wgs84);
        let q = CatalogQuery {
            bbox_3857,
            grid: None,
            assets: assets.unwrap_or_default(),
            datetime,
            collections: collections.unwrap_or_default(),
            filter,
            filter_lang: None,
            scan_limit: limit,
            sort_by_datetime: None,
        };
        let cat = Arc::clone(&self.inner);
        let scenes = self
            .ctx
            .run_gil_free(py, async move { cat.query_scenes_3857_async(&q).await }, catalog_err)?;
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

#[pyclass(name = "MosaicReader")]
#[derive(Clone)]
pub struct PyMosaicReader {
    pub ctx: ContextInner,
    pub reader: Arc<MosaicReader<PyByteStore, dyn SceneCatalog>>,
}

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
        catalog: &PyCatalog,
        assets: Option<Vec<String>>,
        pixel_selection: &str,
        filter: Option<String>,
        datetime: Option<String>,
        collections: Option<Vec<String>>,
        max_scenes: usize,
        ctx: Option<&PyContext>,
    ) -> PyResult<Self> {
        let sel = Selection::parse(&pixel_selection.to_ascii_lowercase()).ok_or_else(|| {
            PyValueError::new_err(format!("unknown pixel_selection '{pixel_selection}'"))
        })?;
        let context = match ctx {
            Some(c) => c.inner.clone(),
            None => catalog.ctx.clone(),
        };
        let tiler = context.tiler().map_err(PyValueError::new_err)?;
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
            Arc::clone(&catalog.inner),
            query,
        ));
        Ok(Self {
            ctx: context,
            reader,
        })
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        info_to_pydict(py, &self.reader.info())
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
        let reader = Arc::clone(&self.reader);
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
        nodata=None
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
    ) -> PyResult<PyRasterArray> {
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        let opts = build_read_opts(bands, expression, resample, unscale, nodata, None)?;
        let reader = Arc::clone(&self.reader);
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
        format="png",
        bands=None,
        expression=None,
        resample="bilinear",
        rescale=None,
        colormap=None,
        unscale=false,
        nodata=None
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
    ) -> PyResult<Bound<'py, PyBytes>> {
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        let info = self.reader.info();
        let plan = build_render_plan(
            &info, bands, expression, format, resample, rescale, colormap, unscale, nodata,
        )?;
        let reader = Arc::clone(&self.reader);
        let out = self
            .ctx
            .run_gil_free(py, async move { reader.render(&gbox, &plan).await }, tiler_err)?;
        Ok(PyBytes::new(py, &out.bytes))
    }

    #[pyo3(signature = (
        geoboxes,
        max_concurrency=32,
        bands=None,
        expression=None,
        resample="bilinear",
        unscale=false,
        nodata=None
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
    ) -> PyResult<Vec<PyRasterArray>> {
        let opts = build_read_opts(bands, expression, resample, unscale, nodata, None)?;
        let gboxes: Vec<GeoBox> = geoboxes.into_iter().map(|g| g.inner).collect();
        self.ctx.run_gil_free(
            py,
            read_batch_async(Arc::clone(&self.reader), gboxes, opts, max_concurrency),
            tiler_err,
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "MosaicReader(pixel_selection='{}', assets={:?})",
            self.reader.query.pixel_selection.name(),
            self.reader.query.assets
        )
    }
}

// ---------------------------------------------------------------------------
// Top-level open_* and read_batch functions
// ---------------------------------------------------------------------------

/// Open a Cloud Optimized GeoTIFF from a URL, local path, or zero-copy Python buffer
/// (`bytes`, `bytearray`, `memoryview`).
#[pyfunction]
#[pyo3(signature = (url_or_bytes, ctx=None))]
pub fn open_cog(
    py: Python<'_>,
    url_or_bytes: &Bound<'_, PyAny>,
    ctx: Option<&PyContext>,
) -> PyResult<PyCogReader> {
    let context = resolve_context(ctx)?;
    if let Ok(uri) = url_or_bytes.extract::<String>() {
        let tiler = context.tiler().map_err(PyValueError::new_err)?;
        let reader = context.run_gil_free(
            py,
            async move { CogReader::open(tiler, &uri).await },
            tiler_err,
        )?;
        Ok(PyCogReader {
            ctx: context,
            reader,
        })
    } else {
        // Zero-copy Python buffer -> MemoryByteStore via PyBuffer<u8> + Bytes::from_owner!
        let bytes = py_buffer_to_bytes(url_or_bytes)?;
        let mem_uri = "memory://cogzilla_py_buffer.tif";
        let py_store = PyByteStore::from_memory_bytes(mem_uri, bytes);
        let mem_tiler = Arc::new(TilerContext::new(py_store, 64 * 1024 * 1024));
        let reader = context.run_gil_free(
            py,
            async move { CogReader::open(mem_tiler, mem_uri).await },
            tiler_err,
        )?;
        Ok(PyCogReader {
            ctx: context,
            reader,
        })
    }
}

/// Open a Zarr v2/v3, Kerchunk, or Icechunk dataset.
#[pyfunction]
#[pyo3(signature = (url, variable=None, group=None, ctx=None))]
pub fn open_zarr(
    py: Python<'_>,
    url: String,
    variable: Option<String>,
    group: Option<String>,
    ctx: Option<&PyContext>,
) -> PyResult<PyZarrReader> {
    let context = resolve_context(ctx)?;
    let tiler = context.tiler().map_err(PyValueError::new_err)?;
    let reader = context.run_gil_free(
        py,
        async move {
            let opts = ZarrOpenOpts::default();
            ZarrReader::open(
                &tiler.store,
                &tiler.zarr_caches,
                tiler.gpu.clone(),
                Some(Arc::clone(&tiler.stats)),
                &url,
                variable.as_deref(),
                group.as_deref(),
                &opts,
            )
            .await
        },
        tiler_err,
    )?;
    Ok(PyZarrReader {
        ctx: context,
        reader,
    })
}

/// Open a STAC Item from a URL/path or Python `dict`.
#[pyfunction]
#[pyo3(signature = (item_url_or_dict, assets=None, expression=None, nodata=None, ctx=None))]
pub fn open_stac(
    py: Python<'_>,
    item_url_or_dict: &Bound<'_, PyAny>,
    assets: Option<Vec<String>>,
    expression: Option<String>,
    nodata: Option<f32>,
    ctx: Option<&PyContext>,
) -> PyResult<PyStacReader> {
    let context = resolve_context(ctx)?;
    let tiler = context.tiler().map_err(PyValueError::new_err)?;
    let req_assets = assets.unwrap_or_default();

    let reader = if let Ok(uri) = item_url_or_dict.extract::<String>() {
        context.run_gil_free(
            py,
            async move {
                StacReader::open(tiler, &uri, &req_assets, expression.as_deref(), nodata).await
            },
            tiler_err,
        )?
    } else {
        let json_val = py_to_json(py, item_url_or_dict)?;
        let item = Arc::new(stac_item_from_json(&json_val, "memory://stac_item.json"));
        context.run_gil_free(
            py,
            async move {
                StacReader::from_item(tiler, item, &req_assets, expression.as_deref(), nodata).await
            },
            tiler_err,
        )?
    };
    Ok(PyStacReader {
        ctx: context,
        reader: Arc::new(reader),
    })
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
    let (cog_store, tiler) = context.current_tiler().map_err(PyValueError::new_err)?;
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
            load_catalog_json_str(text).map_err(PyValueError::new_err)?
        }
    };

    Ok(PyCatalog {
        ctx: context,
        inner: catalog,
        uri: url,
    })
}

/// Concurrent Rust-side batch reader: reads a list of `GeoBox`es from a reader (or a list of
/// `(reader, geobox)` pairs) in a single GIL-free call.
#[pyfunction]
#[pyo3(signature = (
    reader,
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
pub fn read_batch(
    py: Python<'_>,
    reader: &Bound<'_, PyAny>,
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

    if let Ok(cog) = reader.extract::<PyRef<'_, PyCogReader>>() {
        cog.ctx.run_gil_free(
            py,
            read_batch_async(Arc::new(cog.reader.clone()), gboxes, opts, max_concurrency),
            tiler_err,
        )
    } else if let Ok(zarr) = reader.extract::<PyRef<'_, PyZarrReader>>() {
        zarr.ctx.run_gil_free(
            py,
            read_batch_async(Arc::clone(&zarr.reader), gboxes, opts, max_concurrency),
            tiler_err,
        )
    } else if let Ok(stac) = reader.extract::<PyRef<'_, PyStacReader>>() {
        stac.ctx.run_gil_free(
            py,
            read_batch_async(Arc::clone(&stac.reader), gboxes, opts, max_concurrency),
            tiler_err,
        )
    } else if let Ok(mosaic) = reader.extract::<PyRef<'_, PyMosaicReader>>() {
        mosaic.ctx.run_gil_free(
            py,
            read_batch_async(Arc::clone(&mosaic.reader), gboxes, opts, max_concurrency),
            tiler_err,
        )
    } else {
        Err(PyValueError::new_err(
            "reader must be a CogReader, ZarrReader, StacReader, or MosaicReader",
        ))
    }
}
