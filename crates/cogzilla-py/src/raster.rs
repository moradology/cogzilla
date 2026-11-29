//! [`PyRasterArray`] wrapping `Arc<RasterBuffer>` with zero-copy NumPy, DLPack,
//! `to_torch()`, `to_xarray()`, and GIL-free `to_cog_bytes()` (zero `unsafe`).

use std::sync::Arc;

use cogzilla_kernel::geotiff::{GeoTiffCompression, GeoTiffPredictor, GeoTiffWriteOptions};
use cogzilla_tiler::{
    RasterBuffer, RasterPlanes, RasterStorage, RenderPlan, RenderStyle, TilerOutputFormat,
    encode_raster_buffer,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::dlpack::{K_DL_CPU, raster_buffer_to_dlpack};
use crate::error::tiler_err;
use crate::ffi_buffer::{raster_band_to_numpy, raster_buffer_to_numpy, raster_mask_to_numpy};
use crate::geobox::{PyGeoBox, format_crs};

/// Zero-copy `(C, H, W)` raster cube returned by Cogzilla readers.
#[pyclass(name = "RasterArray")]
#[derive(Clone)]
pub struct PyRasterArray {
    pub buf: Arc<RasterBuffer>,
}

impl PyRasterArray {
    pub fn from_buffer(buf: RasterBuffer) -> Self {
        Self { buf: Arc::new(buf) }
    }

    fn dtype_name(&self) -> &'static str {
        match &self.buf.storage {
            RasterStorage::ContiguousChw { data, .. } => match data {
                RasterPlanes::Bool(_) => "bool",
                RasterPlanes::U8(_) => "uint8",
                RasterPlanes::I8(_) => "int8",
                RasterPlanes::U16(_) => "uint16",
                RasterPlanes::I16(_) => "int16",
                RasterPlanes::U32(_) => "uint32",
                RasterPlanes::I32(_) => "int32",
                RasterPlanes::U64(_) => "uint64",
                RasterPlanes::I64(_) => "int64",
                RasterPlanes::F16(_) => "float16",
                RasterPlanes::F32(_) => "float32",
                RasterPlanes::F64(_) => "float64",
                RasterPlanes::ComplexF32(_) => "complex64",
                RasterPlanes::ComplexF64(_) => "complex128",
            },
            RasterStorage::Heterogeneous(_) => "float32",
        }
    }
}

#[pymethods]
impl PyRasterArray {
    /// Zero-copy `(C, H, W)` read-only NumPy array backed by `Arc<RasterBuffer>`.
    #[getter]
    fn data(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        raster_buffer_to_numpy(py, Arc::clone(&self.buf))
    }

    /// Zero-copy `(H, W)` `uint8` validity mask (`255` valid, `0` nodata).
    #[getter]
    fn mask(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        raster_mask_to_numpy(py, Arc::clone(&self.buf))
    }

    /// Zero-copy 2D `(H, W)` NumPy view of a single 0-based band.
    fn band(&self, py: Python<'_>, index: usize) -> PyResult<Py<PyAny>> {
        raster_band_to_numpy(py, Arc::clone(&self.buf), index)
    }

    #[getter]
    fn geobox(&self) -> PyGeoBox {
        PyGeoBox::from_geobox(self.buf.geobox.clone())
    }

    #[getter]
    fn crs(&self) -> String {
        format_crs(&self.buf.geobox.crs)
    }

    #[getter]
    fn transform(&self) -> (f64, f64, f64, f64, f64, f64) {
        let t = self.buf.geobox.affine;
        (t.a, t.b, t.c, t.d, t.e, t.f)
    }

    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        (self.buf.bands(), self.buf.height(), self.buf.width())
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype_name()
    }

    #[getter]
    fn band_names(&self) -> Vec<String> {
        if self.buf.band_meta.is_empty() {
            (1..=self.buf.bands()).map(|i| format!("b{i}")).collect()
        } else {
            self.buf
                .band_meta
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    if m.name.is_empty() {
                        format!("b{}", i + 1)
                    } else {
                        m.name.clone()
                    }
                })
                .collect()
        }
    }

    #[getter]
    fn nodata(&self) -> Option<f64> {
        self.buf.band_meta.first().and_then(|m| m.nodata)
    }

    /// Encode this raster cube as a Cloud Optimized GeoTIFF (`bytes`) without holding the GIL.
    #[pyo3(signature = (compression="deflate", predictor=2, tile_size=256, overviews=true))]
    fn to_cog_bytes<'py>(
        &self,
        py: Python<'py>,
        compression: &str,
        predictor: u16,
        tile_size: Option<u32>,
        overviews: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let comp = match compression.to_ascii_lowercase().as_str() {
            "none" | "uncompressed" => GeoTiffCompression::None,
            "deflate" | "zlib" => GeoTiffCompression::Deflate,
            "zstd" => GeoTiffCompression::Zstd,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported COG compression '{other}' (expected 'none', 'deflate', or 'zstd')"
                )));
            }
        };
        let pred = match predictor {
            1 => GeoTiffPredictor::None,
            2 => GeoTiffPredictor::Horizontal,
            3 => GeoTiffPredictor::FloatingPoint,
            0 => GeoTiffPredictor::Auto,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported TIFF predictor {other} (expected 0/auto, 1, 2, or 3)"
                )));
            }
        };
        let opts = GeoTiffWriteOptions {
            compression: comp,
            predictor: pred,
            tile_size: tile_size.filter(|&s| s > 0),
            overviews,
            ..GeoTiffWriteOptions::default()
        };
        let buf = Arc::clone(&self.buf);
        let bands: Vec<u16> = (1..=buf.bands().max(1) as u16).collect();
        let mut plan = RenderPlan::new(
            RenderStyle::MultiBand {
                bands_1based: bands,
            },
            TilerOutputFormat::GeoTiff(opts),
        );
        plan.return_mask = !buf.mask.is_all_valid();
        let encoded = py
            .allow_threads(move || encode_raster_buffer(&buf, &plan))
            .map_err(tiler_err)?;
        Ok(PyBytes::new(py, &encoded.bytes))
    }

    /// DLPack Array API protocol: export zero-copy `PyCapsule("dltensor")`.
    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__(
        &self,
        py: Python<'_>,
        stream: Option<&Bound<'_, PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let _ = (stream, max_version);
        raster_buffer_to_dlpack(py, Arc::clone(&self.buf), dl_device, copy)
    }

    /// DLPack Array API protocol: returns `(1, 0)` (`kDLCPU`, device 0).
    fn __dlpack_device__(&self) -> (i32, i32) {
        (K_DL_CPU, 0)
    }

    /// Convert to a zero-copy PyTorch tensor via `torch.from_dlpack(self)`.
    #[pyo3(signature = (dtype=None))]
    fn to_torch(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let torch = py.import("torch")?;
        let tensor = torch.call_method1("from_dlpack", (slf,))?;
        if let Some(dt) = dtype {
            let kwargs = PyDict::new(py);
            kwargs.set_item("dtype", dt)?;
            let cast = tensor.call_method("to", (), Some(&kwargs))?;
            Ok(cast.unbind())
        } else {
            Ok(tensor.unbind())
        }
    }

    /// Convert to an `xarray.DataArray` with `dims=("band", "y", "x")`, pixel-center coordinates,
    /// and CRS/transform metadata (requires optional `xarray`).
    fn to_xarray(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let xr = py.import("xarray")?;
        let np = py.import("numpy")?;
        let data = self.data(py)?;
        let t = self.buf.geobox.affine;
        let w = self.buf.width();
        let h = self.buf.height();

        let xs: Vec<f64> = (0..w).map(|c| t.c + (c as f64 + 0.5) * t.a).collect();
        let ys: Vec<f64> = (0..h).map(|r| t.f + (r as f64 + 0.5) * t.e).collect();

        let coords = PyDict::new(py);
        coords.set_item("band", self.band_names())?;
        coords.set_item("y", np.call_method1("asarray", (ys,))?)?;
        coords.set_item("x", np.call_method1("asarray", (xs,))?)?;

        let attrs = PyDict::new(py);
        attrs.set_item("crs", self.crs())?;
        attrs.set_item("transform", self.transform())?;
        if let Some(nd) = self.nodata() {
            attrs.set_item("nodata", nd)?;
        }

        let kwargs = PyDict::new(py);
        kwargs.set_item("dims", ("band", "y", "x"))?;
        kwargs.set_item("coords", coords)?;
        kwargs.set_item("attrs", attrs)?;
        let da = xr.call_method("DataArray", (data,), Some(&kwargs))?;
        Ok(da.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "RasterArray(shape=({}, {}, {}), dtype='{}', crs={:?})",
            self.buf.bands(),
            self.buf.height(),
            self.buf.width(),
            self.dtype_name(),
            self.crs()
        )
    }
}
