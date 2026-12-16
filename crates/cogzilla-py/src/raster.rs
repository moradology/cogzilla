//! [`PyRasterArray`] wrapping `Arc<RasterBuffer>` with NumPy, DLPack,
//! `to_torch()`, `to_xarray()`, and GIL-free `to_cog_bytes()` (zero `unsafe`).

use std::sync::Arc;

use cogzilla_tiler::geotiff::GeoTiffWriteOptions;
use cogzilla_tiler::{
    BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage, RenderPlan, RenderStyle,
    TilerOutputFormat, encode_raster_buffer,
};
use cogzilla_tiler::{Compression, Predictor};
use numpy::{
    PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray3, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyModuleNotFoundError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::dlpack::{K_DL_CPU, raster_buffer_to_dlpack};
use crate::error::tiler_err;
use crate::ffi_buffer::{raster_band_to_numpy, raster_buffer_to_numpy, raster_mask_to_numpy};
use crate::geobox::{PyGeoBox, format_geobox_crs};

/// Give an installation hint only for the missing extra itself. Preserve errors raised
/// while importing one of its dependencies.
fn import_extra<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyModule>> {
    py.import(name).map_err(|err| {
        if err.is_instance_of::<PyModuleNotFoundError>(py)
            && err
                .value(py)
                .getattr("name")
                .is_ok_and(|n| n.eq(name).unwrap_or(false))
        {
            let hint = PyModuleNotFoundError::new_err(format!(
                "Missing optional dependency '{name}'. Install it with pip install cogzilla[{name}]"
            ));
            let _ = hint.value(py).setattr("name", name);
            hint.set_cause(py, Some(err));
            hint
        } else {
            err
        }
    })
}

fn cog_band_indices(band_count: usize) -> Result<Vec<u16>, String> {
    let count = u16::try_from(band_count)
        .ok()
        .filter(|&n| n != 0)
        .ok_or_else(|| format!("COG band count must be in 1..=65535, got {band_count}"))?;
    Ok((1..=count).collect())
}

/// `(C, H, W)` raster cube returned by Cogzilla readers.
#[pyclass(module = "cogzilla", name = "RasterArray")]
#[derive(Clone)]
pub struct PyRasterArray {
    pub buf: Arc<RasterBuffer>,
    custom_crs: Option<Arc<str>>,
}

impl PyRasterArray {
    pub fn from_buffer(buf: RasterBuffer) -> Self {
        Self {
            buf: Arc::new(buf),
            custom_crs: None,
        }
    }

    pub(crate) fn on_grid(buf: RasterBuffer, grid: &PyGeoBox) -> Self {
        Self {
            buf: Arc::new(buf),
            custom_crs: grid.custom_crs.clone(),
        }
    }

    fn dtype_name(&self) -> &'static str {
        match self.buf.storage() {
            RasterStorage::ContiguousChw { data, .. } => data.sample_type().numpy_name(),
            RasterStorage::Heterogeneous(_) => "float32",
        }
    }
}

/// Nodata sentinel shared by every band, or `None` when any band lacks one or bands disagree
/// (NaN sentinels compare equal to each other).
fn shared_nodata(meta: &[BandMeta]) -> Option<f64> {
    let first = meta.first()?.nodata?;
    meta.iter()
        .all(|m| {
            m.nodata
                .is_some_and(|nd| nd == first || (nd.is_nan() && first.is_nan()))
        })
        .then_some(first)
}

/// Row-major per-pixel validity (`alpha != 0`, as the tiler's readers treat it) when
/// at least one pixel is invalid; `None` for all-valid rasters.
fn nontrivial_valid_mask(mask: &RasterMask, pixels: usize) -> Option<Vec<bool>> {
    let alpha = mask.as_alpha_slice()?.get(..pixels)?;
    alpha
        .contains(&0)
        .then(|| alpha.iter().map(|&a| a != 0).collect())
}

const FROM_NUMPY_DTYPE_ERR: &str =
    "expected a 3D (C, H, W) NumPy array with dtype bool/int/uint/float32/float64";

/// Normalize a NumPy input into a C-contiguous, aligned, native-byte-order array that is
/// safe to view as `&[T]`, or `None` when `data` is not an `ndarray`.
///
/// `numpy`'s `as_array()` integer-divides byte strides by `size_of::<T>()` and never checks
/// pointer alignment, so strides that are not a multiple of the itemsize silently read the
/// wrong samples and unaligned buffers create misaligned references. `np.require` copies
/// only when a requirement is unmet. Bool arrays come back as their raw `uint8` bytes and the
/// flag is `true`: NumPy treats any non-zero byte as `True`, and reading such a byte as Rust
/// `bool` is undefined behavior, so callers must map `b != 0` themselves.
fn normalize_numpy_input<'py>(
    data: &Bound<'py, PyAny>,
) -> PyResult<Option<(Bound<'py, PyAny>, bool)>> {
    let Ok(arr) = data.cast::<PyUntypedArray>() else {
        return Ok(None);
    };
    let py = data.py();
    let np = py.import("numpy")?;
    // Strip any `ndarray` subclass (e.g. custom `.view()` overrides) to a base `ndarray`
    // before invoking NumPy methods; zero-copy when `arr` is already a base `ndarray`.
    let base = np.call_method1("asarray", (arr,))?;
    let dtype = arr.dtype();
    let is_bool = dtype.kind() == b'b';
    let (src, target) = if is_bool {
        let u8_dtype = np.getattr("uint8")?;
        (base.call_method1("view", (&u8_dtype,))?, u8_dtype)
    } else {
        (base, dtype.call_method1("newbyteorder", ("=",))?)
    };
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", target)?;
    kwargs.set_item("requirements", ("C", "A", "E"))?;
    Ok(Some((
        np.call_method("require", (src,), Some(&kwargs))?,
        is_bool,
    )))
}

/// Copy a 3D `(C, H, W)` array produced by [`normalize_numpy_input`] into a `Vec<T>`.
fn copy_chw_vec<T: Copy + numpy::Element>(arr: &PyReadonlyArray3<'_, T>) -> Vec<T> {
    let view = arr.as_array();
    match view.as_slice() {
        Some(slice) => slice.to_vec(),
        None => view.iter().copied().collect(),
    }
}

#[pymethods]
impl PyRasterArray {
    /// Copy a (bands, height, width) NumPy array onto a GeoBox with matching dimensions.
    /// Accepts strided, unaligned and non-native byte order inputs.
    #[classmethod]
    fn from_numpy(
        _cls: &Bound<'_, pyo3::types::PyType>,
        data: &Bound<'_, PyAny>,
        geobox: &PyGeoBox,
    ) -> PyResult<Self> {
        fn build_from_array<T: numpy::Element>(
            arr: PyReadonlyArray3<'_, T>,
            grid: &PyGeoBox,
            to_planes: impl FnOnce(&PyReadonlyArray3<'_, T>) -> RasterPlanes,
        ) -> PyResult<PyRasterArray> {
            let dims = arr.dims();
            let (expected_h, expected_w) = (grid.inner.height as usize, grid.inner.width as usize);
            if dims[1] != expected_h || dims[2] != expected_w {
                return Err(PyValueError::new_err(format!(
                    "array spatial shape ({}, {}) does not match GeoBox ({expected_h}, {expected_w})",
                    dims[1], dims[2]
                )));
            }
            let bands = dims[0];
            Ok(PyRasterArray::on_grid(
                RasterBuffer::try_new(
                    grid.inner.clone(),
                    RasterStorage::ContiguousChw {
                        bands,
                        data: to_planes(&arr),
                    },
                    RasterMask::AllValid,
                    vec![BandMeta::default(); bands],
                )
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
                grid,
            ))
        }

        let Some((data, is_bool)) = normalize_numpy_input(data)? else {
            return Err(PyValueError::new_err(FROM_NUMPY_DTYPE_ERR));
        };
        let data = &data;

        if is_bool && let Ok(arr) = data.extract::<PyReadonlyArray3<'_, u8>>() {
            return build_from_array(arr, geobox, |a| {
                RasterPlanes::Bool(a.as_array().iter().map(|&b| u8::from(b != 0)).collect())
            });
        }

        macro_rules! try_extract {
            ($ty:ty, $variant:ident) => {
                if let Ok(arr) = data.extract::<PyReadonlyArray3<'_, $ty>>() {
                    return build_from_array(arr, geobox, |a| {
                        RasterPlanes::$variant(copy_chw_vec(a))
                    });
                }
            };
        }

        try_extract!(u8, U8);
        try_extract!(i8, I8);
        try_extract!(u16, U16);
        try_extract!(i16, I16);
        try_extract!(u32, U32);
        try_extract!(i32, I32);
        try_extract!(u64, U64);
        try_extract!(i64, I64);
        try_extract!(f64, F64);

        if let Ok(arr) = data.extract::<PyReadonlyArray3<'_, f32>>() {
            return build_from_array(arr, geobox, |a| {
                let view = a.as_array();
                let mut slab = cogzilla_tiler::AlignedF32Slab::new_uninit(view.len());
                if let Some(slice) = view.as_slice() {
                    slab.as_mut_slice().copy_from_slice(slice);
                } else {
                    for (dst, &src) in slab.as_mut_slice().iter_mut().zip(view.iter()) {
                        *dst = src;
                    }
                }
                RasterPlanes::F32(slab)
            });
        }

        Err(PyValueError::new_err(FROM_NUMPY_DTYPE_ERR))
    }

    /// `(C, H, W)` read-only NumPy array backed by `Arc<RasterBuffer>` (zero-copy for contiguous
    /// homogeneous storage; materializes a contiguous `float32` copy for heterogeneous bands).
    #[getter]
    fn data(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        raster_buffer_to_numpy(py, Arc::clone(&self.buf))
    }

    /// Return the (bands, height, width) NumPy array, casting to dtype if requested.
    /// copy=True always returns independent storage. copy=False requires a zero-copy view.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        if copy == Some(false) && matches!(self.buf.storage(), RasterStorage::Heterogeneous(_)) {
            return Err(PyValueError::new_err(
                "copy=False cannot pack heterogeneous raster bands into a single array",
            ));
        }
        let data = self.data(py)?;
        if let Some(dtype) = dtype {
            let target = py.import("numpy")?.call_method1("dtype", (dtype,))?;
            if !data.bind(py).getattr("dtype")?.eq(&target)? {
                if copy == Some(false) {
                    return Err(PyValueError::new_err(
                        "copy=False cannot convert raster dtype",
                    ));
                }
                return data.call_method1(py, "astype", (target,));
            }
        }
        if copy == Some(true) {
            return data.call_method0(py, "copy");
        }
        Ok(data)
    }

    /// `(H, W)` `uint8` validity mask (`255` valid, `0` nodata; zero-copy when backed by
    /// `AlphaU8`, allocates a filled buffer for `AllValid`).
    #[getter]
    fn mask(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        raster_mask_to_numpy(py, Arc::clone(&self.buf))
    }

    /// 2D `(H, W)` read-only NumPy view of a single 0-based band (zero-copy for contiguous and
    /// scalar heterogeneous bands; copies to interleave split complex bands).
    fn band(&self, py: Python<'_>, index: usize) -> PyResult<Py<PyAny>> {
        raster_band_to_numpy(py, Arc::clone(&self.buf), index)
    }

    /// Grid on which the raster samples are defined.
    #[getter]
    fn geobox(&self) -> PyGeoBox {
        PyGeoBox {
            inner: self.buf.geobox().clone(),
            custom_crs: self.custom_crs.clone(),
        }
    }

    /// Coordinate reference system of the raster grid.
    #[getter]
    fn crs(&self) -> String {
        self.custom_crs
            .as_deref()
            .map_or_else(|| format_geobox_crs(self.buf.geobox()), str::to_owned)
    }

    /// Affine coefficients (a, b, c, d, e, f) in grid CRS units.
    #[getter]
    fn transform(&self) -> (f64, f64, f64, f64, f64, f64) {
        let t = self.buf.geobox().affine;
        (t.a, t.b, t.c, t.d, t.e, t.f)
    }

    /// Array dimensions (bands, height, width).
    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        (self.buf.bands(), self.buf.height(), self.buf.width())
    }

    /// NumPy dtype name for the combined data array.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.dtype_name()
    }

    /// Band labels in array order, defaulting to b1, b2, and so on.
    #[getter]
    fn band_names(&self) -> Vec<String> {
        if self.buf.band_meta().is_empty() {
            (1..=self.buf.bands()).map(|i| format!("b{i}")).collect()
        } else {
            self.buf
                .band_meta()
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

    /// Nodata value of the first band, or None if unspecified.
    #[getter]
    fn nodata(&self) -> Option<f64> {
        self.buf.band_meta().first().and_then(|m| m.nodata)
    }

    /// Encode this raster cube as a Cloud Optimized GeoTIFF (`bytes`) without holding the GIL.
    /// Nontrivial validity is stored in an internal dataset mask, without an extra band
    /// or a competing nodata tag.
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
            "none" | "uncompressed" => Compression::None,
            "deflate" | "zlib" => Compression::Deflate,
            "zstd" => Compression::Zstd,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported COG compression '{other}' (expected 'none', 'deflate', or 'zstd')"
                )));
            }
        };
        let pred = match predictor {
            1 => Some(Predictor::None),
            2 => Some(Predictor::HorizontalInt),
            3 => Some(Predictor::FloatingPoint),
            0 => None,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported TIFF predictor {other} (expected 0/auto, 1, 2, or 3)"
                )));
            }
        };
        let tile_size = match tile_size {
            None | Some(0) => None,
            Some(ts) if ts.is_multiple_of(16) => Some(ts),
            Some(ts) => {
                return Err(PyValueError::new_err(format!(
                    "invalid TIFF tile_size {ts}: tile width and height must be a positive multiple of 16 (or None for stripped)"
                )));
            }
        };
        let opts = GeoTiffWriteOptions {
            compression: comp,
            predictor: pred,
            tile_size,
            overviews,
            ..GeoTiffWriteOptions::default()
        };
        let buf = Arc::clone(&self.buf);
        let bands = cog_band_indices(buf.bands()).map_err(PyValueError::new_err)?;
        let mut plan = RenderPlan::new(
            RenderStyle::MultiBand {
                bands_1based: bands,
            },
            TilerOutputFormat::GeoTiff(opts),
        );
        let nodata = self.nodata();
        let encoded = py
            .detach(move || {
                // A valid sample can equal the sentinel after conversion to float32
                // (e.g. 16_777_217 rounds to 16_777_216), even on an all-valid grid.
                plan.return_mask = !buf.mask().is_all_valid()
                    || nodata
                        .zip(buf.contiguous_f32())
                        .is_some_and(|(nd, data)| data.contains(&(nd as f32)));
                encode_raster_buffer(&buf, &plan)
            })
            .map_err(tiler_err)?;
        Ok(PyBytes::new(py, &encoded.bytes))
    }

    /// DLPack Array API protocol: export `PyCapsule("dltensor_versioned")` (DLPack >= 1.0,
    /// zero-copy `READ_ONLY` or writable copy when `copy=True`) or legacy `PyCapsule("dltensor")`
    /// (uniquely-owned typed copy when `max_version` is `None` or `< (1, 0)`).
    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__(
        &self,
        py: Python<'_>,
        stream: Option<&Bound<'_, PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let _ = stream;
        raster_buffer_to_dlpack(py, Arc::clone(&self.buf), max_version, dl_device, copy)
    }

    /// DLPack Array API protocol: returns `(1, 0)` (`kDLCPU`, device 0).
    fn __dlpack_device__(&self) -> (i32, i32) {
        (K_DL_CPU, 0)
    }

    /// Convert to a PyTorch tensor via `torch.from_dlpack(self)` (zero-copy for contiguous
    /// storage under DLPack >= 1.0 `READ_ONLY`; copies when `dtype` is specified, storage is
    /// heterogeneous, or legacy DLPack is negotiated).
    #[pyo3(signature = (dtype=None))]
    fn to_torch(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let torch = import_extra(py, "torch")?;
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
    ///
    /// Axis-aligned grids (`b == 0 && d == 0`) emit 1-D `x` and `y` dimension coordinates;
    /// rotated or sheared grids (`b != 0 || d != 0`) emit 2-D `xc(y, x)` and `yc(y, x)` pixel-center
    /// coordinate arrays preserving the full 6-parameter affine transform.
    ///
    /// Validity: when at least one pixel is invalid, a boolean `valid_mask(y, x)` coordinate
    /// (`True` = valid) is attached; all-valid rasters get no such coordinate. With the default
    /// `mask=False` the sample values are exported untouched (zero-copy for contiguous
    /// storage), so invalid pixels keep whatever fill value the buffer holds. `mask=True`
    /// returns `da.where(da.valid_mask)` instead: invalid pixels become `NaN` (integer data is
    /// promoted to floating point, which copies); it is a no-op for all-valid rasters.
    ///
    /// Nodata: `attrs["nodata"]` is set only when every band shares the same sentinel. When
    /// bands disagree, the scalar attribute is omitted and a float64 `band_nodata(band)`
    /// coordinate carries each band's sentinel (`NaN` where a band has none).
    #[pyo3(signature = (mask=false))]
    fn to_xarray(&self, py: Python<'_>, mask: bool) -> PyResult<Py<PyAny>> {
        let xr = import_extra(py, "xarray")?;
        let np = py.import("numpy")?;
        let data = self.data(py)?;
        let t = self.buf.geobox().affine;
        let w = self.buf.width();
        let h = self.buf.height();

        let coords = PyDict::new(py);
        coords.set_item("band", self.band_names())?;
        if t.b == 0.0 && t.d == 0.0 {
            let xs: Vec<f64> = (0..w).map(|c| t.c + (c as f64 + 0.5) * t.a).collect();
            let ys: Vec<f64> = (0..h).map(|r| t.f + (r as f64 + 0.5) * t.e).collect();
            coords.set_item("y", np.call_method1("asarray", (ys,))?)?;
            coords.set_item("x", np.call_method1("asarray", (xs,))?)?;
        } else {
            let mut xc = Vec::with_capacity(h * w);
            let mut yc = Vec::with_capacity(h * w);
            for r in 0..h {
                let rf = r as f64 + 0.5;
                for c in 0..w {
                    let cf = c as f64 + 0.5;
                    xc.push(t.a * cf + t.b * rf + t.c);
                    yc.push(t.d * cf + t.e * rf + t.f);
                }
            }
            let xc_arr = numpy::PyArray1::from_vec(py, xc).reshape([h, w])?;
            let yc_arr = numpy::PyArray1::from_vec(py, yc).reshape([h, w])?;
            coords.set_item("yc", (("y", "x"), yc_arr))?;
            coords.set_item("xc", (("y", "x"), xc_arr))?;
        }
        let valid = nontrivial_valid_mask(self.buf.mask(), self.buf.pixels());
        let has_valid_mask = valid.is_some();
        if let Some(valid) = valid {
            let valid_arr = numpy::PyArray1::from_vec(py, valid).reshape([h, w])?;
            coords.set_item("valid_mask", (("y", "x"), valid_arr))?;
        }

        let attrs = PyDict::new(py);
        attrs.set_item("crs", self.crs())?;
        attrs.set_item("transform", self.transform())?;
        let band_meta = self.buf.band_meta();
        if let Some(nd) = shared_nodata(band_meta) {
            attrs.set_item("nodata", nd)?;
        } else if band_meta.iter().any(|m| m.nodata.is_some()) {
            let per_band: Vec<f64> = band_meta
                .iter()
                .map(|m| m.nodata.unwrap_or(f64::NAN))
                .collect();
            coords.set_item("band_nodata", ("band", per_band))?;
        }

        let kwargs = PyDict::new(py);
        kwargs.set_item("dims", ("band", "y", "x"))?;
        kwargs.set_item("coords", coords)?;
        kwargs.set_item("attrs", attrs)?;
        let da = xr.call_method("DataArray", (data,), Some(&kwargs))?;
        if mask && has_valid_mask {
            let valid = da.getattr("coords")?.get_item("valid_mask")?;
            return Ok(da.call_method1("where", (valid,))?.unbind());
        }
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

#[cfg(test)]
mod tests;
