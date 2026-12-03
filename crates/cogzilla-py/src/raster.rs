//! [`PyRasterArray`] wrapping `Arc<RasterBuffer>` with NumPy, DLPack,
//! `to_torch()`, `to_xarray()`, and GIL-free `to_cog_bytes()` (zero `unsafe`).

use std::sync::Arc;

use cogzilla_tiler::geotiff::GeoTiffWriteOptions;
use cogzilla_tiler::{Compression, Predictor};
use cogzilla_tiler::{
    BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage, RenderPlan, RenderStyle,
    TilerOutputFormat, encode_raster_buffer,
};
use numpy::{PyArrayMethods, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::dlpack::{K_DL_CPU, raster_buffer_to_dlpack};
use crate::error::tiler_err;
use crate::ffi_buffer::{raster_band_to_numpy, raster_buffer_to_numpy, raster_mask_to_numpy};
use crate::geobox::{PyGeoBox, format_geobox_crs};

/// `(C, H, W)` raster cube returned by Cogzilla readers.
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

/// Copy a 3D `(C, H, W)` NumPy array into a contiguous C-order `Vec<T>`.
///
/// Takes the fast slice copy when the input is already standard-layout
/// (C-contiguous), and iterates in logical `(band, row, col)` order for
/// Fortran-contiguous or strided views.
fn copy_chw_vec<T: Copy + numpy::Element>(arr: &PyReadonlyArray3<'_, T>) -> Vec<T> {
    let view = arr.as_array();
    if let Some(slice) = view.as_slice() {
        slice.to_vec()
    } else {
        let mut out = Vec::with_capacity(view.len());
        out.extend(view.iter().copied());
        out
    }
}

#[pymethods]
impl PyRasterArray {
    /// Construct a [`PyRasterArray`] by copying a 3D `(C, H, W)` NumPy array
    /// (C-contiguous, Fortran-contiguous, or strided) and [`PyGeoBox`].
    #[classmethod]
    fn from_numpy(
        _cls: &Bound<'_, pyo3::types::PyType>,
        data: &Bound<'_, PyAny>,
        geobox: &PyGeoBox,
    ) -> PyResult<Self> {
        let gbox = geobox.inner.clone();
        let expected_h = gbox.height as usize;
        let expected_w = gbox.width as usize;

        macro_rules! try_extract {
            ($ty:ty, $variant:ident) => {
                if let Ok(arr) = data.extract::<PyReadonlyArray3<'_, $ty>>() {
                    let dims = arr.dims();
                    if dims[1] != expected_h || dims[2] != expected_w {
                        return Err(PyValueError::new_err(format!(
                            "array spatial shape ({}, {}) does not match GeoBox ({expected_h}, {expected_w})",
                            dims[1], dims[2]
                        )));
                    }
                    let bands = dims[0];
                    return Ok(Self::from_buffer(RasterBuffer {
                        geobox: gbox,
                        storage: RasterStorage::ContiguousChw {
                            bands,
                            data: RasterPlanes::$variant(copy_chw_vec(&arr)),
                        },
                        mask: RasterMask::AllValid,
                        band_meta: vec![BandMeta::default(); bands],
                    }));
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
            let dims = arr.dims();
            if dims[1] != expected_h || dims[2] != expected_w {
                return Err(PyValueError::new_err(format!(
                    "array spatial shape ({}, {}) does not match GeoBox ({expected_h}, {expected_w})",
                    dims[1], dims[2]
                )));
            }
            let view = arr.as_array();
            let bands = dims[0];
            let mut slab = cogzilla_tiler::AlignedF32Slab::new_uninit(view.len());
            if let Some(slice) = view.as_slice() {
                slab.as_mut_slice().copy_from_slice(slice);
            } else {
                for (dst, &src) in slab.as_mut_slice().iter_mut().zip(view.iter()) {
                    *dst = src;
                }
            }
            return Ok(Self::from_buffer(RasterBuffer {
                geobox: gbox,
                storage: RasterStorage::ContiguousChw {
                    bands,
                    data: RasterPlanes::F32(slab),
                },
                mask: RasterMask::AllValid,
                band_meta: vec![BandMeta::default(); bands],
            }));
        }

        if let Ok(arr) = data.extract::<PyReadonlyArray3<'_, bool>>() {
            let dims = arr.dims();
            if dims[1] != expected_h || dims[2] != expected_w {
                return Err(PyValueError::new_err(format!(
                    "array spatial shape ({}, {}) does not match GeoBox ({expected_h}, {expected_w})",
                    dims[1], dims[2]
                )));
            }
            let view = arr.as_array();
            let bands = dims[0];
            let raw: Vec<u8> = if let Some(slice) = view.as_slice() {
                slice.iter().map(|&b| u8::from(b)).collect()
            } else {
                let mut out = Vec::with_capacity(view.len());
                out.extend(view.iter().map(|&b| u8::from(b)));
                out
            };
            return Ok(Self::from_buffer(RasterBuffer {
                geobox: gbox,
                storage: RasterStorage::ContiguousChw {
                    bands,
                    data: RasterPlanes::Bool(raw),
                },
                mask: RasterMask::AllValid,
                band_meta: vec![BandMeta::default(); bands],
            }));
        }

        Err(PyValueError::new_err(
            "expected a 3D (C, H, W) NumPy array with dtype bool/int/uint/float32/float64",
        ))
    }

    /// `(C, H, W)` read-only NumPy array backed by `Arc<RasterBuffer>` (zero-copy for contiguous
    /// homogeneous storage; materializes a contiguous `float32` copy for heterogeneous bands).
    #[getter]
    fn data(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        raster_buffer_to_numpy(py, Arc::clone(&self.buf))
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

    #[getter]
    fn geobox(&self) -> PyGeoBox {
        PyGeoBox::from_geobox(self.buf.geobox.clone())
    }

    #[getter]
    fn crs(&self) -> String {
        format_geobox_crs(&self.buf.geobox)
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
        let bands: Vec<u16> = (1..=buf.bands().max(1) as u16).collect();
        let mut plan = RenderPlan::new(
            RenderStyle::MultiBand {
                bands_1based: bands,
            },
            TilerOutputFormat::GeoTiff(opts),
        );
        plan.return_mask = !buf.mask.is_all_valid();
        let encoded = py
            .detach(move || encode_raster_buffer(&buf, &plan))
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
    ///
    /// Axis-aligned grids (`b == 0 && d == 0`) emit 1-D `x` and `y` dimension coordinates;
    /// rotated or sheared grids (`b != 0 || d != 0`) emit 2-D `xc(y, x)` and `yc(y, x)` pixel-center
    /// coordinate arrays preserving the full 6-parameter affine transform.
    fn to_xarray(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let xr = py.import("xarray")?;
        let np = py.import("numpy")?;
        let data = self.data(py)?;
        let t = self.buf.geobox.affine;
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

#[cfg(test)]
mod tests {
    use cogzilla_tiler::{CrsModel, GeoBox};

    use super::*;

    fn sample_u8_raster() -> PyRasterArray {
        let gbox = GeoBox::from_bbox([0.0, 0.0, 16.0, 16.0], CrsModel::Geographic, 16, 16).unwrap();
        PyRasterArray::from_buffer(RasterBuffer {
            geobox: gbox,
            storage: RasterStorage::ContiguousChw {
                bands: 2,
                data: RasterPlanes::U8(vec![42u8; 2 * 16 * 16]),
            },
            mask: RasterMask::AllValid,
            band_meta: vec![
                BandMeta {
                    name: "red".to_string(),
                    nodata: Some(0.0),
                    ..BandMeta::default()
                },
                BandMeta::default(),
            ],
        })
    }

    #[test]
    fn to_cog_bytes_validates_compression_predictor_and_tile_size() {
        Python::initialize();
        Python::attach(|py| {
            let arr = sample_u8_raster();
            assert_eq!(arr.shape(), (2, 16, 16));
            assert_eq!(arr.dtype(), "uint8");
            assert_eq!(arr.band_names(), vec!["red", "b2"]);
            assert_eq!(arr.nodata(), Some(0.0));

            // Valid compression / predictor / tile_size combinations succeed and produce TIFF magic
            for (comp, pred, ts) in [
                ("none", 1u16, None),
                ("deflate", 2, Some(16)),
                ("zstd", 0, Some(0)),
            ] {
                let bytes = arr
                    .to_cog_bytes(py, comp, pred, ts, false)
                    .unwrap_or_else(|e| panic!("to_cog_bytes({comp}, {pred}, {ts:?}) failed: {e}"));
                let raw = bytes.as_bytes();
                assert!(
                    raw.starts_with(b"II*\0") || raw.starts_with(b"MM\0*"),
                    "expected TIFF header for ({comp}, {pred}, {ts:?})"
                );
            }

            // Invalid compression -> ValueError
            let bad_comp = arr
                .to_cog_bytes(py, "lzma_unsupported", 2, Some(16), false)
                .expect_err("unsupported compression must fail");
            assert!(bad_comp.is_instance_of::<PyValueError>(py));

            // Invalid predictor -> ValueError
            let bad_pred = arr
                .to_cog_bytes(py, "deflate", 9, Some(16), false)
                .expect_err("unsupported predictor must fail");
            assert!(bad_pred.is_instance_of::<PyValueError>(py));

            // Non-multiple-of-16 tile_size -> ValueError
            let bad_ts = arr
                .to_cog_bytes(py, "deflate", 2, Some(20), false)
                .expect_err("non-multiple-of-16 tile_size must fail");
            assert!(bad_ts.is_instance_of::<PyValueError>(py));
        });
    }

    #[test]
    fn raster_array_crs_matches_geobox_crs_for_utm() {
        let gbox =
            GeoBox::from_bbox_epsg([500_000.0, 4_500_000.0, 500_160.0, 4_500_160.0], 32615, 16, 16)
                .expect("utm geobox");
        let arr = PyRasterArray::from_buffer(RasterBuffer {
            geobox: gbox,
            storage: RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::U8(vec![1u8; 16 * 16]),
            },
            mask: RasterMask::AllValid,
            band_meta: vec![BandMeta::default()],
        });
        assert_eq!(arr.crs(), "EPSG:32615");
        assert_eq!(arr.crs(), arr.geobox().crs_string());
    }
}
