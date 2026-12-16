//! `cogzilla-py`: GIL-free Python bindings for Cogzilla (PyO3 ABI3 `py39+`).
//!
//! All `unsafe` code is strictly isolated into bounded modules with explicit `// SAFETY:`
//! invariants:
//! - [`context`]: Lock-free atomic PID slot (`ForkSafe<T>`) for `os.fork()`-safe runtime/state
//!   ownership without locking or dropping inherited pre-fork handles.
//! - [`ffi_buffer`]: Rust `Arc<RasterBuffer>` -> read-only NumPy `PyArray` (`PyCapsule` base;
//!   zero-copy for contiguous homogeneous planes, packed `f32` copy for heterogeneous storage) and
//!   Python buffer -> `Bytes` (zero-copy for `bytes` and full-span `memoryview(bytes)`; copies
//!   `bytearray` and sliced/other buffers).
//! - [`dlpack`]: Pure-C-ABI `DLManagedTensor` (`__dlpack__` / `__dlpack_device__`).
//! - [`arrow_ffi`]: `arrow-array` C Stream import and export via `__arrow_c_stream__`.
//!
//! All other modules (`error`, `geobox`, `raster`, `readers`, `store`, `zonal`) contain zero
//! `unsafe`.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod arrow_ffi;
pub mod context;
pub mod dlpack;
pub mod error;
pub mod ffi_buffer;
pub mod geobox;
pub mod raster;
pub mod readers;
pub mod store;
pub mod table;
pub mod zonal;

use cogzilla_tiler::{COLORMAP_CATALOG_NAMES, ResampleMode};
use pyo3::prelude::*;

/// Resolve Python text paths without treating raw bytes as filenames.
fn path_string(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    if obj.is_instance_of::<pyo3::types::PyString>() {
        return obj.extract();
    }
    obj.py()
        .import("os")?
        .call_method1("fsdecode", (obj,))?
        .extract()
}

/// Mixed path/buffer or path/JSON inputs must propagate errors from an actual __fspath__.
fn path_or_input(obj: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    if obj.is_instance_of::<pyo3::types::PyString>() || obj.get_type().hasattr("__fspath__")? {
        path_string(obj).map(Some)
    } else {
        Ok(None)
    }
}

const ALL_RESAMPLE_MODES: &[ResampleMode] = &[
    ResampleMode::Nearest,
    ResampleMode::Bilinear,
    ResampleMode::Cubic,
    ResampleMode::CubicSpline,
    ResampleMode::Lanczos,
    ResampleMode::Average,
    ResampleMode::Mode,
    ResampleMode::Gauss,
    ResampleMode::Rms,
    ResampleMode::Min,
    ResampleMode::Max,
    ResampleMode::Med,
    ResampleMode::Q1,
    ResampleMode::Q3,
    ResampleMode::Sum,
];

/// Return all built-in colormap names supported by `render()` / `render_tile()`.
#[pyfunction]
pub fn colormaps() -> Vec<&'static str> {
    COLORMAP_CATALOG_NAMES.to_vec()
}

/// Return all canonical resampling mode names supported by `read()` / `render()` / `statistics()`.
#[pyfunction]
pub fn resampling_modes() -> Vec<&'static str> {
    ALL_RESAMPLE_MODES
        .iter()
        .copied()
        .map(ResampleMode::as_str)
        .collect()
}

/// Python extension module `cogzilla._cogzilla`.
#[pymodule]
fn _cogzilla(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    // Exception hierarchy
    m.add("CogzillaError", py.get_type::<error::CogzillaError>())?;
    m.add("OutOfBoundsError", py.get_type::<error::OutOfBoundsError>())?;
    m.add("NotFoundError", py.get_type::<error::NotFoundError>())?;
    m.add("BadRequestError", py.get_type::<error::BadRequestError>())?;
    m.add("UnsupportedError", py.get_type::<error::UnsupportedError>())?;
    m.add("IoError", py.get_type::<error::IoError>())?;
    m.add("TimeoutError", py.get_type::<error::TimeoutError>())?;
    m.add("LimitError", py.get_type::<error::LimitError>())?;

    // Core classes
    m.add_class::<context::PyContext>()?;
    m.add_class::<geobox::PyGeoBox>()?;
    m.add_class::<geobox::PyTms>()?;
    m.add_class::<raster::PyRasterArray>()?;
    m.add_class::<readers::PyDatasetReader>()?;
    m.add_class::<readers::PyCogReader>()?;
    m.add_class::<readers::PyZarrReader>()?;
    m.add_class::<readers::PyStacReader>()?;
    m.add_class::<readers::PyCatalog>()?;
    m.add_class::<readers::PyMosaicReader>()?;
    m.add_class::<zonal::PyTable>()?;

    // Top-level functions
    m.add_function(wrap_pyfunction!(readers::open_cog, m)?)?;
    m.add_function(wrap_pyfunction!(readers::open_zarr, m)?)?;
    m.add_function(wrap_pyfunction!(readers::open_stac, m)?)?;
    m.add_function(wrap_pyfunction!(readers::open_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(readers::open_mosaic, m)?)?;
    m.add_function(wrap_pyfunction!(readers::read_batch, m)?)?;
    m.add_function(wrap_pyfunction!(zonal::burn_zones, m)?)?;
    m.add_function(wrap_pyfunction!(zonal::zonal_stats, m)?)?;
    m.add_function(wrap_pyfunction!(colormaps, m)?)?;
    m.add_function(wrap_pyfunction!(resampling_modes, m)?)?;

    Ok(())
}

#[cfg(test)]
mod tests;
