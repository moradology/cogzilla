//! `cogzilla-py`: Zero-copy, GIL-free Python bindings for Cogzilla (PyO3 ABI3 `py39+`).
//!
//! All `unsafe` FFI code is strictly isolated into three bounded modules with explicit
//! `// SAFETY:` invariants:
//! - [`ffi_buffer`]: Zero-copy Rust `Arc<RasterBuffer>` -> NumPy `PyArray` (`PyCapsule` base) and
//!   zero-copy Python buffer protocol -> `Bytes` (`PyByteStore`).
//! - [`dlpack`]: Pure-C-ABI `DLManagedTensor` (`__dlpack__` / `__dlpack_device__`).
//! - [`arrow_ffi`]: Pure-C-ABI `ArrowSchema` / `ArrowArray` / `ArrowArrayStream`
//!   (`__arrow_c_stream__`, zero `arrow-rs` crate dependencies).
//!
//! All other modules (`context`, `error`, `geobox`, `raster`, `readers`, `store`, `zonal`)
//! contain zero `unsafe`.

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
pub mod zonal;

use pyo3::prelude::*;

/// Python extension module `cogzilla._cogzilla`.
#[pymodule]
fn _cogzilla(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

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
    m.add_function(wrap_pyfunction!(readers::read_batch, m)?)?;
    m.add_function(wrap_pyfunction!(zonal::burn_zones, m)?)?;
    m.add_function(wrap_pyfunction!(zonal::zonal_stats, m)?)?;

    Ok(())
}
