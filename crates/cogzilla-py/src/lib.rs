//! `cogzilla-py`: GIL-free Python bindings for Cogzilla (PyO3 ABI3 `py39+`).
//!
//! All `unsafe` FFI code is strictly isolated into three bounded modules with explicit
//! `// SAFETY:` invariants:
//! - [`ffi_buffer`]: Rust `Arc<RasterBuffer>` -> read-only NumPy `PyArray` (`PyCapsule` base;
//!   zero-copy for contiguous homogeneous planes, packed `f32` copy for heterogeneous storage) and
//!   Python buffer -> `Bytes` (zero-copy for `bytes` and full-span `memoryview(bytes)`; copies
//!   `bytearray` and sliced/other buffers).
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
pub mod table;
pub mod zonal;

use cogzilla_kernel::ResampleMode;
use cogzilla_kernel::colormap_catalog::COLORMAP_CATALOG_NAMES;
use pyo3::prelude::*;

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

const fn resample_mode_name(mode: ResampleMode) -> &'static str {
    match mode {
        ResampleMode::Nearest => "nearest",
        ResampleMode::Bilinear => "bilinear",
        ResampleMode::Cubic => "cubic",
        ResampleMode::CubicSpline => "cubic_spline",
        ResampleMode::Lanczos => "lanczos",
        ResampleMode::Average => "average",
        ResampleMode::Mode => "mode",
        ResampleMode::Gauss => "gauss",
        ResampleMode::Rms => "rms",
        ResampleMode::Min => "min",
        ResampleMode::Max => "max",
        ResampleMode::Med => "med",
        ResampleMode::Q1 => "q1",
        ResampleMode::Q3 => "q3",
        ResampleMode::Sum => "sum",
    }
}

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
        .map(resample_mode_name)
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
    m.add_function(wrap_pyfunction!(readers::read_batch, m)?)?;
    m.add_function(wrap_pyfunction!(zonal::burn_zones, m)?)?;
    m.add_function(wrap_pyfunction!(zonal::zonal_stats, m)?)?;
    m.add_function(wrap_pyfunction!(colormaps, m)?)?;
    m.add_function(wrap_pyfunction!(resampling_modes, m)?)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use pyo3::ffi::c_str;
    use pyo3::types::PyDict;

    use super::*;

    #[test]
    fn stub_covers_all_public_module_and_class_attributes_and_py_typed_exists() {
        let pkg_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("python/cogzilla");
        let py_typed = pkg_dir.join("py.typed");
        let pyi_path = pkg_dir.join("_cogzilla.pyi");
        assert!(py_typed.exists(), "missing PEP 561 marker: {}", py_typed.display());
        assert!(pyi_path.exists(), "missing type stub: {}", pyi_path.display());

        let pyi_source = std::fs::read_to_string(&pyi_path).expect("read _cogzilla.pyi");

        Python::initialize();
        Python::attach(|py| {
            let m = PyModule::new(py, "_cogzilla").expect("create _cogzilla module");
            _cogzilla(&m).expect("populate _cogzilla module");

            let locals = PyDict::new(py);
            locals.set_item("mod", &m).unwrap();
            locals.set_item("pyi_source", &pyi_source).unwrap();

            let check_code = c_str!(
                r#"
import ast
import inspect

tree = ast.parse(pyi_source)
stub_top = set()
stub_classes = {}
stub_bases = {}

for node in tree.body:
    if isinstance(node, ast.FunctionDef):
        stub_top.add(node.name)
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        stub_top.add(node.target.id)
    elif isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name):
                stub_top.add(t.id)
    elif isinstance(node, ast.ClassDef):
        stub_top.add(node.name)
        members = set()
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                members.add(item.name)
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                members.add(item.target.id)
        stub_classes[node.name] = members
        stub_bases[node.name] = [
            b.id for b in node.bases if isinstance(b, ast.Name)
        ]

def all_stub_members(cls_name):
    out = set(stub_classes.get(cls_name, set()))
    for base in stub_bases.get(cls_name, []):
        out |= all_stub_members(base)
    return out

missing_top = []
missing_members = []
for name in dir(mod):
    if name.startswith("_") and name != "__version__":
        continue
    if name not in stub_top:
        missing_top.append(name)
        continue
    obj = getattr(mod, name)
    if inspect.isclass(obj) and not issubclass(obj, BaseException):
        allowed = all_stub_members(name)
        for attr in dir(obj):
            if attr.startswith("_"):
                continue
            if attr not in allowed:
                missing_members.append(f"{name}.{attr}")

assert not missing_top, f"Missing module attributes in _cogzilla.pyi: {missing_top}"
assert not missing_members, f"Missing class attributes in _cogzilla.pyi: {missing_members}"
assert "from_numpy" in stub_classes["RasterArray"], "RasterArray.from_numpy missing from stub"
"#
            );

            py.run(check_code, Some(&locals), None)
                .expect("stub completeness check failed");
        });
    }

    #[test]
    fn colormaps_and_resampling_modes_roundtrip() {
        let cmaps = colormaps();
        assert_eq!(cmaps.len(), COLORMAP_CATALOG_NAMES.len());
        assert!(cmaps.contains(&"viridis"));
        for name in &cmaps {
            cogzilla_tiler::parse_colormap(name)
                .unwrap_or_else(|e| panic!("colormap '{name}' failed to parse: {e}"));
        }

        let modes = resampling_modes();
        assert_eq!(modes.len(), ALL_RESAMPLE_MODES.len());
        assert!(modes.contains(&"nearest"));
        assert!(modes.contains(&"bilinear"));
        assert!(modes.contains(&"lanczos"));
        for name in &modes {
            cogzilla_tiler::parse_resample_mode(name)
                .unwrap_or_else(|e| panic!("resampling mode '{name}' failed to parse: {e}"));
        }
    }

    #[test]
    fn context_manager_protocol_works_in_python_with_statement() {
        Python::initialize();
        Python::attach(|py| {
            let m = PyModule::new(py, "_cogzilla").expect("create _cogzilla module");
            _cogzilla(&m).expect("populate _cogzilla module");

            let locals = PyDict::new(py);
            locals.set_item("cz", &m).unwrap();

            let code = c_str!(
                r#"
with cz.Context(cache_mb=16) as ctx:
    assert ctx.cache_mb == 16
    assert ctx.gpu is False

# Exceptions are not suppressed by __exit__
caught = False
try:
    with cz.Context(cache_mb=16):
        raise RuntimeError("boom")
except RuntimeError:
    caught = True
assert caught

# Exception hierarchy exposed on module
assert issubclass(cz.CogzillaError, Exception)
assert issubclass(cz.OutOfBoundsError, cz.CogzillaError)
assert not issubclass(cz.OutOfBoundsError, FileNotFoundError)
assert issubclass(cz.NotFoundError, cz.CogzillaError)
assert issubclass(cz.BadRequestError, cz.CogzillaError)
assert issubclass(cz.UnsupportedError, cz.CogzillaError)
assert issubclass(cz.IoError, cz.CogzillaError)
assert issubclass(cz.TimeoutError, cz.CogzillaError)
assert issubclass(cz.LimitError, cz.CogzillaError)

# Discovery helpers callable from Python
assert "viridis" in cz.colormaps()
assert "bilinear" in cz.resampling_modes()
"#
            );

            py.run(code, Some(&locals), None)
                .expect("context manager & exception hierarchy test failed");
        });
    }
}
