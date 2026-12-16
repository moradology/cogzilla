use std::path::Path;

use pyo3::ffi::c_str;
use pyo3::types::PyDict;

use super::*;

#[test]
fn stub_covers_all_public_module_and_class_attributes_and_py_typed_exists() {
    let pkg_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("python/cogzilla");
    let py_typed = pkg_dir.join("py.typed");
    let pyi_path = pkg_dir.join("_cogzilla.pyi");
    assert!(
        py_typed.exists(),
        "missing PEP 561 marker: {}",
        py_typed.display()
    );
    assert!(
        pyi_path.exists(),
        "missing type stub: {}",
        pyi_path.display()
    );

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
        let parsed = name
            .parse::<cogzilla_tiler::ColormapName>()
            .unwrap_or_else(|e| panic!("colormap '{name}' failed to parse: {e}"));
        assert_eq!(parsed.as_str(), *name);
    }

    let modes = resampling_modes();
    assert_eq!(modes.len(), ALL_RESAMPLE_MODES.len());
    assert!(modes.contains(&"nearest"));
    assert!(modes.contains(&"bilinear"));
    assert!(modes.contains(&"lanczos"));
    assert!(modes.contains(&"rms"));
    assert!(modes.contains(&"q1"));
    assert!(modes.contains(&"q3"));
    assert!(modes.contains(&"sum"));
    for name in &modes {
        let parsed = name
            .parse::<ResampleMode>()
            .unwrap_or_else(|e| panic!("resampling mode '{name}' failed to parse: {e}"));
        assert_eq!(parsed.as_str(), *name);
        assert_eq!(
            crate::readers::parse_resample(name)
                .unwrap_or_else(|e| panic!("parse_resample('{name}') failed: {e}")),
            parsed
        );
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
assert issubclass(cz.BadRequestError, ValueError)
assert not issubclass(cz.BadRequestError, cz.CogzillaError)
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

#[test]
fn paths_resolve_before_buffers_and_preserve_protocol_errors() {
    Python::initialize();
    Python::attach(|py| {
        let locals = PyDict::new(py);
        let m = PyModule::new(py, "_cogzilla").unwrap();
        _cogzilla(&m).unwrap();
        locals.set_item("cz", m).unwrap();
        py.run(
            c_str!(
                r#"
from pathlib import Path
class BrokenPath:
    def __fspath__(self):
        raise RuntimeError("broken path")

for open_fn in [cz.open_cog, cz.open_zarr, cz.open_stac, cz.open_catalog, cz.open_mosaic]:
    try:
        open_fn(BrokenPath())
    except RuntimeError as exc:
        assert str(exc) == "broken path"
    else:
        raise AssertionError(open_fn.__name__)
"#
            ),
            Some(&locals),
            None,
        )
        .unwrap();
        let path = py
            .eval(c_str!("Path('images/a.tif')"), Some(&locals), None)
            .unwrap();
        assert_eq!(
            path_or_input(&path).unwrap(),
            Some(path_string(&path).unwrap())
        );
        let bytes = pyo3::types::PyBytes::new(py, b"a.tif");
        assert_eq!(path_or_input(bytes.as_any()).unwrap(), None);
    });
}
