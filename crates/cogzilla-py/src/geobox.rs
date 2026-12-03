//! [`PyGeoBox`] and [`PyTms`] wrappers over `cogzilla-tms` (zero `unsafe`).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use cogzilla_tiler::{
    ALL_TMS, Affine2D, CrsModel, GeoBox, TmsDef, auto_utm_epsg, lookup_tms, parse_crs_identifier,
};
use pyo3::prelude::*;

use crate::error::{BadRequestError, tms_err};

fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

/// Parse a CRS string (e.g. `"EPSG:4326"`, `"EPSG:3857"`, `"EPSG:32632"`, `"OGC:CRS84"`) into a [`CrsModel`].
pub fn parse_crs(raw: &str) -> PyResult<CrsModel> {
    parse_crs_identifier(raw).map_err(|e| BadRequestError::new_err(e.to_string()))
}

/// Parse a CRS string into `(CrsModel, epsg_code)` when an EPSG code can be extracted.
fn parse_crs_with_epsg(raw: &str) -> PyResult<(CrsModel, Option<u16>)> {
    let s = raw.trim();
    if let Ok((model, code)) = CrsModel::from_user_str(s) {
        return Ok((model, Some(code)));
    }
    if let Ok(code) = s.parse::<u16>() {
        let model = CrsModel::from_epsg(code)
            .map_err(|e| BadRequestError::new_err(format!("unsupported CRS '{s}': {e}")))?;
        return Ok((model, Some(code)));
    }
    let model = parse_crs(raw)?;
    Ok((model, None))
}

/// Format a [`CrsModel`] as a human-readable CRS string (`EPSG:3857`, `EPSG:4326`,
/// `EPSG:32615`, etc., falling back to Debug when no EPSG code is known).
pub fn format_crs(crs: &CrsModel) -> String {
    if let Some(epsg) = crs.epsg() {
        return format!("EPSG:{epsg}");
    }
    match crs {
        CrsModel::Epsg3857 => "EPSG:3857".to_string(),
        CrsModel::Geographic => "EPSG:4326".to_string(),
        CrsModel::WorldMercator => "EPSG:3395".to_string(),
        other => format!("{other:?}"),
    }
}

/// Format a [`GeoBox`]'s CRS using its explicit or inferred EPSG code when available.
pub fn format_geobox_crs(geobox: &GeoBox) -> String {
    if let Some(epsg) = geobox.epsg() {
        format!("EPSG:{epsg}")
    } else {
        format_crs(&geobox.crs)
    }
}

/// Target raster grid geometry: `(crs, affine, width, height)`.
#[pyclass(name = "GeoBox", from_py_object)]
#[derive(Clone, Debug)]
pub struct PyGeoBox {
    pub inner: GeoBox,
    /// Original CRS string when constructed from an explicit CRS string (e.g. `"EPSG:32632"`).
    pub crs_label: Option<String>,
}

impl PyGeoBox {
    pub fn from_geobox(inner: GeoBox) -> Self {
        Self {
            inner,
            crs_label: None,
        }
    }

    pub fn crs_string(&self) -> String {
        self.crs_label
            .clone()
            .unwrap_or_else(|| format_geobox_crs(&self.inner))
    }
}

#[pymethods]
impl PyGeoBox {
    /// Construct a `GeoBox` directly from `(crs, transform, width, height)` where `transform` is
    /// the 6-float `(a, b, c, d, e, f)` affine tuple matching `rasterio.Affine`.
    #[new]
    fn new(
        crs: &str,
        transform: (f64, f64, f64, f64, f64, f64),
        width: u32,
        height: u32,
    ) -> PyResult<Self> {
        let (model, epsg) = parse_crs_with_epsg(crs)?;
        let affine = Affine2D {
            a: transform.0,
            b: transform.1,
            c: transform.2,
            d: transform.3,
            e: transform.4,
            f: transform.5,
        };
        let mut inner = GeoBox::new(model, affine, width, height).map_err(tms_err)?;
        if let Some(code) = epsg {
            inner = inner.try_with_epsg(code).map_err(tms_err)?;
        }
        Ok(Self {
            inner,
            crs_label: Some(crs.to_string()),
        })
    }

    /// Construct a north-up `GeoBox` spanning `bbox = [min_x, min_y, max_x, max_y]` in `crs`
    /// with fixed pixel dimensions `(width, height)`.
    #[staticmethod]
    #[pyo3(signature = (bbox, crs="EPSG:4326", width=256, height=256))]
    fn from_bbox(bbox: [f64; 4], crs: &str, width: u32, height: u32) -> PyResult<Self> {
        let (model, epsg) = parse_crs_with_epsg(crs)?;
        let mut inner = GeoBox::from_bbox(bbox, model, width, height).map_err(tms_err)?;
        if let Some(code) = epsg {
            inner = inner.try_with_epsg(code).map_err(tms_err)?;
        }
        Ok(Self {
            inner,
            crs_label: Some(crs.to_string()),
        })
    }

    /// Construct a north-up `GeoBox` covering `bbox` in `crs` at pixel resolution `resolution`
    /// (scalar `float` or `(res_x, res_y)` tuple).
    #[staticmethod]
    #[pyo3(signature = (bbox, crs="EPSG:4326", resolution=None, snap_origin=false))]
    fn from_bbox_resolution(
        bbox: [f64; 4],
        crs: &str,
        resolution: Option<&Bound<'_, PyAny>>,
        snap_origin: bool,
    ) -> PyResult<Self> {
        let res_obj = resolution.ok_or_else(|| {
            BadRequestError::new_err("resolution must be a positive float or (res_x, res_y) tuple")
        })?;
        let (res_x, res_y) = if let Ok(v) = res_obj.extract::<f64>() {
            (v, v)
        } else if let Ok((rx, ry)) = res_obj.extract::<(f64, f64)>() {
            (rx, ry)
        } else {
            return Err(BadRequestError::new_err(
                "resolution must be a float or (res_x, res_y) tuple",
            ));
        };
        let (model, epsg) = parse_crs_with_epsg(crs)?;
        let mut inner = GeoBox::from_bbox_resolution(bbox, model, res_x, res_y, snap_origin)
            .map_err(tms_err)?;
        if let Some(code) = epsg {
            inner = inner.try_with_epsg(code).map_err(tms_err)?;
        }
        Ok(Self {
            inner,
            crs_label: Some(crs.to_string()),
        })
    }

    /// Construct a metric north-up `GeoBox` centered around WGS84 `(lon, lat)` in its local UTM/UPS CRS.
    #[staticmethod]
    #[pyo3(signature = (lon, lat, width=256, height=256, resolution_m=10.0))]
    fn centered_utm(
        lon: f64,
        lat: f64,
        width: u32,
        height: u32,
        resolution_m: f64,
    ) -> PyResult<Self> {
        let epsg = auto_utm_epsg(lon, lat).map_err(tms_err)?;
        let inner = GeoBox::centered_utm(lon, lat, width, height, resolution_m).map_err(tms_err)?;
        Ok(Self {
            inner,
            crs_label: Some(format!("EPSG:{epsg}")),
        })
    }

    /// Expand this `GeoBox` by `halo` pixels on all four sides.
    fn pad(&self, halo: u32) -> PyResult<Self> {
        let inner = self.inner.pad_pixels(halo).map_err(tms_err)?;
        Ok(Self {
            inner,
            crs_label: self.crs_label.clone(),
        })
    }

    /// Shrink this `GeoBox` by `halo` pixels on all four sides.
    fn crop(&self, halo: u32) -> PyResult<Self> {
        let inner = self.inner.crop_halo(halo).map_err(tms_err)?;
        Ok(Self {
            inner,
            crs_label: self.crs_label.clone(),
        })
    }

    #[getter]
    fn crs(&self) -> String {
        self.crs_string()
    }

    /// 6-float affine transform `(a, b, c, d, e, f)` matching `rasterio.Affine(*gbox.transform)`.
    #[getter]
    fn transform(&self) -> (f64, f64, f64, f64, f64, f64) {
        let t = self.inner.affine;
        (t.a, t.b, t.c, t.d, t.e, t.f)
    }

    /// GDAL GeoTransform `(c, a, b, f, d, e)`.
    #[getter]
    fn gdal_geotransform(&self) -> (f64, f64, f64, f64, f64, f64) {
        let t = self.inner.affine;
        (t.c, t.a, t.b, t.f, t.d, t.e)
    }

    /// `(height, width)` matching NumPy `(H, W)` convention.
    #[getter]
    fn shape(&self) -> (u32, u32) {
        (self.inner.height, self.inner.width)
    }

    #[getter]
    fn width(&self) -> u32 {
        self.inner.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height
    }

    /// Bounding box `[min_x, min_y, max_x, max_y]` in `self.crs`.
    #[getter]
    fn bounds(&self) -> (f64, f64, f64, f64) {
        let b = self.inner.bounds();
        (b[0], b[1], b[2], b[3])
    }

    /// WGS84 geographic bounding box `[min_lon, min_lat, max_lon, max_lat]`.
    #[getter]
    fn bounds_wgs84(&self) -> (f64, f64, f64, f64) {
        let b = self.inner.bounds_wgs84();
        (b[0], b[1], b[2], b[3])
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.cast::<Self>() else {
            return Ok(py.NotImplemented());
        };
        let other = other.borrow();
        let eq = self.inner == other.inner;
        Ok(eq.into_pyobject(py)?.to_owned().into_any().unbind())
    }

    fn __hash__(&self) -> isize {
        let mut h = DefaultHasher::new();
        self.inner.epsg.hash(&mut h);
        format_crs(&self.inner.crs).hash(&mut h);
        let t = self.inner.affine;
        for v in [t.a, t.b, t.c, t.d, t.e, t.f] {
            canonical_f64_bits(v).hash(&mut h);
        }
        self.inner.width.hash(&mut h);
        self.inner.height.hash(&mut h);
        h.finish() as isize
    }

    fn __repr__(&self) -> String {
        format!(
            "GeoBox(crs={:?}, shape=({}, {}), bounds={:?})",
            self.crs_string(),
            self.inner.height,
            self.inner.width,
            self.inner.bounds()
        )
    }
}

/// OGC TileMatrixSet wrapper (`WebMercatorQuad`, `WorldCRS84Quad`, etc.).
#[pyclass(name = "TMS")]
#[derive(Clone)]
pub struct PyTms {
    pub def: &'static TmsDef,
}

#[pymethods]
impl PyTms {
    #[new]
    #[pyo3(signature = (id="WebMercatorQuad"))]
    fn new(id: &str) -> PyResult<Self> {
        let def = lookup_tms(id)
            .ok_or_else(|| BadRequestError::new_err(format!("unknown TileMatrixSet '{id}'")))?;
        Ok(Self { def })
    }

    /// Build a [`GeoBox`] for tile `(z, x, y)` in this TileMatrixSet.
    #[pyo3(signature = (z, x, y, tile_size=None))]
    fn tile_geobox(&self, z: u8, x: u32, y: u32, tile_size: Option<u32>) -> PyResult<PyGeoBox> {
        let gbox = GeoBox::from_tms_tile(self.def, z, x, y, tile_size).map_err(tms_err)?;
        Ok(PyGeoBox {
            inner: gbox,
            crs_label: Some(format!("EPSG:{}", self.def.epsg)),
        })
    }

    #[getter]
    fn id(&self) -> &'static str {
        self.def.id
    }

    #[getter]
    fn crs(&self) -> String {
        format!("EPSG:{}", self.def.epsg)
    }

    #[getter]
    fn minzoom(&self) -> u8 {
        self.def
            .matrices
            .first()
            .and_then(|m| m.id.parse::<u8>().ok())
            .unwrap_or(0)
    }

    #[getter]
    fn maxzoom(&self) -> u8 {
        self.def
            .matrices
            .last()
            .and_then(|m| m.id.parse::<u8>().ok())
            .unwrap_or(0)
    }

    #[staticmethod]
    fn list_all() -> Vec<&'static str> {
        ALL_TMS.iter().map(|t| t.id).collect()
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.cast::<Self>() else {
            return Ok(py.NotImplemented());
        };
        let other = other.borrow();
        let eq = self.def.id == other.def.id && self.def.epsg == other.def.epsg;
        Ok(eq.into_pyobject(py)?.to_owned().into_any().unbind())
    }

    fn __hash__(&self) -> isize {
        let mut h = DefaultHasher::new();
        self.def.id.hash(&mut h);
        self.def.epsg.hash(&mut h);
        h.finish() as isize
    }

    fn __repr__(&self) -> String {
        format!("TMS({:?}, crs='EPSG:{}')", self.def.id, self.def.epsg)
    }
}

#[cfg(test)]
mod tests {
    use pyo3::types::PyDict;

    use super::*;

    #[test]
    fn geobox_and_tms_equality_and_hashing() {
        Python::initialize();
        Python::attach(|py| {
            let g1 = Py::new(
                py,
                PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "EPSG:4326", 10, 10).unwrap(),
            )
            .unwrap();
            let g2 = Py::new(
                py,
                PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "epsg:4326", 10, 10).unwrap(),
            )
            .unwrap();
            let g3 = Py::new(
                py,
                PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "EPSG:4326", 20, 10).unwrap(),
            )
            .unwrap();

            assert!(g1.bind(py).eq(g2.bind(py)).unwrap());
            assert!(!g1.bind(py).eq(g3.bind(py)).unwrap());
            assert!(!g1.bind(py).eq("not a geobox").unwrap());
            assert_eq!(g1.bind(py).hash().unwrap(), g2.bind(py).hash().unwrap());

            // Usable as Python dict keys
            let d = PyDict::new(py);
            d.set_item(g1.bind(py), "tile-a").unwrap();
            let got: String = d.get_item(g2.bind(py)).unwrap().unwrap().extract().unwrap();
            assert_eq!(got, "tile-a");

            let t1 = Py::new(py, PyTms::new("WebMercatorQuad").unwrap()).unwrap();
            let t2 = Py::new(py, PyTms::new("WebMercatorQuad").unwrap()).unwrap();
            let t3 = Py::new(py, PyTms::new("WorldCRS84Quad").unwrap()).unwrap();

            assert!(t1.bind(py).eq(t2.bind(py)).unwrap());
            assert!(!t1.bind(py).eq(t3.bind(py)).unwrap());
            assert!(!t1.bind(py).eq(42).unwrap());
            assert_eq!(t1.bind(py).hash().unwrap(), t2.bind(py).hash().unwrap());

            d.set_item(t1.bind(py), "web-mercator").unwrap();
            let got_tms: String = d.get_item(t2.bind(py)).unwrap().unwrap().extract().unwrap();
            assert_eq!(got_tms, "web-mercator");
        });
    }

    #[test]
    fn parse_crs_valid_forms_and_rejects_invalid() {
        Python::initialize();
        Python::attach(|py| {
            let (m4326, e4326) = parse_crs_with_epsg("EPSG:4326").unwrap();
            assert_eq!(m4326, CrsModel::Geographic);
            assert_eq!(e4326, Some(4326));

            let (m3857, e3857) = parse_crs_with_epsg("  epsg:3857 ").unwrap();
            assert_eq!(m3857, CrsModel::Epsg3857);
            assert_eq!(e3857, Some(3857));

            let (m_num, e_num) = parse_crs_with_epsg("4326").unwrap();
            assert_eq!(m_num, CrsModel::Geographic);
            assert_eq!(e_num, Some(4326));

            let (m_utm, e_utm) = parse_crs_with_epsg("32632").unwrap();
            assert_eq!(e_utm, Some(32632));
            assert_ne!(m_utm, CrsModel::Geographic);

            assert_eq!(parse_crs("OGC:CRS84").unwrap(), CrsModel::Geographic);

            for bad in ["", "   ", "EPSG:notanumber", "UNKNOWN:4326", "9999"] {
                let err = parse_crs_with_epsg(bad).expect_err("invalid CRS must fail");
                assert!(
                    err.is_instance_of::<BadRequestError>(py),
                    "expected BadRequestError for '{bad}', got {err}"
                );
            }
        });
    }

    #[test]
    fn geobox_from_bbox_validates_bounds_dimensions_and_crs() {
        Python::initialize();
        Python::attach(|py| {
            let gb = PyGeoBox::from_bbox([-10.0, 20.0, 30.0, 40.0], "EPSG:4326", 40, 20).unwrap();
            assert_eq!(gb.width(), 40);
            assert_eq!(gb.height(), 20);
            assert_eq!(gb.shape(), (20, 40));
            assert_eq!(gb.crs(), "EPSG:4326");
            assert_eq!(gb.bounds(), (-10.0, 20.0, 30.0, 40.0));
            assert_eq!(gb.transform(), (1.0, 0.0, -10.0, 0.0, -1.0, 40.0));
            assert_eq!(gb.gdal_geotransform(), (-10.0, 1.0, 0.0, 40.0, 0.0, -1.0));

            // In EPSG:4326, min_lon > max_lon is interpreted as an antimeridian-crossing bbox
            let antimeridian =
                PyGeoBox::from_bbox([170.0, -10.0, -170.0, 10.0], "EPSG:4326", 20, 20).unwrap();
            assert!((antimeridian.transform().0 - 1.0).abs() < 1e-9);

            // In projected CRS (EPSG:3857), inverted x is invalid -> BadRequestError
            let err_proj_inv_x = PyGeoBox::from_bbox([10.0, 0.0, 0.0, 10.0], "EPSG:3857", 16, 16)
                .expect_err("inverted x in projected CRS must fail");
            assert!(err_proj_inv_x.is_instance_of::<BadRequestError>(py));

            // Invalid bboxes: inverted y, zero width, zero height, NaN, Inf
            for bad_bbox in [
                [0.0, 10.0, 10.0, 0.0],
                [5.0, 0.0, 5.0, 10.0],
                [0.0, 5.0, 10.0, 5.0],
                [f64::NAN, 0.0, 10.0, 10.0],
                [0.0, 0.0, f64::INFINITY, 10.0],
            ] {
                let err = PyGeoBox::from_bbox(bad_bbox, "EPSG:4326", 16, 16)
                    .expect_err("invalid bbox must fail");
                assert!(
                    err.is_instance_of::<BadRequestError>(py),
                    "expected BadRequestError for {bad_bbox:?}, got {err}"
                );
            }

            // Zero width or height -> BadRequestError
            let err_w = PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "EPSG:4326", 0, 16)
                .expect_err("zero width must fail");
            assert!(err_w.is_instance_of::<BadRequestError>(py));

            let err_h = PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "EPSG:4326", 16, 0)
                .expect_err("zero height must fail");
            assert!(err_h.is_instance_of::<BadRequestError>(py));

            // Unknown CRS -> BadRequestError
            let err_crs = PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "BAD:CRS", 16, 16)
                .expect_err("invalid CRS must fail");
            assert!(err_crs.is_instance_of::<BadRequestError>(py));
        });
    }

    #[test]
    fn geobox_from_bbox_resolution_pad_crop_and_centered_utm_validation() {
        Python::initialize();
        Python::attach(|py| {
            // Scalar float resolution
            let scalar = 0.5f64.into_pyobject(py).unwrap().into_any();
            let gb = PyGeoBox::from_bbox_resolution(
                [0.0, 0.0, 10.0, 5.0],
                "EPSG:4326",
                Some(&scalar),
                false,
            )
            .unwrap();
            assert_eq!(gb.shape(), (10, 20));

            // Tuple (res_x, res_y) resolution with snap_origin=true
            let pair = (0.5f64, 0.25f64).into_pyobject(py).unwrap().into_any();
            let gb_pair = PyGeoBox::from_bbox_resolution(
                [0.0, 0.0, 10.0, 5.0],
                "EPSG:4326",
                Some(&pair),
                true,
            )
            .unwrap();
            assert_eq!(gb_pair.shape(), (20, 20));

            // Missing resolution -> BadRequestError
            let err_none =
                PyGeoBox::from_bbox_resolution([0.0, 0.0, 10.0, 10.0], "EPSG:4326", None, false)
                    .expect_err("None resolution must fail");
            assert!(err_none.is_instance_of::<BadRequestError>(py));

            // Wrong type resolution -> BadRequestError
            let bad_type = "ten".into_pyobject(py).unwrap().into_any();
            let err_type = PyGeoBox::from_bbox_resolution(
                [0.0, 0.0, 10.0, 10.0],
                "EPSG:4326",
                Some(&bad_type),
                false,
            )
            .expect_err("string resolution must fail");
            assert!(err_type.is_instance_of::<BadRequestError>(py));

            // Non-positive resolution -> BadRequestError
            for bad_res in [0.0f64, -1.0f64] {
                let obj = bad_res.into_pyobject(py).unwrap().into_any();
                let err = PyGeoBox::from_bbox_resolution(
                    [0.0, 0.0, 10.0, 10.0],
                    "EPSG:4326",
                    Some(&obj),
                    false,
                )
                .expect_err("non-positive resolution must fail");
                assert!(err.is_instance_of::<BadRequestError>(py));
            }

            // Pad and crop roundtrip + over-crop rejection
            let padded = gb.pad(3).unwrap();
            assert_eq!(padded.shape(), (16, 26));
            let cropped = padded.crop(3).unwrap();
            assert_eq!(cropped.shape(), (10, 20));
            let over_crop = gb.crop(5).expect_err("cropping away entire height must fail");
            assert!(over_crop.is_instance_of::<BadRequestError>(py));

            // centered_utm valid + invalid lat/resolution
            let utm = PyGeoBox::centered_utm(10.0, 45.0, 64, 64, 10.0).unwrap();
            assert_eq!(utm.crs(), "EPSG:32632");
            assert_eq!(utm.shape(), (64, 64));

            let bad_lat = PyGeoBox::centered_utm(10.0, 95.0, 64, 64, 10.0)
                .expect_err("lat > 90 must fail");
            assert!(bad_lat.is_instance_of::<BadRequestError>(py));

            let bad_utm_res = PyGeoBox::centered_utm(10.0, 45.0, 64, 64, 0.0)
                .expect_err("zero resolution_m must fail");
            assert!(bad_utm_res.is_instance_of::<BadRequestError>(py));

            // TMS discovery & validation
            let all_tms = PyTms::list_all();
            assert!(all_tms.contains(&"WebMercatorQuad"));
            assert!(all_tms.contains(&"WorldCRS84Quad"));

            let bad_tms = PyTms::new("DoesNotExist")
                .err()
                .expect("unknown TMS must fail");
            assert!(bad_tms.is_instance_of::<BadRequestError>(py));

            let tms = PyTms::new("WebMercatorQuad").unwrap();
            assert_eq!(tms.id(), "WebMercatorQuad");
            assert_eq!(tms.crs(), "EPSG:3857");
            let tile_gb = tms.tile_geobox(1, 0, 1, Some(256)).unwrap();
            assert_eq!(tile_gb.shape(), (256, 256));
            let bad_tile = tms
                .tile_geobox(0, 2, 0, Some(256))
                .expect_err("out-of-range tile coord must fail");
            assert!(bad_tile.is_instance_of::<BadRequestError>(py));
        });
    }
}
