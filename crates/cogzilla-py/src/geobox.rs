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
fn parse_crs_with_epsg(raw: &str) -> PyResult<(CrsModel, Option<u32>)> {
    let s = raw.trim();
    if let Ok((model, code)) = CrsModel::from_user_str(s) {
        return Ok((model, code));
    }
    if let Ok(code) = s.parse::<u32>() {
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
    if *crs == CrsModel::WEB_MERCATOR {
        "EPSG:3857".to_string()
    } else if *crs == CrsModel::WGS84 {
        "EPSG:4326".to_string()
    } else if *crs == CrsModel::WORLD_MERCATOR {
        "EPSG:3395".to_string()
    } else {
        format!("{crs:?}")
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
mod tests;
