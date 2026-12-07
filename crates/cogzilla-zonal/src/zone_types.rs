#![forbid(unsafe_code)]
//! Pure zone data types ([`ZoneValue`], [`ZoneGeometry`], [`ZoneFeature`], [`ZoneReadMetrics`])
//! produced by the FlatGeobuf and GeoParquet zone readers in `cogzilla-catalog` and consumed by
//! burn/polygon rasterization.

use std::collections::BTreeMap;

/// Typed scalar property value decoded from a FlatGeobuf/GeoParquet `Feature`.
#[derive(Debug, Clone, PartialEq)]
pub enum ZoneValue {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    String(String),
    Json(String),
}

/// Typed geometry decoded from a FlatGeobuf/GeoParquet `Feature` (2-D XY coordinates).
#[derive(Debug, Clone, PartialEq)]
pub enum ZoneGeometry {
    Null,
    Point([f64; 2]),
    MultiPoint(Vec<[f64; 2]>),
    LineString(Vec<[f64; 2]>),
    MultiLineString(Vec<Vec<[f64; 2]>>),
    Polygon(Vec<Vec<[f64; 2]>>),
    MultiPolygon(Vec<Vec<Vec<[f64; 2]>>>),
    GeometryCollection(Vec<ZoneGeometry>),
}

impl ZoneGeometry {
    /// Compute `[min_x, min_y, max_x, max_y]` bounding box of finite XY coordinates, if non-empty.
    pub fn bbox(&self) -> Option<[f64; 4]> {
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        let mut any = false;
        self.visit_coords(&mut |x: f64, y: f64| {
            if x.is_finite() && y.is_finite() {
                any = true;
                b[0] = b[0].min(x);
                b[1] = b[1].min(y);
                b[2] = b[2].max(x);
                b[3] = b[3].max(y);
            }
        });
        any.then_some(b)
    }

    fn visit_coords(&self, f: &mut impl FnMut(f64, f64)) {
        match self {
            Self::Null => {}
            Self::Point([x, y]) => f(*x, *y),
            Self::MultiPoint(pts) | Self::LineString(pts) => {
                for &[x, y] in pts {
                    f(x, y);
                }
            }
            Self::MultiLineString(lines) | Self::Polygon(lines) => {
                for ring in lines {
                    for &[x, y] in ring {
                        f(x, y);
                    }
                }
            }
            Self::MultiPolygon(polys) => {
                for poly in polys {
                    for ring in poly {
                        for &[x, y] in ring {
                            f(x, y);
                        }
                    }
                }
            }
            Self::GeometryCollection(parts) => {
                for p in parts {
                    p.visit_coords(f);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ZoneFeature {
    pub id: Option<ZoneValue>,
    pub properties: BTreeMap<String, ZoneValue>,
    pub geometry: ZoneGeometry,
    pub srid: Option<u32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZoneReadMetrics {
    pub bytes_read: u64,
    pub range_requests: usize,
}
