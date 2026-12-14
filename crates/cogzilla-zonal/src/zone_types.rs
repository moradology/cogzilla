//! Zone data types produced by the FlatGeobuf and GeoParquet zone readers in `cogzilla-catalog`
//! and consumed by burn/polygon rasterization. The format-agnostic geometry and value types come
//! from `exactcover`; [`ZoneFeature`] adds the per-row EWKB SRID the readers report, and
//! [`ZoneReadMetrics`] is Cogzilla-specific reader telemetry.

use std::collections::BTreeMap;

pub use exactcover::{ZoneGeometry, ZoneValue};

/// One zone: optional id, attribute properties, geometry, and the geometry's EWKB SRID (when the
/// source declared one per row).
#[derive(Debug, Clone, PartialEq)]
pub struct ZoneFeature {
    /// Feature id.
    pub id: Option<ZoneValue>,
    /// Attribute properties.
    pub properties: BTreeMap<String, ZoneValue>,
    /// Geometry.
    pub geometry: ZoneGeometry,
    /// Per-row EWKB SRID (`None` when the source carries no per-row SRID).
    pub srid: Option<u32>,
}

impl ZoneFeature {
    /// A feature with `geometry` and no id, properties, or SRID.
    pub fn new(geometry: ZoneGeometry) -> Self {
        Self {
            id: None,
            properties: BTreeMap::new(),
            geometry,
            srid: None,
        }
    }

    /// Builder: set the feature id.
    #[must_use]
    pub fn with_id(mut self, id: ZoneValue) -> Self {
        self.id = Some(id);
        self
    }

    /// Builder: set the per-row SRID.
    #[must_use]
    pub fn with_srid(mut self, srid: u32) -> Self {
        self.srid = Some(srid);
        self
    }

    /// Builder: add a property.
    #[must_use]
    pub fn with_property(mut self, key: impl Into<String>, value: ZoneValue) -> Self {
        self.properties.insert(key.into(), value);
        self
    }

    /// The engine feature (dropping the SRID).
    pub fn into_core(self) -> exactcover::ZoneFeature {
        let mut f = exactcover::ZoneFeature::new(self.geometry);
        f.id = self.id;
        f.properties = self.properties;
        f
    }
}

impl From<exactcover::ZoneFeature> for ZoneFeature {
    fn from(f: exactcover::ZoneFeature) -> Self {
        Self {
            id: f.id,
            properties: f.properties,
            geometry: f.geometry,
            srid: None,
        }
    }
}

/// I/O counters reported by a streaming zone reader.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZoneReadMetrics {
    pub bytes_read: u64,
    pub range_requests: usize,
}
