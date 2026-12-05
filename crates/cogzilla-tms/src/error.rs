use cogzilla_proj::ProjError;
use thiserror::Error;

pub use cogzilla_raster::ErrorKind;

/// Errors returned by OGC TileMatrixSet lookups, `GeoBox` construction, and UTM zone selection.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TmsError {
    #[error("unknown TileMatrixSet '{0}'")]
    UnknownTileMatrixSet(String),

    #[error("unsupported TMS CRS EPSG:{epsg}: {source}")]
    UnsupportedCrs {
        epsg: u16,
        #[source]
        source: ProjError,
    },

    #[error("invalid tile coordinate ({tms}/{z}/{x}/{y})")]
    InvalidTileCoord {
        tms: String,
        z: u8,
        x: u32,
        y: u32,
    },

    #[error("invalid GeoBox: {0}")]
    InvalidGeoBox(String),

    #[error("CRS mismatch: GeoBox CRS (EPSG:{expected:?}) is incompatible with EPSG:{actual}")]
    CrsMismatch {
        expected: Option<u16>,
        actual: u16,
    },

    #[error("invalid geographic coordinate: lon={lon}, lat={lat}")]
    InvalidCoord { lon: f64, lat: f64 },

    #[error(transparent)]
    Proj(#[from] ProjError),
}

impl TmsError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::UnknownTileMatrixSet(_) => ErrorKind::NotFound,
            Self::UnsupportedCrs { .. } => ErrorKind::Unsupported,
            Self::InvalidTileCoord { .. } => ErrorKind::OutOfBounds,
            Self::InvalidGeoBox(_) | Self::CrsMismatch { .. } | Self::InvalidCoord { .. } => {
                ErrorKind::InvalidInput
            }
            Self::Proj(p) => p.kind(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tms_error_kind_classifies_every_variant() {
        assert_eq!(
            TmsError::UnknownTileMatrixSet("NoSuchGrid".into()).kind(),
            ErrorKind::NotFound
        );
        assert_eq!(
            TmsError::UnsupportedCrs {
                epsg: 9999,
                source: ProjError::UnsupportedCrs {
                    reason: "unsupported".into(),
                    projected: Some(9999),
                    geographic: None,
                    coord_trans: None,
                },
            }
            .kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            TmsError::InvalidTileCoord {
                tms: "WebMercatorQuad".into(),
                z: 0,
                x: 1,
                y: 0,
            }
            .kind(),
            ErrorKind::OutOfBounds
        );
        assert_eq!(
            TmsError::InvalidGeoBox("width must be > 0".into()).kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            TmsError::CrsMismatch {
                expected: Some(3857),
                actual: 4326,
            }
            .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            TmsError::InvalidCoord {
                lon: f64::NAN,
                lat: 0.0,
            }
            .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            TmsError::Proj(ProjError::UnsupportedCrs {
                reason: "polar".into(),
                projected: Some(3031),
                geographic: None,
                coord_trans: None,
            })
            .kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            TmsError::Proj(ProjError::InvalidCrsString {
                input: "EPSG:nope".into(),
                reason: "not numeric".into(),
            })
            .kind(),
            ErrorKind::InvalidInput
        );
    }
}
