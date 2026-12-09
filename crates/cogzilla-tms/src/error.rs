use cogzilla_proj::ProjError;
use thiserror::Error;

pub use cogzilla_rt::ErrorKind;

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
            Self::Proj(p) => cogzilla_proj::ProjErrorExt::error_kind(p),
        }
    }
}

#[cfg(test)]
mod tests;
