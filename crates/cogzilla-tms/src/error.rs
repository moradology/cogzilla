use cogzilla_proj::CrsError;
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
        epsg: u32,
        #[source]
        source: CrsError,
    },

    #[error("invalid tile coordinate ({tms}/{z}/{x}/{y})")]
    InvalidTileCoord { tms: String, z: u8, x: u32, y: u32 },

    #[error("invalid GeoBox: {0}")]
    InvalidGeoBox(String),

    #[error("CRS mismatch: GeoBox CRS ({}) is incompatible with EPSG:{actual}",
        .expected.map_or_else(|| "unknown CRS".to_owned(), |code| format!("EPSG:{code}")))]
    CrsMismatch { expected: Option<u32>, actual: u32 },

    #[error("invalid geographic coordinate: lon={lon}, lat={lat}")]
    InvalidCoord { lon: f64, lat: f64 },

    #[error(transparent)]
    Proj(#[from] CrsError),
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
