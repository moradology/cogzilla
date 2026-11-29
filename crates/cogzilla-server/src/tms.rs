//! Thin shim re-exporting OGC TileMatrixSet 2.0 definitions from `cogzilla-tms`
//! with `EngineError` conversions for `cogzilla-server` callers.

use std::ops::Deref;

use cogzilla_proj::CrsModel;
pub use cogzilla_tms::{GeoBox, TileMatrixDef, TmsError, auto_utm_epsg, list_all_tms_json};

use crate::engine::EngineError;

impl From<TmsError> for EngineError {
    fn from(err: TmsError) -> Self {
        match err {
            TmsError::UnknownTileMatrixSet(id) => {
                EngineError::NotFound(format!("unknown TileMatrixSet '{id}'"))
            }
            TmsError::UnsupportedCrs { epsg, source } => {
                EngineError::BadRequest(format!("unsupported TMS CRS EPSG:{epsg}: {source}"))
            }
            other => EngineError::BadRequest(other.to_string()),
        }
    }
}

/// Server-facing wrapper around [`cogzilla_tms::TmsDef`] whose [`Self::crs_model`] maps
/// [`TmsError`] directly into [`EngineError`], preserving all existing HTTP handler signatures.
#[derive(Debug, Clone, Copy)]
#[repr(transparent)]
pub struct TmsDef(pub cogzilla_tms::TmsDef);

impl Deref for TmsDef {
    type Target = cogzilla_tms::TmsDef;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl TmsDef {
    pub fn crs_model(&self) -> Result<CrsModel, EngineError> {
        self.0.crs_model().map_err(EngineError::from)
    }
}

const _: () = assert!(cogzilla_tms::ALL_TMS.len() == 13);

pub const ALL_TMS: &[TmsDef] = &[
    TmsDef(cogzilla_tms::ALL_TMS[0]),
    TmsDef(cogzilla_tms::ALL_TMS[1]),
    TmsDef(cogzilla_tms::ALL_TMS[2]),
    TmsDef(cogzilla_tms::ALL_TMS[3]),
    TmsDef(cogzilla_tms::ALL_TMS[4]),
    TmsDef(cogzilla_tms::ALL_TMS[5]),
    TmsDef(cogzilla_tms::ALL_TMS[6]),
    TmsDef(cogzilla_tms::ALL_TMS[7]),
    TmsDef(cogzilla_tms::ALL_TMS[8]),
    TmsDef(cogzilla_tms::ALL_TMS[9]),
    TmsDef(cogzilla_tms::ALL_TMS[10]),
    TmsDef(cogzilla_tms::ALL_TMS[11]),
    TmsDef(cogzilla_tms::ALL_TMS[12]),
];

pub fn lookup_tms(id: &str) -> Option<&'static TmsDef> {
    ALL_TMS.iter().find(|t| t.0.id == id)
}

pub fn get_tms_def_json(id: &str) -> Result<serde_json::Value, EngineError> {
    cogzilla_tms::get_tms_def_json(id).map_err(EngineError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_limits_handle_antimeridian_bounds() {
        let tms = lookup_tms("WorldCRS84Quad").unwrap();
        let m1 = tms.matrix(1).unwrap();
        // RFC 7946 w > e crossing antimeridian
        let (c0, c1, _, _) = tms.tile_limits_for_wgs84_bounds(m1, [170.0, -10.0, -170.0, 10.0]);
        assert_eq!((c0, c1), (0, m1.matrix_width - 1));
        // Unwrapped e > 180 crossing antimeridian
        let (c0b, c1b, _, _) = tms.tile_limits_for_wgs84_bounds(m1, [170.0, -20.0, 190.0, 0.0]);
        assert_eq!((c0b, c1b), (0, m1.matrix_width - 1));
    }

    #[test]
    fn shim_maps_tms_errors_to_http_engine_errors() {
        assert!(matches!(
            get_tms_def_json("DoesNotExist"),
            Err(EngineError::NotFound(_))
        ));
        let proj_err = cogzilla_proj::CrsModel::from_epsg(0).unwrap_err();
        let mapped: EngineError = TmsError::UnsupportedCrs {
            epsg: 0,
            source: proj_err,
        }
        .into();
        assert!(matches!(mapped, EngineError::BadRequest(_)));
    }
}
