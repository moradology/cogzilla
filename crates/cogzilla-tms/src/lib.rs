#![forbid(unsafe_code)]

pub mod error;
pub mod geobox;
pub mod tms;
pub mod utm;

pub use cogzilla_proj::CrsModel;
pub use cogzilla_raster::Affine2D;
pub use error::TmsError;
pub use geobox::{DEFAULT_MAX_GEOBOX_DIM, GeoBox};
pub use tms::{
    ALL_TMS, TileMatrixDef, TmsDef, get_tms_def_json, list_all_tms_json, lookup_tms,
    lookup_tms_or_err,
};
pub use utm::auto_utm_epsg;
