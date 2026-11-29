#![forbid(unsafe_code)]

pub mod error;
pub mod geobox;
pub mod tms;
pub mod utm;

pub use error::TmsError;
pub use geobox::GeoBox;
pub use tms::{
    ALL_TMS, TileMatrixDef, TmsDef, get_tms_def_json, list_all_tms_json, lookup_tms,
};
pub use utm::auto_utm_epsg;
