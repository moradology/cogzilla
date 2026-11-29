#![forbid(unsafe_code)]

pub mod gcp;
pub mod parser;
pub mod types;

pub use gcp::{GcpFit, GcpPoly, fit_gcps};
pub use parser::{parse_cog, parse_cog_sparse, parse_gtg_tiff, parse_gtg_tiff_sparse};
pub use types::{
    ByteOrder, CogIndex, Compression, GeoKeys, GtgIfdMeta, GtgIndex, IfdMeta, MaskIfdMeta,
    PlanarConfig, Predictor, TiffError,
};
