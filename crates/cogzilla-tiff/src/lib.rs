#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

pub mod gcp;
pub mod parser;
pub mod rpc;
pub mod types;

pub use gcp::{GcpFit, GcpPoly, fit_gcps};
pub use parser::{parse_cog, parse_cog_sparse};
pub use rpc::RpcCoeffs;
pub use types::{
    ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, MaskIfdMeta, PlanarConfig, Predictor,
    TiffError,
};
