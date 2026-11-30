//! Zero-unsafe Cloud Optimized GeoTIFF (COG), BigTIFF, GeoKeys, GCP, and RPC metadata parser.
//!
//! Parse TIFF headers and IFD metadata from byte buffers or sparse range fetches via
//! [`parse_cog`] and [`parse_cog_sparse`], inspect CRS metadata via [`CogIndex::epsg`] and
//! [`GeoKeys`], and locate tile byte ranges via [`IfdMeta::tile`].
//!
//! Core raster primitives ([`Affine2D`] and [`SampleType`]) are re-exported at the crate root so
//! callers can work with [`IfdMeta`] without depending on `cogzilla-raster` directly.

#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

pub mod gcp;
mod gdal_meta;
pub mod parser;
pub mod rpc;
pub mod tags;
pub mod types;

pub use cogzilla_raster::{Affine2D, SampleType};
pub use gcp::{GcpFit, GcpPoly, fit_gcps};
pub use parser::{parse_cog, parse_cog_sparse};
pub use rpc::RpcCoeffs;
pub use types::{
    ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, MaskIfdMeta, PlanarConfig, Predictor,
    TiffError, TileLocation,
};
