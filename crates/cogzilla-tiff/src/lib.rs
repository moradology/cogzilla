//! Zero-unsafe Cloud Optimized GeoTIFF (COG), BigTIFF, GeoKeys, GCP, and RPC metadata parser.
//!
//! Parse TIFF headers and IFD metadata from byte buffers or sparse range fetches via
//! [`parse_cog`] and [`parse_cog_sparse`], inspect CRS metadata via [`CogIndex::epsg`] and
//! [`GeoKeys`], and locate tile byte ranges via [`IfdMeta::tile`].
//!
//! Core raster primitives ([`Affine2D`] and [`SampleType`]) are re-exported at the crate root so
//! callers can work with [`IfdMeta`] without depending on `cogzilla-raster` directly.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Parse a COG / BigTIFF from a contiguous buffer | [`parse_cog`], [`CogIndex`], [`TiffError`] |
//! | Parse a COG / BigTIFF from sparse byte-range fetches | [`parse_cog_sparse`] |
//! | Inspect IFD dimensions, bands, dtype, and geotransform | [`IfdMeta`], [`SampleType`], [`Affine2D`] |
//! | Look up a checked tile/strip descriptor and decode typed samples | [`CogIndex::block`], [`TiffBlock`], [`DecodedTiffBand`] |
//! | Look up a compressed tile or strip byte range | [`IfdMeta::tile`], [`TileLocation`] |
//! | Read CRS, EPSG code, and GeoKey directory metadata | [`CogIndex::epsg`], [`GeoKeys`] |
//! | Access internal transparency mask IFDs | [`MaskIfdMeta`] |
//! | Parse Ground Control Points (GCPs) from tiepoints | [`fit_gcps`], [`GcpPoly`], [`GcpFit`], [`gcp`] |
//! | Parse Rational Polynomial Coefficients (RPC) metadata | [`RpcCoeffs`], [`rpc::parse_rpc_tag_50844`], [`rpc::parse_rpc_rpb`] |
//! | Write uncompressed, DEFLATE, or ZSTD GeoTIFFs / COGs | [`geotiff::try_write_geotiff`], [`geotiff::try_write_geotiff_with_options`], [`geotiff::write_geotiff`], [`geotiff::write_geotiff_with_options`], [`geotiff::GeoTiffWriteOptions`] |
//! | Encode RGBA, `f32`, or `.npy` arrays to GeoTIFF | [`geotiff::encode_geotiff_rgba`], [`geotiff::encode_geotiff_f32`], [`geotiff::encode_geotiff_from_f32_npy`] |

#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

pub mod block;
pub mod gcp;
mod gdal_meta;
pub mod geotiff;
pub mod parser;
pub mod rpc;
pub mod tags;
pub mod types;

pub use block::{DecodedTiffBand, TiffBlock};
pub use cogzilla_codec::{
    BlockDecodeOptions, BlockLayout, ByteOrder, CodecError, Compression, MaskBlockLayout,
    PlanarConfig, Predictor,
};
pub use cogzilla_raster::{Affine2D, GcpFit, GcpPoly, GeoKeys, RpcCoeffs, SampleType, fit_gcps};
pub use parser::{parse_cog, parse_cog_sparse, parse_gdal_nodata};
pub use types::{CogIndex, IfdMeta, MaskIfdMeta, TiffError, TileLocation, photometric_name};
