//! Zero-unsafe Cloud Optimized GeoTIFF (COG), BigTIFF, GeoKeys, GCP, and RPC metadata parser.
//!
//! Parse TIFF headers and IFD metadata from byte buffers or sparse range fetches via
//! [`parse_cog`] and [`HeaderBytes`], inspect CRS metadata via [`CogIndex::epsg`] and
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
//! | Parse a COG / BigTIFF from sparse byte-range fetches | [`HeaderBytes`], [`HeaderBytes::parse`], [`HeaderParse`] |
//! | Inspect IFD dimensions, bands, dtype, and geotransform | [`IfdMeta`], [`SampleType`], [`Affine2D`] |
//! | Look up a checked tile/strip descriptor and decode typed samples | [`CogIndex::block`], [`TiffBlock`], [`TiffBlock::decode_from_slice`], [`DecodedTiffBand`] |
//! | Look up a compressed tile or strip byte range | [`IfdMeta::tile`], [`TileLocation`] |
//! | Read CRS, EPSG code, and GeoKey directory metadata | [`CogIndex::epsg`], [`GeoKeys`] |
//! | Access internal transparency mask IFDs | [`MaskIfdMeta`] |
//! | Parse Ground Control Points (GCPs) from tiepoints | [`fit_gcps`], [`GcpPoly`], [`GcpFit`], [`gcp`] |
//! | Parse Rational Polynomial Coefficients (RPC) metadata | [`RpcCoeffs`], [`rpc::parse_rpc_tag_50844`], [`rpc::parse_rpc_rpb`] |
//! | Write uncompressed, DEFLATE, or ZSTD GeoTIFFs / COGs | [`geotiff::try_write_geotiff`], [`geotiff::try_write_geotiff_with_options`], [`geotiff::try_write_geotiff_affine_with_options`], [`geotiff::try_write_geotiff_tiled_with_options`], [`geotiff::GeoTiffWriteOptions`] |
//! | Encode RGBA, `f32`, or `.npy` arrays to GeoTIFF | [`geotiff::encode_geotiff_rgba`], [`geotiff::encode_geotiff_f32`], [`geotiff::encode_geotiff_from_f32_npy`] |
//!
//! # Example
//!
//! ```
//! use cogzilla_raster::{BandIndex, SampleValue};
//! use cogzilla_tiff::geotiff::encode_geotiff_f32;
//! use cogzilla_tiff::parse_cog;
//!
//! let values: [f32; 4] = [10.0, 20.0, 30.0, 40.0];
//! let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
//! let tiff = encode_geotiff_f32(2, 2, &raw, [0.0, 0.0, 2.0, 2.0], 4326, false);
//!
//! let index = parse_cog(&tiff)?;
//! assert_eq!(index.epsg(), Some(4326));
//! let block = index
//!     .block(0, (0, 0), BandIndex::new(1).unwrap())?
//!     .expect("populated tile");
//! let decoded = block.decode_from_slice(&tiff)?;
//! let first = decoded.sample(0).expect("pixel (0, 0)");
//! assert!(first.valid);
//! assert_eq!(first.value, SampleValue::F32(10.0));
//! # Ok::<(), cogzilla_tiff::TiffError>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

pub mod block;
mod convert;
#[cfg(all(any(test, feature = "test-util"), feature = "writer"))]
pub mod fixture;
#[cfg(any(test, feature = "test-util"))]
pub mod fixture_gtg;
pub mod gcp;
#[cfg(feature = "writer")]
pub mod geotiff;
pub mod parser;
pub mod rpc;
pub mod tags;
pub mod types;

pub use block::{
    DecodedTiffBand, MaskBlockPlan, MaskOverlapPiece, SidecarTileRange, TiffBlock, ValiditySidecar,
    mask_grid_matches_ifd,
};
pub use cogzilla_codec::{
    BlockDecodeOptions, BlockLayout, ByteOrder, CodecError, Compression, MaskBlockLayout,
    PlanarConfig, Predictor,
};
pub use cogzilla_raster::{Affine2D, GcpFit, GcpPoly, GeoKeys, RpcCoeffs, SampleType, fit_gcps};
#[cfg(feature = "writer")]
pub use geotiff::{reencode_staged_geotiff_if_needed, try_reencode_staged_geotiff_if_needed};
pub use parser::gtg::{GridIfd, parse_grid_ifds};
pub use parser::{HeaderBytes, HeaderParse, parse_cog, parse_gdal_nodata};
pub use types::{
    CogIndex, ErrorKind, Georef, IfdMeta, MaskIfdMeta, TiffError, TileLocation, photometric_name,
};

#[cfg(all(test, feature = "writer"))]
mod parse_decode_tests;
