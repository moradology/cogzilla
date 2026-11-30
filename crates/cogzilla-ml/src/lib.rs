#![forbid(unsafe_code)]
//! `cogzilla-ml`: standalone, zero-unsafe Rust GeoAI CLI built on `cogzilla-tiler`,
//! `cogzilla-catalog`, `cogzilla-zonal`, `cogzilla-tms`, `cogzilla-parquet`, and
//! `cogzilla-kernel::{geotiff,render::tensor}`.

use thiserror::Error;

pub mod chip;
pub mod inspect;
pub mod manifest;
pub mod morton;
pub mod recipe;
pub mod sample;
pub mod stats;
pub mod stitch;
pub mod zones_loader;

/// Top-level error type for `cogzilla-ml` subcommands and library entrypoints.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MlError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("cogzilla-io error: {0}")]
    CogIo(#[from] cogzilla_io::IoError),
    #[error("tiler error: {0}")]
    Tiler(#[from] cogzilla_tiler::TilerError),
    #[error("catalog error: {0}")]
    Catalog(#[from] cogzilla_catalog::CatalogError),
    #[error("zonal error: {0}")]
    Zonal(#[from] cogzilla_zonal::ZonalError),
    #[error("parquet error: {0}")]
    Parquet(#[from] cogzilla_parquet::ParquetError),
    #[error("tensor framing error: {0}")]
    Tensor(#[from] cogzilla_kernel::render::tensor::TensorError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("projection error: {0}")]
    Proj(#[from] cogzilla_proj::ProjError),
    #[error("TMS error: {0}")]
    Tms(#[from] cogzilla_tms::TmsError),
    #[error("raster error: {0}")]
    Raster(String),
    #[error("patch {patch_id:?} failed: {source}")]
    PatchFailed {
        patch_id: String,
        #[source]
        source: Box<MlError>,
    },
    #[error("patch {patch_id:?} modality {modality:?} ({uri}) failed: {source}")]
    ModalityFailed {
        patch_id: String,
        modality: String,
        uri: String,
        #[source]
        source: Box<MlError>,
    },
}
