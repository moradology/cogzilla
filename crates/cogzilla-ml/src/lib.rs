#![forbid(unsafe_code)]
//! `cogzilla-ml`: standalone, zero-unsafe Rust GeoAI CLI built on `cogzilla-tiler`
//! and local SafeTensors / WebDataset `.tar` framing (`tensor`).
//!
//! # Example
//!
//! ```
//! use std::collections::BTreeMap;
//! use cogzilla_ml::morton::{morton2d, parse_shard_spec};
//! use cogzilla_ml::tensor::{SafeTensorDtype, TensorEntry, decode_safetensors, encode_safetensors};
//!
//! let key = morton2d(3, 5);
//! assert!(key > 0);
//! assert_eq!(parse_shard_spec("0/4").unwrap(), (0, 4));
//!
//! let payload: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
//! let bytes: Vec<u8> = payload.iter().flat_map(|v| v.to_le_bytes()).collect();
//! let encoded = encode_safetensors(
//!     &[TensorEntry {
//!         name: "image",
//!         dtype: SafeTensorDtype::F32,
//!         shape: &[1, 2, 2],
//!         data: &bytes,
//!     }],
//!     &BTreeMap::new(),
//! )?;
//! let decoded = decode_safetensors(&encoded)?;
//! assert_eq!(decoded.tensors["image"].1, vec![1, 2, 2]);
//! # Ok::<(), cogzilla_ml::tensor::TensorError>(())
//! ```

use thiserror::Error;

pub mod chip;
mod geoparquet_writer;
pub mod inspect;
pub mod manifest;
pub mod morton;
pub mod recipe;
pub mod sample;
pub mod stats;
pub mod stitch;
pub mod tensor;
pub mod zones_loader;

/// Top-level error type for `cogzilla-ml` subcommands and library entrypoints.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MlError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("parquet write error: {0}")]
    ParquetWrite(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("cogzilla-io error: {0}")]
    CogIo(#[from] cogzilla_tiler::IoError),
    #[error("tiler error: {0}")]
    Tiler(#[from] cogzilla_tiler::TilerError),
    #[error("catalog error: {0}")]
    Catalog(#[from] cogzilla_tiler::CatalogError),
    #[error("zonal error: {0}")]
    Zonal(#[from] cogzilla_tiler::ZonalError),
    #[error("parquet error: {0}")]
    Parquet(#[from] parqour::ParquetError),
    #[error("tensor framing error: {0}")]
    Tensor(#[from] crate::tensor::TensorError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("projection error: {0}")]
    Proj(#[from] cogzilla_tiler::CrsError),
    #[error("TMS error: {0}")]
    Tms(#[from] cogzilla_tiler::TmsError),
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
