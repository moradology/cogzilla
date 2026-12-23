//! Unified [`ByteStoreZarrAdapter<S>`] bridging any [`cogzilla_io::ByteStore`] (plus native
//! `FsStore` local fast path and layered Kerchunk/Icechunk virtual stores) into
//! [`cogzilla_zarr::ZarrStore`] on both native and `wasm32` targets.

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_io::{ByteStore, IoError, RemoteValidator, TileByteReq};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_zarr::FsStore;
use cogzilla_zarr::hierarchy::BoxFuture;
use cogzilla_zarr::{DecodedChunkToken, ValidatedChunkEntry, ZarrError, ZarrStore};

use crate::error::TilerError;
use crate::zarr::cache::{ZarrCaches, ZarrSourceRevision};

mod adapter;
mod errors;
mod ranges;
mod shard_tail;
mod store;
mod validators;

pub(crate) use adapter::is_mutable_icechunk_ref_key;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) use adapter::local_path_stamp;
pub use adapter::{AdapterCachePolicy, ByteStoreZarrAdapter, is_remote_zarr_uri};
use errors::*;
pub use errors::{map_io_err, zarr_err_to_tiler_err};
use ranges::*;
use shard_tail::*;
use validators::*;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
