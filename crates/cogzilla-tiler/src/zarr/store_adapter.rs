//! Unified [`ByteStoreZarrAdapter<S>`] bridging any [`cogzilla_io::ByteStore`] (plus native
//! `FsStore` local fast path and layered Kerchunk/Icechunk virtual stores) into
//! [`cogzilla_zarr::ZarrStore`] on both native and `wasm32` targets.

use std::future::Future;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use cogzilla_io::{
    ByteStore, ConditionalBytes, IoError, MaybeSend, MemoryByteStore, RemoteValidator, TileByteReq,
};
use cogzilla_zarr::hierarchy::BoxFuture;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_zarr::FsStore;
use cogzilla_zarr::{DecodedChunkToken, ValidatedChunkEntry, ZarrError, ZarrStore};

use crate::error::TilerError;
use crate::zarr::cache::{ZarrCaches, ZarrSourceRevision};

mod adapter;
mod byte_store;
mod errors;
mod ranges;
mod shard_tail;
mod store;
mod validators;

pub use adapter::{AdapterCachePolicy, ByteStoreZarrAdapter, is_remote_zarr_uri};
pub(crate) use adapter::is_mutable_icechunk_ref_key;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) use adapter::local_path_stamp;
pub use byte_store::ZarrByteStore;
pub use errors::{map_io_err, zarr_err_to_tiler_err};
use errors::*;
use validators::*;
use shard_tail::*;
use ranges::*;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
