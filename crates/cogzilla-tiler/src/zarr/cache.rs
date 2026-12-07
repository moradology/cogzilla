//! Per-context Zarr caches (`ZarrCaches`): ref resolution, opened hierarchies, curvilinear BVHs,
//! remote chunks, shard indexes, and observability metrics.

use cogzilla_zarr::hierarchy::{BoxFuture, MaybeSend, MaybeSync};

pub(crate) trait ParquetRefsRevalidator: MaybeSend + MaybeSync {
    fn revalidate_refs<'a>(&'a self) -> BoxFuture<'a, bool>;
    fn refs_generation(&self) -> u64;
}

mod bundle;
mod chunks;
mod geo;
mod hierarchy;
mod refs;
mod revision;
mod shards;
mod timestamp;

pub use bundle::*;
pub use chunks::*;
pub use geo::*;
pub use hierarchy::*;
pub use refs::*;
pub use revision::*;
pub use shards::*;
pub(crate) use timestamp::*;

#[cfg(test)]
use bytes::Bytes;
#[cfg(test)]
use cogzilla_zarr::{ZarrGeo, ZarrHierarchy};
#[cfg(test)]
use std::{
    sync::{Arc, atomic::AtomicU64},
    time::Duration,
};

#[cfg(test)]
mod tests;
