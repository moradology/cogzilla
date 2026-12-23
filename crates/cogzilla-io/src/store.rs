#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod block_fetch;
mod blocks;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) mod builder;
mod header;
mod opened;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod ranges;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod registry;
mod uri;

#[doc(hidden)]
pub use blocks::heavy_lane_permits;
pub use blocks::{fetch_cog_blocks_with_store, ifd_has_alpha_or_mask};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use builder::CogStoreBuilder;
pub use cogzilla_raster::grid::pick_strided_coords;
pub use header::{
    INITIAL_HEADER_FETCH_BYTES, MAX_HEADER_DISCOVERY_BYTES, MAX_HEADER_DISCOVERY_ITERS,
    open_cog_from_header, open_cog_with_store,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use opened::SourceFreshness;
#[doc(hidden)]
pub use opened::next_dataset_id;
pub(crate) use opened::sparse_tile_for_cog;
pub use opened::{CoarseBlockSample, OpenedCog};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use ranges::{
    DEFAULT_RANGE_GAP_KB, MAX_RANGE_GAP_KB, RANGE_GAP_KB_ENV, range_gap_threshold_bytes,
    range_gap_threshold_bytes_from_lookup,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) use ranges::{GapStashContext, PhysicalBlockIndex, stash_gap_blocks_indexed};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use registry::{CogSourceVersion, CogStore, InvalidatedSource, InvalidationDelta};
pub use uri::ConditionalBytes;

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
use test_imports::*;

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod test_imports {
    pub(super) use super::blocks::validate_block_request_caps;
    pub(super) use super::builder::{
        apply_custom_ca_certs, custom_ca_bundle_paths_from, load_custom_ca_certs_from_paths,
        parse_pem_ca_certs,
    };
    pub(super) use super::registry::{MAX_NODATA_VIEWS, MAX_RPC_VIEWS, RpcViewKey, file_inode};
    pub(super) use crate::backend::{CogSource, IoError, TileByteReq};
    pub(super) use crate::byte_store::MAX_BLOCKS_PER_REQUEST;
    pub(super) use crate::cache::{BlockKey, LookupResult, SingleflightBlockCache};
    pub(super) use crate::limiter::upstream_origin_key;
    pub(super) use cogzilla_codec::DecodedTile;
    pub(super) use cogzilla_tiff::{PlanarConfig, TiffError, ValiditySidecar, parse_cog};
    pub(super) use std::sync::Arc;
    pub(super) use std::sync::atomic::{AtomicU64, Ordering};
    pub(super) use std::time::Duration;
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests;
