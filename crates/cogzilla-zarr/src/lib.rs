#![forbid(unsafe_code)]
#![warn(missing_debug_implementations, unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]
//! Pure-Rust Zarr v2 and v3 hierarchy, metadata, codec, georeferencing, and chunk-window reader
//! for serving Zarr stores through cogzilla's format-agnostic render core.
//!
//! # Architecture
//!
//! cogzilla's render core is format-agnostic: everything downstream of decoded blocks —
//! resampling, statistics, colour maps, expressions, terrain — consumes
//! `cogzilla_kernel::BandSource`. A Zarr array maps directly onto that seam: an N-D array
//! (`rank >= 2`) cut into regular or sharded chunks, where an unwritten chunk with a fill value
//! is represented as `None` and handled by the kernel's sparse all-nodata fast path.
//!
//! # Capabilities
//!
//! - **High-level array handle** ([`ZarrArray`], [`ZarrWindow`], [`ZarrWindowData`]):
//!   - [`ZarrArray::open`] opens a Zarr v2 or v3 array by path inside any [`ZarrStore`].
//!   - [`ZarrArray::select_index`] and [`ZarrArray::select_coord`] pin non-spatial dimensions by
//!     positional index or coordinate label (including CF time coordinates).
//!   - [`ZarrArray::read_window`] reads an exact half-open 2-D pixel window preserving the native
//!     stored dtype and sample values.
//!   - [`ZarrArray::read_cf_window`] reads an exact half-open 2-D pixel window with explicit CF
//!     `_FillValue` / `missing_value` masking and `scale_factor` / `add_offset` unpacking.
//! - **Metadata & hierarchies** ([`ArrayMeta`], [`ZarrHierarchy`], [`GroupView`]): parses Zarr v2
//!   (`.zarray`, `.zattrs`, `.zgroup`, consolidated `.zmetadata`) and Zarr v3 (`zarr.json` with
//!   inline `consolidated_metadata` or unconsolidated group walking), plus multiscale pyramids
//!   ([`MultiscalePyramid`]).
//! - **Stores & virtual manifests** ([`ZarrStore`], [`MemoryStore`], [`FsStore`]): pluggable async
//!   store trait with built-in local filesystem and in-memory implementations, plus virtual
//!   reference stores for Kerchunk JSON ([`KerchunkStore`]) and Icechunk repositories
//!   ([`IcechunkStore`]). Remote object-store transport (S3, GCS, Azure, HTTP) is provided by
//!   `cogzilla-io`.
//! - **Sharding & codec pipeline** ([`ShardingConfig`], [`ShardIndexCache`],
//!   [`decode_chunk_bytes`]): decodes Zarr v3 `sharding_indexed` inner chunks and codec chains
//!   ([`SUPPORTED_CODECS`]). Zarr v2 metadata is accepted when it converts to the v3 chain.
//!   The pipeline supports `bytes`, `transpose`, `crc32c`, `fletcher32`, `gzip`, `zlib`, `zstd`,
//!   `lz4`, `blosc`, `shuffle`, `bitshuffle`, `bitround`, `quantize`, `fixedscaleoffset`, `delta`,
//!   `astype`, `vlen-utf8`, and the default features `brotli` and `pcodec`. For v2, `bytes` and
//!   `transpose` are inferred from metadata rather than accepted as codec IDs.
//! - **Georeferencing & grids** ([`ZarrCrs`], [`resolve_crs`], [`ZarrGeo`], [`ZarrGrid`],
//!   [`resolve_geo`]): resolves CF grid-mapping / WKT / PROJJSON CRS metadata and supports
//!   regular affine, 1-D rectilinear ([`RectilinearGrid`]), and 2-D curvilinear
//!   ([`CurvilinearGrid2D`]) coordinate grids.
//! - **N-D selection, window reads & temporal reductions** ([`select_variable`], [`arrange_dims`],
//!   [`parse_sel_params`], [`resolve_sel_indices`], [`ChunkWindowRequest`],
//!   [`TemporalWindowRequest`], [`TemporalOp`]): slices arbitrary `rank >= 2` arrays with
//!   coordinate pinning, reads spatial chunk windows into [`ZarrWindowBlocks`] for
//!   `cogzilla_kernel::BandSource`, and streams single-pass temporal reductions (with optional
//!   [`TemporalCubeGpu`] offload), all guarded by pre-fetch [`ZarrCaps`] and
//!   [`MAX_DECODED_CHUNK_BYTES`] safety caps.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Open a Zarr v2/v3 array, pin dimensions, and read 2-D windows | [`ZarrArray`], [`ZarrArray::open`], [`ZarrArray::select_index`], [`ZarrArray::select_coord`], [`ZarrArray::read_window`], [`ZarrArray::read_cf_window`], [`ZarrWindow`], [`ZarrWindowData`] |
//! | Inspect store hierarchies, groups, and multiscale pyramids | [`ZarrHierarchy`], [`GroupView`], [`GroupMeta`], [`ArrayMeta`], [`ZarrNode`], [`MultiscalePyramid`] |
//! | Plug in local, in-memory, Kerchunk, or Icechunk stores | [`ZarrStore`], [`MemoryStore`], [`FsStore`], [`KerchunkStore`], [`IcechunkStore`], [`VirtualZarrStore`] |
//! | Decode Zarr v2/v3 chunks, filters, and v3 sharded inner chunks | [`decode_chunk_bytes`], [`decode_string_chunk`], [`CodecSpec`], [`ShardingConfig`], [`ShardIndexCache`], [`SUPPORTED_CODECS`] |
//! | Resolve CF/GeoZarr CRS and regular, rectilinear, or curvilinear grids | [`ZarrCrs`], [`resolve_crs`], [`ZarrGeo`], [`ZarrGrid`], [`resolve_geo`], [`RectilinearGrid`], [`CurvilinearGrid2D`] |
//! | Select variables, arrange spatial axes, and parse `sel` / CF time | [`select_variable`], [`arrange_dims`], [`parse_sel_params`], [`resolve_sel_indices`], [`SelDimSpec`], [`CfTimeUnits`], [`CfCalendar`] |
//! | Read spatial chunk windows for `BandSource` with safety caps | [`read_chunk_window`], [`ChunkWindowRequest`], [`ZarrWindowBlocks`], [`PixelWindow`], [`ZarrCaps`] |
//! | Run streaming temporal reductions and timeseries slab reads | [`read_temporal_window_with_caps`], [`read_timeseries_tz_slab`], [`stream_timeseries_chunks`], [`TemporalWindowRequest`], [`TemporalOp`], [`TemporalParams`], [`TemporalCubeGpu`] |
//! | Classify Zarr metadata, codec, and store errors | [`ZarrError`], [`ZarrErrorKind`] |
//!
//! # Example
//!
//! Open an in-memory Zarr v3 array via [`ZarrArray::open`], pin a non-spatial slice with
//! [`ZarrArray::select_index`], and read a 2-D pixel window via [`ZarrArray::read_window`]:
//!
//! ```
//! use cogzilla_raster::PixelWindow;
//! use cogzilla_zarr::{MemoryStore, ZarrArray, ZarrCaps};
//!
//! let mut store = MemoryStore::new();
//! store.insert(
//!     "zarr.json",
//!     br#"{
//!         "zarr_format": 3,
//!         "node_type": "array",
//!         "shape": [2, 2, 2],
//!         "data_type": "float32",
//!         "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 2, 2] } },
//!         "chunk_key_encoding": { "name": "default" },
//!         "fill_value": "NaN",
//!         "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
//!         "dimension_names": ["time", "y", "x"]
//!     }"#,
//! );
//! let chunk_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
//!     .into_iter()
//!     .flat_map(f32::to_le_bytes)
//!     .collect();
//! store.insert("c/1/0/0", chunk_bytes);
//!
//! let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
//! rt.block_on(async {
//!     let array = ZarrArray::open(&store, "/").await.unwrap();
//!     assert_eq!(array.shape(), &[2, 2, 2]);
//!
//!     let slice = array.select_index("time", 1).unwrap();
//!     let window = slice.read_window(PixelWindow::new(0..2, 0..2).unwrap()).await.unwrap();
//!     assert_eq!(window.as_f32_slice(), Some([1.0, 2.0, 3.0, 4.0].as_slice()));
//! });
//!
//! let caps = ZarrCaps::default();
//! assert!(caps.max_chunks_per_request > 0);
//! ```

#[cfg(not(target_arch = "wasm32"))]
macro_rules! trace_debug {
    ($($arg:tt)*) => {
        tracing::debug!($($arg)*)
    };
}

#[cfg(target_arch = "wasm32")]
macro_rules! trace_debug {
    ($($arg:tt)*) => {};
}

#[cfg(not(target_arch = "wasm32"))]
macro_rules! trace_warn {
    ($($arg:tt)*) => {
        tracing::warn!($($arg)*)
    };
}

#[cfg(target_arch = "wasm32")]
macro_rules! trace_warn {
    ($($arg:tt)*) => {};
}

pub(crate) use {trace_debug, trace_warn};

pub(crate) mod array;
mod codec_primitives;
pub mod codecs;
pub mod crs;
pub(crate) mod curvilinear;
pub mod decode_pool;
mod dtype;
mod error;
mod fill;
#[doc(hidden)]
pub mod fixture;
pub mod geo;
pub mod hierarchy;
pub mod icechunk;
pub mod kerchunk;
mod meta;
pub(crate) mod multiscales;
pub mod reader;
mod scientific;
pub(crate) mod sel;
pub mod select;
pub mod sharding;
pub mod store;
pub(crate) mod temporal;
mod validity;
mod virtual_bridge;
pub mod virtual_store;

#[cfg(test)]
mod lz4_tests;
pub use array::{SelectedDim, ZarrArray, ZarrWindow, ZarrWindowData};
pub use codecs::{
    MAX_DECODED_CHUNK_BYTES, SUPPORTED_CODECS, decode_chunk_bytes, decode_string_chunk,
    hdf5_fletcher32,
};
pub use cogzilla_raster::ByteRange;
pub use crs::{ZarrCrs, resolve_crs, resolve_crs_with_units};
pub use curvilinear::{CurvilinearCursor, CurvilinearGrid2D};
pub use geo::{
    RectilinearAxis, RectilinearGrid, ZarrGeo, ZarrGrid, read_coord_1d, read_coord_1d_values,
    read_coord_1d_values_with_caps, read_coord_1d_with_caps, read_coord_2d, resolve_geo,
    resolve_geo_with_caps,
};
pub use hierarchy::{
    FsStore, GroupMeta, GroupView, MemoryStore, OpenMode, ZarrHierarchy, ZarrNode,
};
pub use icechunk::{IcechunkRef, IcechunkStore};
pub use kerchunk::{KerchunkStore, MAX_KERCHUNK_MANIFEST_BYTES, is_kerchunk_json_path};
pub use multiscales::{MultiscaleLevel, MultiscalePyramid, MultiscaleTransform};
pub use reader::{
    ChunkWindow, ChunkWindowRequest, DEFAULT_MAX_CHUNKS_PER_REQUEST,
    DEFAULT_MAX_CURVILINEAR_COORD_BYTES, DEFAULT_MAX_DECODED_WINDOW_BYTES,
    DEFAULT_MAX_TIMESERIES_CHUNKS, ExactInt64Block, ExactInt64BlockData, ExactInt64Nodata,
    MAX_CURVILINEAR_COORD_BYTES, PixelWindow, SparseChunksRequest, TemporalChunkPlan,
    TemporalCubeGpu, TemporalGpuSession, TemporalGpuSlotBatch, TemporalSlabSlice,
    TemporalWindowRequest, TimeseriesTzSlab, TimeseriesTzSlabRequest,
    ZARR_MAX_CHUNKS_PER_REQUEST_ENV, ZARR_MAX_COORD_BYTES_ENV, ZARR_MAX_DECODED_WINDOW_BYTES_ENV,
    ZARR_MAX_TIMESERIES_CHUNKS_ENV, ZarrCaps, ZarrExactInt64Window, ZarrSampledBlocks,
    ZarrSparseChunks, ZarrWindowBlocks, read_chunk_window, read_sparse_chunks_for_band_with_caps,
    read_strided_chunk_sample_for_band_with_caps, read_strided_chunk_sample_with_nodata,
    read_strided_chunk_sample_with_nodata_and_probe, read_temporal_window_nd_with_caps_and_gpu,
    read_temporal_window_with_caps, read_temporal_window_with_caps_and_gpu,
    read_timeseries_tz_slab, read_timeseries_tz_slab_with_probe, stream_timeseries_chunks,
    stream_timeseries_chunks_with_probe,
};
pub use sel::{
    CfCalendar, CfTimeUnits, CoordValues, SelDimSpec, SelMethod, parse_sel_params,
    resolve_sel_indices, resolve_sel_indices_values, resolve_sel_range_indices,
    resolve_sel_range_indices_for_array, resolve_sel_range_indices_values,
};
pub use select::{
    ArrangedDims, NonSpatialAxis, SelectedVariable, arrange_dims, check_vector_pair,
    select_variable, select_variables, valid_min_max,
};
pub use sharding::{IndexLocation, ShardIndex, ShardIndexCache, ShardingConfig};
pub use store::{
    BoxFuture, ChunkLocation, DecodedChunkClaim, DecodedChunkFlightLeader, DecodedChunkToken,
    DecodedFlightResult, MaybeSend, MaybeSync, RefsGeneration, ShardIndexTail, ValidatedChunkEntry,
    VirtualChunkResolver, ZarrStore, is_local_or_non_remote_uri,
};
pub use temporal::{
    MAX_THEIL_SEN_SLICES, TemporalOp, TemporalParams, TemporalSlice, TrendUnit,
    harmonic_angular_freq, normalize_temporal_slices, parse_temporal_op, resolve_trend_unit,
    temporal_accumulator_bytes_per_pixel,
};
pub use virtual_store::{VirtualZarrStore, fetch_chunk_payloads};

pub use cogzilla_raster::{Affine2D, SampleType};
pub use dtype::{Endianness, StringDtype, parse_codec_dtype, parse_v2_dtype, parse_v3_dtype};
pub use error::{ZarrError, ZarrErrorKind};
pub use fill::StorageFillValue;
pub use meta::{
    ArrayMeta, ChunkKeyEncoding, CodecSpec, UnreadableArray, UnreadableCause, ZarrVersion,
};

use fill::{cf_scalar, decode_storage_fill_value, packed_f16, push_unique_f64};
use meta::{object_map, parse_bytes_codec_endian};

#[cfg(test)]
use base64::Engine as _;
#[cfg(test)]
use serde_json::Value;

#[cfg(test)]
mod tests;
