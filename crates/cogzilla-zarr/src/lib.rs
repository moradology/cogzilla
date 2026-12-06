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
//!   Accepted v2 codec IDs are `blosc`, `zstd`, `zlib`, `gzip`, `lz4`, `shuffle`, `bitshuffle`,
//!   `fletcher32`, `crc32c`, `fixedscaleoffset`, `delta`, `astype`, `quantize`, `bitround`,
//!   `pcodec`, and `vlen-utf8`.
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

pub mod array;
pub mod blosc;
mod codec_primitives;
pub mod codecs;
pub mod crs;
pub mod curvilinear;
pub mod decode_pool;
#[doc(hidden)]
pub mod fixture;
pub mod geo;
pub mod hierarchy;
pub mod icechunk;
pub mod kerchunk;
pub mod multiscales;
pub mod reader;
mod scientific;
pub mod sel;
pub mod select;
pub mod sharding;
pub mod store;
pub mod temporal;
mod validity;
pub mod virtual_store;

#[cfg(test)]
mod lz4_tests;

use std::collections::BTreeMap;

use base64::Engine as _;
use serde_json::Value;

pub use array::{SelectedDim, ZarrArray, ZarrWindow, ZarrWindowData};
pub use codecs::{
    MAX_DECODED_CHUNK_BYTES, SUPPORTED_CODECS, decode_chunk_bytes, decode_string_chunk,
    hdf5_fletcher32,
};
pub use icechunk::{IcechunkRef, IcechunkStore};
pub use store::{
    BoxFuture, ChunkLocation, DecodedChunkToken, MaybeSend, MaybeSync, RefsGeneration,
    ShardIndexTail, ValidatedChunkEntry, VirtualChunkResolver, ZarrStore,
    is_local_or_non_remote_uri,
};
pub use virtual_store::{VirtualZarrStore, fetch_chunk_payloads};
pub use crs::{ZarrCrs, resolve_crs, resolve_crs_with_units};
pub use curvilinear::{CurvilinearCursor, CurvilinearGrid2D};
pub use geo::{
    RectilinearAxis, RectilinearGrid, ZarrGeo, ZarrGrid, read_coord_1d, read_coord_1d_values,
    read_coord_1d_values_with_caps, read_coord_1d_with_caps, read_coord_2d, resolve_geo,
    resolve_geo_with_caps,
};
pub use hierarchy::{FsStore, GroupMeta, GroupView, MemoryStore, OpenMode, ZarrHierarchy, ZarrNode};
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
    ZarrSparseChunks, ZarrWindowBlocks, read_chunk_window,
    read_sparse_chunks_for_band_with_caps, read_strided_chunk_sample_for_band_with_caps, read_strided_chunk_sample_with_nodata,
    read_temporal_window_nd_with_caps_and_gpu, read_temporal_window_with_caps,
    read_temporal_window_with_caps_and_gpu, read_timeseries_tz_slab, stream_timeseries_chunks,
};
pub use sel::{
    CfCalendar, CfTimeUnits, CoordValues, SelDimSpec, SelMethod, parse_sel_params,
    resolve_sel_indices, resolve_sel_indices_values, resolve_sel_range_indices,
};
pub use select::{
    ArrangedDims, NonSpatialAxis, SelectedVariable, arrange_dims, select_variable,
    select_variables, valid_min_max,
};
pub use sharding::{IndexLocation, ShardIndex, ShardIndexCache, ShardingConfig};
pub use temporal::{
    MAX_THEIL_SEN_SLICES, TemporalOp, TemporalParams, TemporalSlice, TrendUnit,
    harmonic_angular_freq, normalize_temporal_slices, parse_temporal_op, resolve_trend_unit,
};

/// High-level cause classification for [`ZarrError`], aliased to [`cogzilla_raster::ErrorKind`].
pub type ZarrErrorKind = cogzilla_raster::ErrorKind;

/// Anything that can go wrong reading Zarr metadata, navigating a store, or decoding chunks.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ZarrError {
    #[error("metadata is not valid JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("metadata field {field} is missing")]
    MissingField { field: &'static str },
    #[error("metadata field {field} has an unexpected shape: {detail}")]
    BadField { field: &'static str, detail: String },
    #[error("unsupported zarr format version {0} (this build reads v2 and v3)")]
    UnsupportedVersion(u64),
    #[error("unsupported data type {0}")]
    UnsupportedSampleType(String),
    #[error("array has {0} dimensions; at least 2 dimensions are required")]
    UnsupportedRank(usize),
    #[error("prefix is not a Zarr store (looked for {searched})")]
    NotAZarrStore { searched: &'static str },
    #[error("group {path:?} not found in Zarr store")]
    GroupNotFound { path: String },
    #[error("store I/O error on key {key:?}: {message}")]
    Io { key: String, message: String },
    /// The metadata names a codec this build does not implement (HTTP 501), as opposed to
    /// malformed metadata ([`ZarrError::BadField`], HTTP 400).
    #[error("metadata field {field} has an unsupported codec id {codec} (accepted ids: {supported})")]
    UnsupportedCodecId {
        field: &'static str,
        codec: String,
        supported: String,
    },
    #[error("unsupported codec {codec:?} on chunk {chunk_key:?} (supported: {supported})")]
    UnsupportedCodec {
        codec: String,
        chunk_key: String,
        supported: &'static str,
    },
    #[error("codec {codec:?} failed on chunk {chunk_key:?}: {detail}")]
    Codec {
        codec: String,
        chunk_key: String,
        detail: String,
    },
    #[error("chunk {chunk_key:?} decoded size {bytes} exceeds cap {cap} bytes")]
    ChunkTooLarge {
        chunk_key: String,
        bytes: usize,
        cap: usize,
    },
    #[error("chunk {chunk_key:?} is missing and array has no fill value")]
    MissingChunk { chunk_key: String },
    #[error("invalid pixel or band selection: {detail}")]
    InvalidSelection { detail: String },
    #[error("unsupported CRS {crs:?}: {detail}")]
    UnsupportedCrs { crs: String, detail: String },
    #[error("irregular or curvilinear grid on dimension {dim:?} at index {index}: {detail}")]
    IrregularGrid {
        dim: String,
        index: usize,
        detail: String,
    },
    #[error("variable {requested:?} not found (available variables: {available:?})")]
    VariableNotFound {
        requested: String,
        available: Vec<String>,
    },
    #[error("variable parameter is required or ambiguous (available variables: {available:?})")]
    AmbiguousVariable { available: Vec<String> },
    #[error("invalid sel parameter: {detail}")]
    InvalidSel { detail: String },
    #[error("sel value {requested:?} for dimension {dim:?} is outside available range [{min}, {max}]")]
    SelOutOfRange {
        dim: String,
        requested: String,
        min: String,
        max: String,
    },
    #[error("unsupported CF calendar {calendar:?}: {detail}")]
    UnsupportedCalendar { calendar: String, detail: String },
    #[error("store or key {key:?} not found at origin")]
    NotFound { key: String },
    #[error("{detail}")]
    OutOfBounds { detail: String },
    #[error("unsupported store operation: {detail}")]
    UnsupportedOperation { detail: String },
    #[error("access forbidden: {0}")]
    Forbidden(String),
    #[error("origin refused access to {key:?} (HTTP {status})")]
    UpstreamRefused { key: String, status: u16 },
    #[error("origin timed out reading {key:?}: {detail}")]
    UpstreamTimeout { key: String, detail: String },
    #[error("origin error or truncated response reading {key:?}: {detail}")]
    UpstreamError { key: String, detail: String },
    #[error("source object {key:?} changed concurrently during read")]
    SourceChanged { key: String },
    #[error("request {kind} ({computed}) exceeds configured cap ({cap})")]
    CapExceeded {
        kind: &'static str,
        computed: usize,
        cap: usize,
    },
    #[error("{0}")]
    Work(#[from] cogzilla_raster::WorkError),
}

impl ZarrError {
    /// Classify this error into a high-level [`ZarrErrorKind`] cause.
    pub fn kind(&self) -> ZarrErrorKind {
        match self {
            Self::NotFound { .. }
            | Self::GroupNotFound { .. }
            | Self::VariableNotFound { .. }
            | Self::MissingChunk { .. } => ZarrErrorKind::NotFound,
            Self::OutOfBounds { .. } | Self::SelOutOfRange { .. } => ZarrErrorKind::OutOfBounds,
            Self::Forbidden(_) | Self::UpstreamRefused { .. } => ZarrErrorKind::Forbidden,
            Self::UpstreamTimeout { .. } => ZarrErrorKind::Timeout,
            Self::Work(cogzilla_raster::WorkError::Cancelled) => ZarrErrorKind::Cancelled,
            Self::CapExceeded { .. } | Self::ChunkTooLarge { .. } | Self::Work(_) => {
                ZarrErrorKind::LimitExceeded
            }
            Self::UnsupportedVersion(_)
            | Self::UnsupportedSampleType(_)
            | Self::UnsupportedRank(_)
            | Self::UnsupportedCodec { .. }
            | Self::UnsupportedCodecId { .. }
            | Self::UnsupportedCrs { .. }
            | Self::IrregularGrid { .. }
            | Self::UnsupportedCalendar { .. }
            | Self::UnsupportedOperation { .. } => ZarrErrorKind::Unsupported,
            Self::InvalidSelection { .. }
            | Self::InvalidSel { .. }
            | Self::AmbiguousVariable { .. }
            | Self::NotAZarrStore { .. } => ZarrErrorKind::InvalidInput,
            Self::Json(_)
            | Self::MissingField { .. }
            | Self::BadField { .. }
            | Self::Codec { .. } => ZarrErrorKind::Corrupt,
            Self::UpstreamError { .. } | Self::SourceChanged { .. } => ZarrErrorKind::Upstream,
            Self::Io { .. } => ZarrErrorKind::Io,
        }
    }
}

/// Which revision of the Zarr specification a store was written to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZarrVersion {
    V2,
    V3,
}

/// Byte order of the stored samples. Zarr v3 carries this in the `bytes` codec rather than the
/// dtype, so it is kept beside [`SampleType`] instead of inside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endianness {
    Little,
    Big,
}

pub use cogzilla_raster::{Affine2D, SampleType};

/// String coordinate dtype (used by non-spatial label axes such as forecast members or scenarios).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StringDtype {
    /// NumPy fixed-length byte/ASCII string (`|S<N>`).
    FixedBytes(usize),
    /// NumPy fixed-length UCS-4/UTF-32 string (`<U<N>`, `>U<N>`).
    FixedUtf32 { len: usize, endianness: Endianness },
    /// Variable-length UTF-8 string (`|O` + numcodecs `vlen-utf8`, or Zarr v3 `string`).
    VlenUtf8,
}

impl StringDtype {
    pub fn label(&self) -> String {
        match self {
            StringDtype::FixedBytes(n) => format!("|S{n}"),
            StringDtype::FixedUtf32 { len, endianness } => {
                let prefix = match endianness {
                    Endianness::Little => '<',
                    Endianness::Big => '>',
                };
                format!("{prefix}U{len}")
            }
            StringDtype::VlenUtf8 => "string".to_string(),
        }
    }
}

/// Parse a Zarr v2 dtype string such as `"<f4"`, `">i2"` or `"|u1"`.
pub fn parse_v2_dtype(s: &str) -> Result<(SampleType, Endianness), ZarrError> {
    let mut chars = s.chars();
    let (endian, rest) = match chars.next() {
        Some('<') => (Endianness::Little, chars.as_str()),
        Some('>') => (Endianness::Big, chars.as_str()),
        // `|` means "not applicable" (single-byte types); anything else is an implicit
        // native-order spelling, and every store we care about is little-endian.
        Some('|') | Some('=') => (Endianness::Little, chars.as_str()),
        _ => (Endianness::Little, s),
    };
    let dt = parse_v2_dtype_code(rest)?;
    Ok((dt, endian))
}

fn parse_v2_dtype_code(rest: &str) -> Result<SampleType, ZarrError> {
    match rest {
        "b1" => Ok(SampleType::Bool),
        "i1" => Ok(SampleType::Int8),
        "i2" => Ok(SampleType::Int16),
        "i4" => Ok(SampleType::Int32),
        "i8" => Ok(SampleType::Int64),
        "u1" => Ok(SampleType::Uint8),
        "u2" => Ok(SampleType::Uint16),
        "u4" => Ok(SampleType::Uint32),
        "u8" => Ok(SampleType::Uint64),
        "f2" => Ok(SampleType::Float16),
        "f4" => Ok(SampleType::Float32),
        "f8" => Ok(SampleType::Float64),
        "c8" => Ok(SampleType::CFloat32),
        "c16" => Ok(SampleType::CFloat64),
        other => Err(ZarrError::UnsupportedSampleType(other.to_string())),
    }
}

/// Parse either a Zarr v3 dtype name (`"float64"`, `"int16"`) or a NumPy/Zarr v2 typestr
/// (`"<f8"`, `">i2"`, `"|u1"`, `"f4"`), returning the [`SampleType`] and any explicit byte order.
pub fn parse_codec_dtype(s: &str) -> Result<(SampleType, Option<Endianness>), ZarrError> {
    if let Some(dt) = SampleType::from_numpy_name(s) {
        return Ok((dt, None));
    }
    let mut chars = s.chars();
    let (endian, rest) = match chars.next() {
        Some('<') => (Some(Endianness::Little), chars.as_str()),
        Some('>') => (Some(Endianness::Big), chars.as_str()),
        Some('|') | Some('=') => (None, chars.as_str()),
        _ => (None, s),
    };
    let dt = parse_v2_dtype_code(rest)?;
    Ok((dt, endian))
}

fn parse_v2_string_dtype(s: &str, codecs: &[CodecSpec]) -> Result<Option<StringDtype>, ZarrError> {
    let mut chars = s.chars();
    let (endian, rest) = match chars.next() {
        Some('<') => (Endianness::Little, chars.as_str()),
        Some('>') => (Endianness::Big, chars.as_str()),
        Some('|') => (Endianness::Little, chars.as_str()),
        _ => (Endianness::Little, s),
    };
    if let Some(len_str) = rest.strip_prefix('S') {
        let n = len_str
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| ZarrError::UnsupportedSampleType(s.to_string()))?;
        return Ok(Some(StringDtype::FixedBytes(n)));
    }
    if let Some(len_str) = rest.strip_prefix('U') {
        let len = len_str
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| ZarrError::UnsupportedSampleType(s.to_string()))?;
        return Ok(Some(StringDtype::FixedUtf32 {
            len,
            endianness: endian,
        }));
    }
    if rest == "O" {
        let has_vlen_utf8 = codecs.iter().any(|c| c.name == "vlen-utf8");
        if has_vlen_utf8 {
            return Ok(Some(StringDtype::VlenUtf8));
        }
        return Err(ZarrError::UnsupportedSampleType(s.to_string()));
    }
    Ok(None)
}

/// Parse a Zarr v3 `data_type` name such as `"float32"`.
pub fn parse_v3_dtype(s: &str) -> Result<SampleType, ZarrError> {
    SampleType::from_numpy_name(s)
        .ok_or_else(|| ZarrError::UnsupportedSampleType(s.to_string()))
}

/// One entry of a Zarr v2/v3 codec or filter chain, preserving its name and JSON configuration
/// for [`decode_chunk_bytes`] and [`ShardingConfig`].
#[derive(Debug, Clone, PartialEq)]
pub struct CodecSpec {
    pub name: String,
    pub configuration: Value,
}

const V2_CODEC_IDS: &[&str] = &[
    "blosc",
    "zstd",
    "zlib",
    "gzip",
    "lz4",
    "shuffle",
    "bitshuffle",
    "fletcher32",
    "crc32c",
    "fixedscaleoffset",
    "delta",
    "astype",
    "quantize",
    "bitround",
    "pcodec",
    "vlen-utf8",
];

impl CodecSpec {
    fn from_v3(value: &Value) -> Result<Self, ZarrError> {
        // v3 allows a bare string as shorthand for a codec with no configuration.
        if let Some(name) = value.as_str() {
            return Ok(CodecSpec {
                name: name.to_string(),
                configuration: Value::Null,
            });
        }
        let name = value
            .get("name")
            .and_then(Value::as_str)
            .ok_or(ZarrError::MissingField {
                field: "codecs[].name",
            })?;
        Ok(CodecSpec {
            name: name.to_string(),
            configuration: value.get("configuration").cloned().unwrap_or(Value::Null),
        })
    }

    /// v2 keeps `compressor` and `filters` as numcodecs objects with an `id` rather than a `name`.
    /// An id without a decoder is the `Err` side of the inner result: the codec named as the
    /// store names it, and why it cannot be read.
    fn from_v2(
        value: &Value,
        field: &'static str,
    ) -> Result<Result<Self, (Self, UnreadableArray)>, ZarrError> {
        let id = value.get("id").ok_or(ZarrError::MissingField { field })?;
        let configuration = value.clone();
        match id.as_str().filter(|name| V2_CODEC_IDS.contains(name)) {
            Some(name) => Ok(Ok(CodecSpec {
                name: name.to_string(),
                configuration,
            })),
            None => Ok(Err((
                CodecSpec {
                    name: id.as_str().map_or_else(|| id.to_string(), str::to_string),
                    configuration,
                },
                match id.as_str() {
                    // A string id names a codec this build lacks (501); any other type is
                    // malformed metadata (400).
                    Some(_) => UnreadableArray::unsupported_codec(field, id.to_string()),
                    None => UnreadableArray::bad_field(
                        field,
                        format!("codec id must be a string, got {id}"),
                    ),
                },
            ))),
        }
    }
}

/// How a chunk's grid index becomes a key in the store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkKeyEncoding {
    /// v2, and v3's `v2` encoding: the indices joined by a separator, `0.1.2`.
    V2 { separator: char },
    /// v3's `default` encoding: a `c` prefix then the indices, `c/0/1/2`.
    Default { separator: char },
}

impl ChunkKeyEncoding {
    /// The key for one chunk, relative to the array's own prefix in the store.
    ///
    /// A zero-dimensional array has the single key `0` under the v2 encoding and `c` under the
    /// default one, which is what both specifications require.
    pub fn key(&self, index: &[u64]) -> String {
        match self {
            ChunkKeyEncoding::V2 { separator } => {
                if index.is_empty() {
                    return "0".to_string();
                }
                join(index, *separator)
            }
            ChunkKeyEncoding::Default { separator } => {
                if index.is_empty() {
                    return "c".to_string();
                }
                format!("c{separator}{}", join(index, *separator))
            }
        }
    }
}

fn join(index: &[u64], separator: char) -> String {
    let mut out = String::with_capacity(index.len() * 4);
    for (i, v) in index.iter().enumerate() {
        if i > 0 {
            out.push(separator);
        }
        out.push_str(itoa(*v).as_str());
    }
    out
}

fn itoa(v: u64) -> String {
    v.to_string()
}

/// Typed Zarr storage `fill_value`, preserving exact 64-bit integer values above `2^53` and
/// complex `(re, im)` pairs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StorageFillValue {
    Float(f64),
    Int64(i64),
    Uint64(u64),
    Complex(f64, f64),
}

impl StorageFillValue {
    /// Lossy `f64` view of this storage fill value (used by float pipelines and legacy accessors).
    /// For [`StorageFillValue::Complex`], returns the real component.
    #[inline]
    pub fn as_f64(self) -> f64 {
        match self {
            Self::Float(v) => v,
            Self::Int64(v) => v as f64,
            Self::Uint64(v) => v as f64,
            Self::Complex(re, _) => re,
        }
    }

    /// Scalar `f64` view when representable without discarding a nonzero imaginary part.
    #[inline]
    pub fn as_scalar_f64(self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(v),
            Self::Int64(v) => Some(v as f64),
            Self::Uint64(v) => Some(v as f64),
            Self::Complex(re, 0.0) => Some(re),
            Self::Complex(_, _) => None,
        }
    }

    /// Complex `(re, im)` view of this storage fill value.
    #[inline]
    pub fn as_complex(self) -> (f64, f64) {
        match self {
            Self::Complex(re, im) => (re, im),
            Self::Float(v) => (v, 0.0),
            Self::Int64(v) => (v as f64, 0.0),
            Self::Uint64(v) => (v as f64, 0.0),
        }
    }

    /// Exact `i64` storage fill value when representable as a signed 64-bit integer.
    #[inline]
    pub fn as_i64(self) -> Option<i64> {
        match self {
            Self::Int64(v) => Some(v),
            Self::Uint64(v) => i64::try_from(v).ok(),
            Self::Float(v) => cogzilla_raster::exact_i64_from_f64(v),
            Self::Complex(_, _) => None,
        }
    }

    /// Exact `u64` storage fill value when representable as an unsigned 64-bit integer.
    #[inline]
    pub fn as_u64(self) -> Option<u64> {
        match self {
            Self::Uint64(v) => Some(v),
            Self::Int64(v) => u64::try_from(v).ok(),
            Self::Float(v) => cogzilla_raster::exact_u64_from_f64(v),
            Self::Complex(_, _) => None,
        }
    }
}

/// Everything needed to address and decode one Zarr array, from either specification version.
#[derive(Debug, Clone)]
pub struct ArrayMeta {
    pub version: ZarrVersion,
    /// Array shape, slowest-varying dimension first.
    pub shape: Vec<u64>,
    /// Chunk shape, same order as [`ArrayMeta::shape`].
    pub chunk_shape: Vec<u64>,
    pub dtype: SampleType,
    /// Present only on non-numeric string coordinate arrays (`|S<N>`, `<U<N>`, `|O`+`vlen-utf8`, v3 `string`).
    pub string_dtype: Option<StringDtype>,
    pub endianness: Endianness,
    /// `None` where the store says `null`, which means "no fill value": a missing chunk is then an
    /// error rather than a hole.
    pub fill_value: Option<f64>,
    /// Typed storage `fill_value` parsed once from `.zarray` / `zarr.json` (preserving exact
    /// 64-bit integer fill values above `2^53` without secondary metadata re-reads).
    pub fill_value_typed: Option<StorageFillValue>,
    /// Codec chain in encode order, outermost last. Numeric v2 arrays use the v3 chain shape.
    pub codecs: Vec<CodecSpec>,
    pub chunk_key: ChunkKeyEncoding,
    /// v3 `dimension_names`, or the `_ARRAY_DIMENSIONS` attribute that xarray writes in v2. This is
    /// what lets dimension selectors (such as [`ZarrArray::select_coord`] or [`parse_sel_params`])
    /// name a dimension.
    pub dimension_names: Option<Vec<Option<String>>>,
    /// `.zattrs` in v2, the `attributes` object in v3. Carries CF and GeoZarr georeferencing
    /// consumed by [`resolve_crs`] and [`resolve_geo`].
    pub attributes: BTreeMap<String, Value>,
    /// Set on an array whose metadata (v2 codec chain, unsupported data type, or undecodable CF
    /// fill attributes) cannot be decoded. The array is still listed in the hierarchy so one
    /// unreadable array does not block opening the rest of the store, and every read or
    /// selection returns this error through [`ArrayMeta::require_readable`].
    pub unreadable: Option<Box<UnreadableArray>>,
    /// True when a signed integer stored dtype (`int8`, `int16`, `int32`, `int64`) was
    /// bit-reinterpreted as unsigned (`uint8`, `uint16`, `uint32`, `uint64`) via the CF
    /// `_Unsigned = "true"` / `true` attribute. Wire codecs still decode using
    /// [`ArrayMeta::stored_dtype`], while sample decoding and nodata comparisons use the
    /// unsigned [`ArrayMeta::dtype`].
    pub cf_unsigned: bool,
}

/// Why a listed array cannot be decoded: the metadata field and what is wrong with its value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnreadableArray {
    pub field: &'static str,
    pub detail: String,
    /// When set, the array is unreadable because its data type is unsupported, and
    /// [`ArrayMeta::require_readable`] returns [`ZarrError::UnsupportedSampleType`].
    pub unsupported_dtype: Option<String>,
    /// When set, the array names a codec id this build does not implement, and
    /// [`ArrayMeta::require_readable`] returns [`ZarrError::UnsupportedCodecId`].
    pub unsupported_codec: Option<String>,
    /// When set, the array uses an unsupported Zarr layout or encoding feature (such as a
    /// non-`regular` `chunk_grid.name` or a custom `chunk_key_encoding.name`), and
    /// [`ArrayMeta::require_readable`] returns [`ZarrError::UnsupportedOperation`].
    pub unsupported_operation: Option<String>,
}

impl UnreadableArray {
    fn bad_field(field: &'static str, detail: String) -> Self {
        Self {
            field,
            detail,
            unsupported_dtype: None,
            unsupported_codec: None,
            unsupported_operation: None,
        }
    }

    fn unsupported_codec(field: &'static str, codec: String) -> Self {
        Self {
            field,
            detail: format!("unsupported codec id {codec} (accepted ids: {})", V2_CODEC_IDS.join(", ")),
            unsupported_dtype: None,
            unsupported_codec: Some(codec),
            unsupported_operation: None,
        }
    }

    fn unsupported_dtype(field: &'static str, dtype_name: String) -> Self {
        Self {
            field,
            detail: format!("unsupported data type {dtype_name}"),
            unsupported_dtype: Some(dtype_name),
            unsupported_codec: None,
            unsupported_operation: None,
        }
    }

    fn unsupported_operation(field: &'static str, detail: String) -> Self {
        Self {
            field,
            detail: detail.clone(),
            unsupported_dtype: None,
            unsupported_codec: None,
            unsupported_operation: Some(detail),
        }
    }
}

impl ArrayMeta {
    /// Parse a v2 array from its `.zarray`, with `.zattrs` if the store has one.
    /// See [`Self::from_v2_value`] for the codec chain and accepted IDs.
    pub fn from_v2(zarray: &[u8], zattrs: Option<&[u8]>) -> Result<Self, ZarrError> {
        let meta = Self::from_v2_listed(zarray, zattrs)?;
        meta.require_readable()?;
        Ok(meta)
    }

    /// [`Self::from_v2`] for opening a hierarchy: see [`Self::from_v2_value_listed`].
    pub fn from_v2_listed(zarray: &[u8], zattrs: Option<&[u8]>) -> Result<Self, ZarrError> {
        let v: Value = serde_json::from_slice(zarray)?;
        let attrs_val = match zattrs {
            Some(bytes) => Some(serde_json::from_slice::<Value>(bytes)?),
            None => None,
        };
        Self::from_v2_value_listed(&v, attrs_val.as_ref())
    }

    /// The error every read of this array returns, if its metadata (codec chain, data type,
    /// chunk layout/key encoding, or CF fill attributes) cannot be decoded.
    pub fn require_readable(&self) -> Result<(), ZarrError> {
        match self.unreadable.as_deref() {
            None => Ok(()),
            Some(why) => {
                if let Some(dtype_name) = &why.unsupported_dtype {
                    Err(ZarrError::UnsupportedSampleType(dtype_name.clone()))
                } else if let Some(codec) = &why.unsupported_codec {
                    Err(ZarrError::UnsupportedCodecId {
                        field: why.field,
                        codec: codec.clone(),
                        supported: V2_CODEC_IDS.join(", "),
                    })
                } else if let Some(detail) = &why.unsupported_operation {
                    Err(ZarrError::UnsupportedOperation {
                        detail: detail.clone(),
                    })
                } else {
                    Err(ZarrError::BadField {
                        field: why.field,
                        detail: why.detail.clone(),
                    })
                }
            }
        }
    }

    /// Parse a v2 array from already-parsed JSON values (used by `.zmetadata` consolidation).
    /// V2 metadata is accepted when it converts to the v3 codec chain. String arrays retain their
    /// filters and compressor chain. Accepted IDs are `blosc`, `zstd`, `zlib`, `gzip`, `lz4`,
    /// `shuffle`, `bitshuffle`, `fletcher32`, `crc32c`, `fixedscaleoffset`, `delta`, `astype`,
    /// `quantize`, `bitround`, `pcodec`, and `vlen-utf8`.
    pub fn from_v2_value(v: &Value, zattrs: Option<&Value>) -> Result<Self, ZarrError> {
        let meta = Self::from_v2_value_listed(v, zattrs)?;
        meta.require_readable()?;
        Ok(meta)
    }

    /// [`Self::from_v2_value`], except that a codec chain with no v3 conversion (an id outside
    /// the accepted list, or codecs out of order) does not fail the parse. The array comes back
    /// with [`ArrayMeta::unreadable`] set, so that one such variable does not make the rest of
    /// its store unopenable; reading it returns the error `from_v2_value` would have. This is
    /// what a v3 array with an unknown codec name does. Every other rule still fails here.
    pub fn from_v2_value_listed(v: &Value, zattrs: Option<&Value>) -> Result<Self, ZarrError> {
        if let Some(value) = v.get("zarr_format")
            && value.as_u64() != Some(2)
        {
            return Err(ZarrError::BadField {
                field: "zarr_format",
                detail: format!("expected integer 2, got {value}"),
            });
        }
        let shape = u64_vec(v, "shape")?;
        let chunk_shape = u64_vec(v, "chunks")?;
        validate_shape_and_chunks(&shape, &chunk_shape)?;
        let order_f = match v.get("order") {
            None => false,
            Some(value) if value.as_str() == Some("C") => false,
            Some(value) if value.as_str() == Some("F") => true,
            Some(value) => {
                return Err(ZarrError::BadField {
                    field: "order",
                    detail: format!("expected \"C\" or \"F\", got {value}"),
                });
            }
        };
        let separator = match v.get("dimension_separator") {
            None => '.',
            Some(value) if value.as_str() == Some(".") => '.',
            Some(value) if value.as_str() == Some("/") => '/',
            Some(value) => {
                return Err(ZarrError::BadField {
                    field: "dimension_separator",
                    detail: format!("expected \".\" or \"/\", got {value}"),
                });
            }
        };
        let (mut codecs, bytes_index, mut unreadable) = parse_v2_codecs(v)?;

        let dtype_val = v
            .get("dtype")
            .ok_or(ZarrError::MissingField { field: "dtype" })?;
        let (dtype, string_dtype, endianness, has_unsupported_dtype) = match dtype_val {
            Value::Array(_) => {
                unreadable.get_or_insert_with(|| {
                    UnreadableArray::unsupported_dtype("dtype", dtype_val.to_string())
                });
                (SampleType::Uint8, None, Endianness::Little, true)
            }
            Value::String(dtype_str) => match parse_v2_string_dtype(dtype_str, &codecs) {
                Ok(Some(sd)) => {
                    let end = match &sd {
                        StringDtype::FixedUtf32 { endianness, .. } => *endianness,
                        _ => Endianness::Little,
                    };
                    (SampleType::Uint8, Some(sd), end, false)
                }
                Err(ZarrError::UnsupportedSampleType(name)) => {
                    unreadable
                        .get_or_insert_with(|| UnreadableArray::unsupported_dtype("dtype", name));
                    (SampleType::Uint8, None, Endianness::Little, true)
                }
                Err(other) => return Err(other),
                Ok(None) => match parse_v2_dtype(dtype_str) {
                    Err(ZarrError::UnsupportedSampleType(name)) => {
                        unreadable.get_or_insert_with(|| {
                            UnreadableArray::unsupported_dtype("dtype", name)
                        });
                        (SampleType::Uint8, None, Endianness::Little, true)
                    }
                    Err(other) => return Err(other),
                    Ok((dt, end)) => {
                        let one_byte = dt.bytes_per_sample() == 1;
                        match dtype_str.as_bytes().first() {
                            Some(b'<' | b'>') => {}
                            Some(b'|') if one_byte => {}
                            _ => {
                                return Err(ZarrError::BadField {
                                    field: "dtype",
                                    detail: format!(
                                        "expected '<' or '>' (or '|' for b1, i1 and u1), got {dtype_str:?}"
                                    ),
                                });
                            }
                        }
                        for codec in &mut codecs {
                            if let Value::Object(configuration) = &mut codec.configuration {
                                configuration.remove("id");
                            }
                        }
                        // An unreadable chain is kept as the store states it: there is nothing to convert.
                        let bytes_index = bytes_index.filter(|_| unreadable.is_none());
                        let order_f = order_f && unreadable.is_none();
                        if let Some(index) = bytes_index {
                            // The serialized dtype is the one the last array-to-array codec encodes to.
                            // When that codec declares an explicit byte order (even if the array dtype is
                            // 1-byte `|u1` widened via `astype` to `>i2`), it wins over the array dtype's.
                            let wire_end_override = codecs[..index].iter().rev().find_map(|codec| {
                                let keys: &[&str] = match codec.name.as_str() {
                                    "fixedscaleoffset" | "delta" | "quantize" => {
                                        &["astype", "dtype"]
                                    }
                                    "astype" => &["encode_dtype"],
                                    _ => return None,
                                };
                                keys.iter().find_map(|key| {
                                    let dtype = codec.configuration.get(key)?.as_str()?;
                                    match dtype.as_bytes().first() {
                                        Some(b'<') => Some(Endianness::Little),
                                        Some(b'>') => Some(Endianness::Big),
                                        _ => None,
                                    }
                                })
                            });
                            let configuration = match wire_end_override {
                                Some(wire_end) => {
                                    let endian = match wire_end {
                                        Endianness::Little => "little",
                                        Endianness::Big => "big",
                                    };
                                    serde_json::json!({ "endian": endian })
                                }
                                None if one_byte => Value::Null,
                                None => {
                                    let endian = match end {
                                        Endianness::Little => "little",
                                        Endianness::Big => "big",
                                    };
                                    serde_json::json!({ "endian": endian })
                                }
                            };
                            codecs.insert(
                                index,
                                CodecSpec {
                                    name: "bytes".into(),
                                    configuration,
                                },
                            );
                        }
                        if order_f && shape.len() > 1 {
                            let order: Vec<_> = (0..shape.len()).rev().collect();
                            codecs.insert(
                                0,
                                CodecSpec {
                                    name: "transpose".into(),
                                    configuration: serde_json::json!({ "order": order }),
                                },
                            );
                        }
                        (dt, None, end, false)
                    }
                },
            },
            other => {
                return Err(ZarrError::BadField {
                    field: "dtype",
                    detail: format!("expected dtype string or structured dtype array, got {other}"),
                });
            }
        };

        let attributes = zattrs.map(object_map).unwrap_or_default();
        // xarray records dimension names in v2 stores under this attribute.
        let dimension_names = match attributes.get("_ARRAY_DIMENSIONS") {
            Some(Value::Array(a)) => {
                if a.len() != shape.len() {
                    return Err(ZarrError::BadField {
                        field: "_ARRAY_DIMENSIONS",
                        detail: format!(
                            "_ARRAY_DIMENSIONS length {} does not match array rank {}",
                            a.len(),
                            shape.len()
                        ),
                    });
                }
                Some(a.iter().map(|n| n.as_str().map(str::to_string)).collect())
            }
            _ => None,
        };

        ArrayMeta {
            version: ZarrVersion::V2,
            shape,
            chunk_shape,
            dtype,
            string_dtype,
            endianness,
            fill_value: None,
            fill_value_typed: None,
            codecs,
            chunk_key: ChunkKeyEncoding::V2 { separator },
            dimension_names,
            attributes,
            unreadable: unreadable.map(Box::new),
            cf_unsigned: false,
        }
        .finalize_cf(has_unsupported_dtype, v.get("fill_value"))
    }

    /// Parse a v3 array from its `zarr.json`.
    pub fn from_v3(zarr_json: &[u8]) -> Result<Self, ZarrError> {
        let v: Value = serde_json::from_slice(zarr_json)?;
        Self::from_v3_value(&v)
    }

    /// Parse a v3 array from an already-parsed JSON value (used by v3 consolidated metadata).
    pub fn from_v3_value(v: &Value) -> Result<Self, ZarrError> {
        let meta = Self::from_v3_value_listed(v)?;
        meta.require_readable()?;
        Ok(meta)
    }

    /// [`Self::from_v3_value`], except that an array with an unsupported `data_type` (including
    /// extension/object-form types such as `fixed_length_utf32` or `numpy.datetime64`) or an
    /// undecodable CF `_FillValue` / `missing_value` attribute does not fail opening the whole
    /// store. The array comes back with [`ArrayMeta::unreadable`] set, and reading or selecting
    /// it returns the error `from_v3_value` would have.
    pub fn from_v3_value_listed(v: &Value) -> Result<Self, ZarrError> {
        match v.get("zarr_format").and_then(Value::as_u64) {
            Some(3) | None => {}
            Some(other) => return Err(ZarrError::UnsupportedVersion(other)),
        }
        let shape = u64_vec(v, "shape")?;
        let dtype_val = v
            .get("data_type")
            .ok_or(ZarrError::MissingField { field: "data_type" })?;
        let mut unreadable = None;
        let (dtype, string_dtype, has_unsupported_dtype) = match dtype_val {
            Value::String(raw_dtype) => {
                if raw_dtype == "string" {
                    (SampleType::Uint8, Some(StringDtype::VlenUtf8), false)
                } else {
                    match parse_v3_dtype(raw_dtype) {
                        Ok(dt) => (dt, None, false),
                        Err(ZarrError::UnsupportedSampleType(name)) => {
                            unreadable =
                                Some(UnreadableArray::unsupported_dtype("data_type", name));
                            (SampleType::Uint8, None, true)
                        }
                        Err(other) => return Err(other),
                    }
                }
            }
            Value::Object(obj) => {
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or(ZarrError::MissingField {
                        field: "data_type.name",
                    })?;
                unreadable = Some(UnreadableArray::unsupported_dtype(
                    "data_type",
                    name.to_string(),
                ));
                (SampleType::Uint8, None, true)
            }
            other => {
                return Err(ZarrError::BadField {
                    field: "data_type",
                    detail: format!("expected data_type string or extension object, got {other}"),
                });
            }
        };

        let grid = v.get("chunk_grid").ok_or(ZarrError::MissingField {
            field: "chunk_grid",
        })?;
        let chunk_grid_name = match grid.get("name") {
            None => {
                return Err(ZarrError::MissingField {
                    field: "chunk_grid.name",
                });
            }
            Some(Value::String(s)) => s.as_str(),
            Some(other) => {
                return Err(ZarrError::BadField {
                    field: "chunk_grid.name",
                    detail: format!("expected chunk_grid.name string, got {other}"),
                });
            }
        };
        let chunk_shape = if chunk_grid_name == "regular" {
            let cs = grid
                .get("configuration")
                .map(|c| u64_vec(c, "chunk_shape"))
                .transpose()?
                .ok_or(ZarrError::MissingField {
                    field: "chunk_grid.configuration.chunk_shape",
                })?;
            validate_shape_and_chunks(&shape, &cs)?;
            cs
        } else {
            unreadable.get_or_insert_with(|| {
                UnreadableArray::unsupported_operation(
                    "chunk_grid.name",
                    format!(
                        "unsupported chunk_grid {chunk_grid_name:?} (only \"regular\" is supported)"
                    ),
                )
            });
            grid.get("configuration")
                .and_then(|c| u64_vec(c, "chunk_shape").ok())
                .filter(|cs| cs.len() == shape.len() && cs.iter().all(|&d| d > 0))
                .unwrap_or_else(|| shape.iter().map(|&d| d.max(1)).collect())
        };

        let mut codecs = Vec::new();
        if let Some(list) = v.get("codecs").and_then(Value::as_array) {
            for c in list {
                codecs.push(CodecSpec::from_v3(c)?);
            }
        }
        // v3 states byte order in the `bytes` codec rather than in the dtype.
        let require_bytes_endian =
            !has_unsupported_dtype && string_dtype.is_none() && dtype.bytes_per_sample() > 1;
        let mut endianness = Endianness::Little;
        let mut seen_bytes_endian = false;
        for c in &codecs {
            if c.name == "bytes" {
                let parsed = parse_bytes_codec_endian(
                    &c.configuration,
                    require_bytes_endian,
                    "codecs[].configuration.endian",
                )?;
                if !seen_bytes_endian {
                    endianness = parsed;
                    seen_bytes_endian = true;
                }
            }
        }

        let chunk_key = match v.get("chunk_key_encoding") {
            None => ChunkKeyEncoding::Default { separator: '/' },
            Some(enc) => {
                let name = match enc.get("name") {
                    None => {
                        return Err(ZarrError::MissingField {
                            field: "chunk_key_encoding.name",
                        });
                    }
                    Some(Value::String(s)) => s.as_str(),
                    Some(other) => {
                        return Err(ZarrError::BadField {
                            field: "chunk_key_encoding.name",
                            detail: format!("expected chunk_key_encoding.name string, got {other}"),
                        });
                    }
                };
                match name {
                    "v2" => ChunkKeyEncoding::V2 {
                        separator: parse_v3_separator(enc, '.')?,
                    },
                    "default" => ChunkKeyEncoding::Default {
                        separator: parse_v3_separator(enc, '/')?,
                    },
                    other => {
                        unreadable.get_or_insert_with(|| {
                            UnreadableArray::unsupported_operation(
                                "chunk_key_encoding.name",
                                format!(
                                    "unsupported chunk_key_encoding {other:?} (supported: \"default\", \"v2\")"
                                ),
                            )
                        });
                        ChunkKeyEncoding::Default { separator: '/' }
                    }
                }
            }
        };

        let dimension_names = match v.get("dimension_names") {
            None | Some(Value::Null) => None,
            Some(Value::Array(a)) => {
                if a.len() != shape.len() {
                    return Err(ZarrError::BadField {
                        field: "dimension_names",
                        detail: format!(
                            "dimension_names length {} does not match array rank {}",
                            a.len(),
                            shape.len()
                        ),
                    });
                }
                let mut names = Vec::with_capacity(a.len());
                for item in a {
                    match item {
                        Value::Null => names.push(None),
                        Value::String(s) => names.push(Some(s.clone())),
                        other => {
                            return Err(ZarrError::BadField {
                                field: "dimension_names",
                                detail: format!(
                                    "expected string or null in dimension_names, got {other}"
                                ),
                            });
                        }
                    }
                }
                Some(names)
            }
            Some(other) => {
                return Err(ZarrError::BadField {
                    field: "dimension_names",
                    detail: format!("expected array or null for dimension_names, got {other}"),
                });
            }
        };

        let attributes = v.get("attributes").map(object_map).unwrap_or_default();
        let dimension_names = dimension_names
            .or_else(|| parse_v3_legacy_array_dimensions(&attributes, shape.len()));
        ArrayMeta {
            version: ZarrVersion::V3,
            shape,
            chunk_shape,
            dtype,
            string_dtype,
            endianness,
            fill_value: None,
            fill_value_typed: None,
            codecs,
            chunk_key,
            dimension_names,
            attributes,
            unreadable: unreadable.map(Box::new),
            cf_unsigned: false,
        }
        .finalize_cf(has_unsupported_dtype, v.get("fill_value"))
    }

    fn finalize_cf(
        mut self,
        has_unsupported_dtype: bool,
        raw_fill_value: Option<&Value>,
    ) -> Result<Self, ZarrError> {
        if !has_unsupported_dtype {
            let cf_u = parse_cf_unsigned(&self.attributes)?;
            let (dt, unsigned) = apply_cf_unsigned(self.dtype, self.string_dtype.as_ref(), cf_u)?;
            self.dtype = dt;
            self.cf_unsigned = unsigned;
            if self.string_dtype.is_none() {
                if let Err(why) =
                    validate_cf_fill_attrs(&self.attributes, self.dtype, self.endianness)
                {
                    self.unreadable.get_or_insert_with(|| Box::new(why));
                }
                if let Some(fv) = raw_fill_value {
                    self.fill_value_typed = decode_storage_fill_value(
                        fv,
                        self.dtype,
                        self.endianness,
                        self.cf_unsigned,
                    )
                    .map_err(|detail| ZarrError::BadField {
                        field: "fill_value",
                        detail,
                    })?;
                    self.fill_value = self
                        .fill_value_typed
                        .and_then(StorageFillValue::as_scalar_f64);
                }
            }
        }
        Ok(self)
    }

    /// True when the array declares a storage `fill_value` (scalar or complex).
    #[inline]
    pub fn has_fill_value(&self) -> bool {
        self.fill_value_typed.is_some() || self.fill_value.is_some()
    }

    /// Complex `(re, im)` storage `fill_value`, falling back to `(fill_value, 0.0)` for manually
    /// constructed [`ArrayMeta`] fixtures.
    #[inline]
    pub fn storage_fill_complex(&self) -> Option<(f64, f64)> {
        self.fill_value_typed
            .map(StorageFillValue::as_complex)
            .or_else(|| self.fill_value.map(|re| (re, 0.0)))
    }

    /// Exact signed 64-bit storage `fill_value` (preserving values with `|v| >= 2^53`), falling
    /// back to `fill_value` for manually constructed [`ArrayMeta`] fixtures.
    #[inline]
    pub fn storage_fill_i64(&self) -> Option<i64> {
        self.fill_value_typed
            .and_then(StorageFillValue::as_i64)
            .or_else(|| self.fill_value.and_then(cogzilla_raster::exact_i64_from_f64))
    }

    /// Exact unsigned 64-bit storage `fill_value` (preserving values `>= 2^53` up to `u64::MAX`),
    /// falling back to `fill_value` for manually constructed [`ArrayMeta`] fixtures.
    #[inline]
    pub fn storage_fill_u64(&self) -> Option<u64> {
        self.fill_value_typed
            .and_then(StorageFillValue::as_u64)
            .or_else(|| self.fill_value.and_then(cogzilla_raster::exact_u64_from_f64))
    }

    /// Number of chunks along each dimension, rounding up: the last chunk of a dimension may hang
    /// off the end of the array and is truncated when read.
    pub fn chunks_per_dim(&self) -> Vec<u64> {
        self.shape
            .iter()
            .zip(&self.chunk_shape)
            .map(|(&n, &c)| if c == 0 { 0 } else { n.div_ceil(c) })
            .collect()
    }

    /// Total number of chunks the array would have if every one were written.
    pub fn chunk_count(&self) -> u64 {
        self.chunks_per_dim().iter().product()
    }

    /// The store key for one chunk, relative to the array prefix.
    pub fn chunk_key(&self, index: &[u64]) -> String {
        self.chunk_key.key(index)
    }

    /// Rank of the array. cogzilla renders 2D and N-D (>= 2) arrays; anything < 2 is refused.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// True if this array stores strings rather than numeric raster samples.
    pub fn is_string(&self) -> bool {
        self.string_dtype.is_some()
    }

    /// Numeric sample type for renderable data / numeric coordinate arrays; rejects string arrays
    /// and arrays with an unreadable data type.
    pub fn numeric_dtype(&self) -> Result<SampleType, ZarrError> {
        self.require_readable()?;
        if self.string_dtype.is_some() {
            return Err(ZarrError::UnsupportedSampleType(self.dtype_label()));
        }
        Ok(self.dtype)
    }

    /// Underlying wire sample type before CF `_Unsigned` bit-reinterpretation, used by codec
    /// pipelines (`pcodec`, `delta`, `astype`, etc.) that decode the stored representation.
    pub fn stored_dtype(&self) -> Result<SampleType, ZarrError> {
        let dt = self.numeric_dtype()?;
        if !self.cf_unsigned {
            return Ok(dt);
        }
        Ok(match dt {
            SampleType::Uint8 => SampleType::Int8,
            SampleType::Uint16 => SampleType::Int16,
            SampleType::Uint32 => SampleType::Int32,
            SampleType::Uint64 => SampleType::Int64,
            other => other,
        })
    }

    /// Human-readable dtype string (preserves `"|S8"`, `"<U12"`, `"string"` on string arrays,
    /// and the unsupported dtype name on unreadable arrays).
    pub fn dtype_label(&self) -> String {
        if let Some(dtype_name) = self
            .unreadable
            .as_ref()
            .and_then(|u| u.unsupported_dtype.as_deref())
        {
            return dtype_name.to_string();
        }
        match &self.string_dtype {
            Some(sd) => sd.label(),
            None => self.dtype.numpy_name().to_string(),
        }
    }

    /// Check the rank before any work is done, so the refusal is cheap and explicit.
    pub fn require_renderable_rank(&self) -> Result<(), ZarrError> {
        let r = self.rank();
        if r >= 2 {
            Ok(())
        } else {
            Err(ZarrError::UnsupportedRank(r))
        }
    }

    /// Primary effective nodata value for written samples.
    ///
    /// Resolution order depends on the Zarr format version:
    /// - **Zarr v2**: CF `_FillValue` attribute, then the first CF `missing_value` attribute,
    ///   then `.zarray`'s storage `fill_value` (in v2, xarray stores CF `_FillValue` in
    ///   `.zarray`'s `fill_value`).
    /// - **Zarr v3**: CF `_FillValue` attribute, then the first CF `missing_value` attribute.
    ///   The mandatory `zarr.json` storage `fill_value` (which `zarr-python` defaults to `0` for
    ///   integers) is **not** treated as nodata unless declared via a CF attribute; it supplies
    ///   valid fill samples for unwritten/absent chunks (and missing inner chunks in a shard)
    ///   unless masked by CF `_FillValue`/`missing_value`, `valid_range`, a request nodata
    ///   override, or `NaN`. Non-finite float samples (`NaN`) are still naturally masked as
    ///   invalid during rendering, statistics, and point sampling regardless of this return value.
    ///
    #[inline]
    fn reinterpret_cf_f64(&self, v: f64) -> f64 {
        if self.cf_unsigned {
            reinterpret_unsigned_f64(v, self.dtype)
        } else {
            v
        }
    }

    fn collect_nodata<T>(
        &self,
        storage_fallback: Option<T>,
        decode_one: impl Fn(&Value) -> Option<T>,
        decode_list: impl Fn(&Value) -> Vec<T>,
        push_unique: impl Fn(&mut Vec<T>, T),
    ) -> Vec<T> {
        let mut out = Vec::new();
        if let Some(v) = self
            .attributes
            .get("_FillValue")
            .and_then(&decode_one)
            .or(storage_fallback)
        {
            push_unique(&mut out, v);
        }
        if let Some(mv) = self.attributes.get("missing_value") {
            for v in decode_list(mv) {
                push_unique(&mut out, v);
            }
        }
        out
    }

    /// When CF `_Unsigned = "true"` reinterpreted a signed integer dtype as unsigned, negative
    /// sentinel values are bit-reinterpreted to the unsigned type of the same width.
    /// Complex sentinels are available through [`Self::complex_nodata_values`].
    pub fn effective_nodata(&self) -> Option<f64> {
        if self.dtype.is_complex() {
            return None;
        }
        let storage_fallback = matches!(self.version, ZarrVersion::V2)
            .then_some(self.fill_value)
            .flatten();
        self.attributes
            .get("_FillValue")
            .and_then(|v| decode_fill_value(v, self.dtype, self.endianness).ok().flatten())
            .map(|v| self.reinterpret_cf_f64(v))
            .or_else(|| {
                self.attributes
                    .get("missing_value")
                    .and_then(|v| decode_fill_values_list(v, self.dtype, self.endianness).ok())
                    .and_then(|list| list.into_iter().next())
                    .map(|v| self.reinterpret_cf_f64(v))
            })
            .or(storage_fallback)
    }

    /// All nodata sentinel values that mask written pixels in this array.
    ///
    /// - **Zarr v2**: CF `_FillValue` (or `.zarray`'s storage `fill_value` when `_FillValue` is
    ///   absent) **plus** every value declared in CF `missing_value` (scalar or JSON array).
    /// - **Zarr v3**: CF `_FillValue` (when present) **plus** every value declared in CF
    ///   `missing_value` (scalar or JSON array). `zarr.json`'s storage `fill_value` is **not**
    ///   included because in Zarr v3 it is mandatory and only defines unwritten/absent chunk
    ///   materialization (see [`Self::effective_nodata`]).
    ///
    /// Values are deduplicated and bit-reinterpreted under `_Unsigned = "true"` when applicable.
    /// Complex arrays expose their sentinels through [`Self::complex_nodata_values`].
    pub fn nodata_values(&self) -> Vec<f64> {
        if self.dtype.is_complex() {
            return Vec::new();
        }
        let storage_fallback = matches!(self.version, ZarrVersion::V2)
            .then_some(self.fill_value)
            .flatten();
        self.collect_nodata(
            storage_fallback,
            |v| {
                decode_fill_value(v, self.dtype, self.endianness)
                    .ok()
                    .flatten()
                    .map(|x| self.reinterpret_cf_f64(x))
            },
            |v| {
                decode_fill_values_list(v, self.dtype, self.endianness)
                    .unwrap_or_default()
                    .into_iter()
                    .map(|x| self.reinterpret_cf_f64(x))
                    .collect()
            },
            push_unique_f64,
        )
    }

    /// All complex `(re, im)` nodata sentinel values that mask written pixels in a complex array.
    ///
    /// - **Zarr v2**: CF `_FillValue` (or `.zarray`'s storage `fill_value` when `_FillValue` is
    ///   absent) **plus** every complex value declared in CF `missing_value`.
    /// - **Zarr v3**: CF `_FillValue` (when present) **plus** every complex value declared in CF
    ///   `missing_value`. `zarr.json`'s storage `fill_value` is **not** included unless also
    ///   declared via a CF attribute.
    ///
    /// Returns an empty list for non-complex dtypes.
    pub fn complex_nodata_values(&self) -> Vec<(f64, f64)> {
        if !is_complex_dtype(self.dtype) {
            return Vec::new();
        }
        let storage_fallback = matches!(self.version, ZarrVersion::V2)
            .then(|| self.storage_fill_complex())
            .flatten();
        self.collect_nodata(
            storage_fallback,
            |v| decode_complex_fill_value(v, self.dtype, self.endianness).ok().flatten(),
            |v| decode_complex_fill_values_list(v, self.dtype, self.endianness).unwrap_or_default(),
            push_unique_complex,
        )
    }

    /// CF `scale_factor` and `add_offset` in `f64` precision if either is non-identity.
    pub fn scale_offset_f64(&self) -> Option<(f64, f64)> {
        let scale = cf_scalar_f64(self.attributes.get("scale_factor")).unwrap_or(1.0);
        let offset = cf_scalar_f64(self.attributes.get("add_offset")).unwrap_or(0.0);
        if scale != 1.0 || offset != 0.0 {
            Some((scale, offset))
        } else {
            None
        }
    }

    /// CF `scale_factor` and `add_offset` if either is non-identity.
    pub fn scale_offset(&self) -> Option<(f32, f32)> {
        let scale = cf_scalar_f64(self.attributes.get("scale_factor")).unwrap_or(1.0) as f32;
        let offset = cf_scalar_f64(self.attributes.get("add_offset")).unwrap_or(0.0) as f32;
        if scale != 1.0 || offset != 0.0 {
            Some((scale, offset))
        } else {
            None
        }
    }
}

/// Round directly to binary16 even on targets whose hardware conversion goes through f32.
/// Round the intermediate to odd so an inexact value cannot become a false half-way tie.
fn packed_f16(value: f64) -> half::f16 {
    let mut x = value as f32;
    if x.to_bits() & 1 == 0 {
        if f64::from(x) < value {
            x = x.next_up();
        } else if f64::from(x) > value {
            x = x.next_down();
        }
    }
    half::f16::from_f32(x)
}

/// Extract a finite scalar `f64` from a CF attribute value (number or single-element numeric array).
fn cf_scalar(v: Option<&Value>) -> Option<&serde_json::Number> {
    match v? {
        Value::Number(n) => Some(n),
        Value::Array(arr) if arr.len() == 1 => arr[0].as_number(),
        _ => None,
    }
}

fn cf_scalar_f64(v: Option<&Value>) -> Option<f64> {
    cf_scalar(v)?.as_f64().filter(|x| x.is_finite())
}

#[derive(PartialEq, PartialOrd)]
enum V2CodecKind {
    ArrayToArray,
    ArrayToBytes,
    ByteToByte,
}

type ParsedV2Codecs = (Vec<CodecSpec>, Option<usize>, Option<UnreadableArray>);

/// The v2 `filters` then `compressor` as one chain, the index at which the `bytes` codec belongs
/// (`None` when an array-to-bytes codec is already there), and the first reason the chain cannot
/// be converted, if any. With a reason, the chain is still returned in full for listing.
fn parse_v2_codecs(v: &Value) -> Result<ParsedV2Codecs, ZarrError> {
    let filters = match v.get("filters") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(filters)) => filters.as_slice(),
        Some(value) => {
            return Err(ZarrError::BadField {
                field: "filters",
                detail: format!("expected null or an array, got {value}"),
            });
        }
    };
    let compressor = v
        .get("compressor")
        .filter(|value| !value.is_null())
        .map(|value| ("compressor.id", value));
    let mut codecs = Vec::new();
    let mut bytes_index = Some(0);
    let mut last_kind = V2CodecKind::ArrayToArray;
    let mut unreadable = None;
    for (field, value) in filters
        .iter()
        .map(|value| ("filters[].id", value))
        .chain(compressor)
    {
        let codec = match CodecSpec::from_v2(value, field)? {
            Ok(codec) => codec,
            Err((codec, why)) => {
                unreadable.get_or_insert(why);
                codecs.push(codec);
                continue;
            }
        };
        let kind = match codec.name.as_str() {
            "fixedscaleoffset" | "delta" | "astype" | "quantize" | "bitround" => {
                V2CodecKind::ArrayToArray
            }
            "pcodec" | "vlen-utf8" => V2CodecKind::ArrayToBytes,
            _ => V2CodecKind::ByteToByte,
        };
        if kind < last_kind || (kind == last_kind && kind == V2CodecKind::ArrayToBytes) {
            unreadable.get_or_insert_with(|| {
                UnreadableArray::bad_field(field, format!("codec {:?} is out of order", codec.name))
            });
        }
        match kind {
            V2CodecKind::ArrayToArray => bytes_index = Some(codecs.len() + 1),
            V2CodecKind::ArrayToBytes => bytes_index = None,
            V2CodecKind::ByteToByte => {}
        }
        last_kind = kind;
        codecs.push(codec);
    }
    Ok((codecs, bytes_index, unreadable))
}

fn u64_vec(v: &Value, field: &'static str) -> Result<Vec<u64>, ZarrError> {
    let arr = v
        .get(field)
        .and_then(Value::as_array)
        .ok_or(ZarrError::MissingField { field })?;
    if arr.len() > 16 {
        return Err(ZarrError::BadField {
            field,
            detail: format!("dimension count {} exceeds sanity limit 16", arr.len()),
        });
    }
    arr.iter()
        .map(|x| {
            x.as_u64().ok_or(ZarrError::BadField {
                field,
                detail: format!("{x} is not a non-negative integer"),
            })
        })
        .collect()
}

fn validate_shape_and_chunks(shape: &[u64], chunk_shape: &[u64]) -> Result<(), ZarrError> {
    if shape.len() != chunk_shape.len() {
        return Err(ZarrError::BadField {
            field: "chunks",
            detail: format!(
                "chunk_shape rank {} != array shape rank {}",
                chunk_shape.len(),
                shape.len()
            ),
        });
    }
    let mut total_chunks: u64 = 1;
    for (ax, (&s, &c)) in shape.iter().zip(chunk_shape).enumerate() {
        if s > 0 && c == 0 {
            return Err(ZarrError::BadField {
                field: "chunks",
                detail: format!("chunk dimension {ax} is 0 for non-empty axis of size {s}"),
            });
        }
        if c > 0 {
            let n = s.div_ceil(c);
            total_chunks = total_chunks.checked_mul(n).ok_or_else(|| ZarrError::BadField {
                field: "chunks",
                detail: "total chunk count overflows u64".into(),
            })?;
        }
    }
    let _ = total_chunks;
    Ok(())
}

fn object_map(v: &Value) -> BTreeMap<String, Value> {
    v.as_object()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default()
}

fn is_float_dtype(dtype: SampleType) -> bool {
    matches!(
        dtype,
        SampleType::Float16 | SampleType::Float32 | SampleType::Float64
    )
}

fn is_complex_dtype(dtype: SampleType) -> bool {
    matches!(
        dtype,
        SampleType::CInt16 | SampleType::CInt32 | SampleType::CFloat32 | SampleType::CFloat64
    )
}

/// Validate CF `_FillValue` and `missing_value` attributes on a numeric array so an undecodable
/// sentinel is reported via [`ArrayMeta::unreadable`] instead of silently falling back to the
/// array's `fill_value`.
fn validate_cf_fill_attrs(
    attributes: &BTreeMap<String, Value>,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<(), UnreadableArray> {
    if is_complex_dtype(dtype) {
        return Ok(());
    }
    if let Some(v) = attributes.get("_FillValue")
        && let Err(detail) = decode_fill_value(v, dtype, endianness)
    {
        return Err(UnreadableArray::bad_field("_FillValue", detail));
    }
    if let Some(v) = attributes.get("missing_value")
        && let Err(detail) = decode_fill_values_list(v, dtype, endianness)
    {
        return Err(UnreadableArray::bad_field("missing_value", detail));
    }
    Ok(())
}

/// Parse and validate `chunk_key_encoding.configuration.separator` for Zarr v3 `"default"` and
/// `"v2"` encodings. Only exact `"/"` and `"."` are permitted per the Zarr v3 specification.
fn parse_v3_separator(enc: &Value, default: char) -> Result<char, ZarrError> {
    let Some(cfg) = enc.get("configuration") else {
        return Ok(default);
    };
    if cfg.is_null() {
        return Ok(default);
    }
    let Some(obj) = cfg.as_object() else {
        return Err(ZarrError::BadField {
            field: "chunk_key_encoding.configuration",
            detail: format!("expected object for chunk_key_encoding.configuration, got {cfg}"),
        });
    };
    let Some(sep_val) = obj.get("separator") else {
        return Ok(default);
    };
    match sep_val {
        Value::String(s) if s == "/" => Ok('/'),
        Value::String(s) if s == "." => Ok('.'),
        other => Err(ZarrError::BadField {
            field: "chunk_key_encoding.configuration.separator",
            detail: format!("expected \"/\" or \".\", got {other}"),
        }),
    }
}

/// Parse and validate the `"endian"` field of a Zarr v3 `bytes` codec configuration.
///
/// When `require_endian` is true (multi-byte dtypes, including the `uint64` shard index), an
/// explicit `"little"` or `"big"` string is required; missing or `null` `"endian"` is rejected.
/// When `require_endian` is false (1-byte dtypes like `uint8`/`int8`/`bool`), omitted `"endian"`
/// defaults to [`Endianness::Little`], while explicit `null` or any string other than `"little"`
/// or `"big"` is rejected with [`ZarrError::BadField`].
pub(crate) fn parse_bytes_codec_endian(
    cfg: &Value,
    require_endian: bool,
    field: &'static str,
) -> Result<Endianness, ZarrError> {
    match cfg.get("endian") {
        Some(Value::String(s)) if s == "little" => Ok(Endianness::Little),
        Some(Value::String(s)) if s == "big" => Ok(Endianness::Big),
        None if !require_endian => Ok(Endianness::Little),
        None => Err(ZarrError::BadField {
            field,
            detail: "missing required \"endian\" (\"little\" or \"big\") for multi-byte data type"
                .into(),
        }),
        Some(other) => Err(ZarrError::BadField {
            field,
            detail: format!("expected \"little\" or \"big\", got {other}"),
        }),
    }
}

/// Parse xarray's legacy `attributes["_ARRAY_DIMENSIONS"]` hint for Zarr v3 arrays whose
/// top-level `dimension_names` field is omitted or `null`.
///
/// Only accepts a non-empty, rank-matched array of distinct, non-empty strings; any malformed
/// hint (non-string elements, empty strings, duplicates, wrong rank, or rank-0) is ignored in
/// full so a corrupt attribute can never silently re-bind or transpose spatial axes.
fn parse_v3_legacy_array_dimensions(
    attributes: &BTreeMap<String, Value>,
    rank: usize,
) -> Option<Vec<Option<String>>> {
    if rank == 0 {
        return None;
    }
    let arr = attributes.get("_ARRAY_DIMENSIONS")?.as_array()?;
    if arr.len() != rank {
        return None;
    }
    let mut out = Vec::with_capacity(rank);
    let mut seen = std::collections::HashSet::with_capacity(rank);
    for item in arr {
        let s = item.as_str()?;
        if s.is_empty() || !seen.insert(s) {
            return None;
        }
        out.push(Some(s.to_string()));
    }
    Some(out)
}

/// Validate that a decoded scalar `f64` fill value is an exact finite integer within the range
/// of an integer `dtype` (floating-point dtypes pass through unchanged).
fn validate_integer_fill_f64(fv: f64, dtype: SampleType) -> Result<f64, String> {
    let bounds: (f64, f64) = match dtype {
        SampleType::Bool | SampleType::Uint1 => (0.0, 1.0),
        SampleType::Uint4 => (0.0, 15.0),
        SampleType::Uint8 => (0.0, f64::from(u8::MAX)),
        SampleType::Int8 => (f64::from(i8::MIN), f64::from(i8::MAX)),
        SampleType::Uint12 => (0.0, 4095.0),
        SampleType::Uint16 => (0.0, f64::from(u16::MAX)),
        SampleType::Int16 => (f64::from(i16::MIN), f64::from(i16::MAX)),
        SampleType::Uint32 => (0.0, f64::from(u32::MAX)),
        SampleType::Int32 => (f64::from(i32::MIN), f64::from(i32::MAX)),
        SampleType::Float16
        | SampleType::Float32
        | SampleType::Float64
        | SampleType::CFloat32
        | SampleType::CFloat64
        | SampleType::CInt16
        | SampleType::CInt32
        | SampleType::Int64
        | SampleType::Uint64 => return Ok(fv),
    };
    if !fv.is_finite() || fv.fract() != 0.0 {
        return Err(format!(
            "fill value {fv} is not a finite integer representable as {}",
            dtype.numpy_name()
        ));
    }
    if fv < bounds.0 || fv > bounds.1 {
        return Err(format!(
            "fill value {fv} is out of range [{}..={}] for {}",
            bounds.0 as i64,
            bounds.1 as i64,
            dtype.numpy_name()
        ));
    }
    Ok(fv)
}

fn decode_complex_fill_value(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<Option<(f64, f64)>, String> {
    if matches!(v, Value::Null) {
        return Ok(None);
    }
    let comp_dtype = match dtype {
        SampleType::CFloat32 => SampleType::Float32,
        SampleType::CFloat64 => SampleType::Float64,
        SampleType::CInt16 => SampleType::Int16,
        SampleType::CInt32 => SampleType::Int32,
        other => {
            return Err(format!(
                "complex fill value is not valid for non-complex dtype {}",
                other.numpy_name()
            ));
        }
    };
    match v {
        Value::Array(parts) if parts.len() == 2 => {
            let re = decode_fill_value(&parts[0], comp_dtype, endianness)?.ok_or_else(|| {
                "complex fill_value real component cannot be null".to_string()
            })?;
            let im = decode_fill_value(&parts[1], comp_dtype, endianness)?.ok_or_else(|| {
                "complex fill_value imaginary component cannot be null".to_string()
            })?;
            let re = validate_integer_fill_f64(re, comp_dtype)?;
            let im = validate_integer_fill_f64(im, comp_dtype)?;
            Ok(Some((re, im)))
        }
        other => Err(format!(
            "expected 2-element [re, im] array for {} fill_value, got {other}",
            dtype.numpy_name()
        )),
    }
}

fn decode_complex_fill_values_list(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<Vec<(f64, f64)>, String> {
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Array(arr) if arr.iter().all(Value::is_array) => {
            let mut out = Vec::with_capacity(arr.len());
            for elem in arr {
                if let Some(pair) = decode_complex_fill_value(elem, dtype, endianness)? {
                    out.push(pair);
                }
            }
            Ok(out)
        }
        other => Ok(decode_complex_fill_value(other, dtype, endianness)?
            .into_iter()
            .collect()),
    }
}

fn push_unique_complex(out: &mut Vec<(f64, f64)>, pair: (f64, f64)) {
    let dup = out.iter().any(|&(re, im)| {
        ((re.is_nan() && pair.0.is_nan()) || re == pair.0)
            && ((im.is_nan() && pair.1.is_nan()) || im == pair.1)
    });
    if !dup {
        out.push(pair);
    }
}

/// Decode a Zarr storage `fill_value` into a typed [`StorageFillValue`], preserving exact
/// 64-bit integer values (`Int64`/`Uint64`) and complex `(re, im)` pairs across JSON numbers,
/// numeric strings, `[re, im]` arrays, and `_Unsigned` reinterpretation.
fn decode_storage_fill_value(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
    cf_unsigned: bool,
) -> Result<Option<StorageFillValue>, String> {
    if matches!(v, Value::Null) {
        return Ok(None);
    }
    match dtype {
        SampleType::CFloat32 | SampleType::CFloat64 | SampleType::CInt16 | SampleType::CInt32 => {
            Ok(decode_complex_fill_value(v, dtype, endianness)?
                .map(|(re, im)| StorageFillValue::Complex(re, im)))
        }
        SampleType::Int64 | SampleType::Uint64 => {
            let from_float = |f| {
                cogzilla_raster::exact_i64_from_f64(f)
                    .map(i128::from)
                    .or_else(|| cogzilla_raster::exact_u64_from_f64(f).map(i128::from))
            };
            let integer = match v {
                Value::Number(n) => n
                    .as_i64()
                    .map(i128::from)
                    .or_else(|| n.as_u64().map(i128::from))
                    .or_else(|| n.as_f64().and_then(from_float)),
                Value::String(s) => s
                    .trim()
                    .parse::<i128>()
                    .ok()
                    .or_else(|| s.trim().parse::<f64>().ok().and_then(from_float)),
                Value::Bool(b) => Some(i128::from(*b)),
                _ => None,
            };
            integer.and_then(|i| {
                if dtype == SampleType::Int64 {
                    i64::try_from(i).ok().map(StorageFillValue::Int64)
                } else if cf_unsigned && i < 0 {
                    i64::try_from(i).ok().map(|i| StorageFillValue::Uint64(i as u64))
                } else {
                    u64::try_from(i).ok().map(StorageFillValue::Uint64)
                }
            }).map(Some).ok_or_else(|| format!("fill value {v} is not representable as {}", dtype.numpy_name()))
        }
        _ => {
            let raw = decode_fill_value(v, dtype, endianness)?;
            let adjusted = match raw {
                Some(fv) => {
                    let fv = if cf_unsigned {
                        reinterpret_unsigned_f64(fv, dtype)
                    } else {
                        fv
                    };
                    Some(validate_integer_fill_f64(fv, dtype)?)
                }
                None => None,
            };
            Ok(adjusted.map(StorageFillValue::Float))
        }
    }
}

/// Decode a Zarr/CF fill value (`fill_value`, `_FillValue`, or one element of `missing_value`)
/// for a numeric array of `dtype` and `endianness`.
///
/// Accepts JSON `null` (`Ok(None)`), numbers, booleans, special float spellings (`"NaN"`,
/// `"Infinity"`, `"-Infinity"`), numeric strings, and — on floating-point dtypes — Zarr v3
/// `"0x..."` hex bit patterns and standard base64-encoded IEEE 754 floats (2, 4, or 8 bytes in
/// the array's byte order).
fn decode_fill_value(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<Option<f64>, String> {
    match v {
        Value::Null => Ok(None),
        Value::Number(n) => n
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("numeric fill value {n} is out of f64 range")),
        Value::Bool(b) => Ok(Some(if *b { 1.0 } else { 0.0 })),
        Value::String(s) => decode_fill_value_str(s, dtype, endianness).map(Some),
        other => Err(format!("cannot decode fill value {other}")),
    }
}

fn decode_fill_value_str(
    s: &str,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<f64, String> {
    match s {
        "NaN" => return Ok(f64::NAN),
        "Infinity" => return Ok(f64::INFINITY),
        "-Infinity" => return Ok(f64::NEG_INFINITY),
        _ => {}
    }

    if is_float_dtype(dtype) {
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            return decode_hex_float(hex, s);
        }
        if let Ok(v) = s.parse::<f64>() {
            return Ok(v);
        }
        if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(s) {
            return decode_float_bytes(&bytes, endianness, s);
        }
        return Err(format!(
            "cannot decode string {s:?} as a {} fill value (expected number, NaN/Infinity/-Infinity, 0x hex, or 2/4/8-byte base64 float)",
            dtype.numpy_name()
        ));
    }

    if let Ok(v) = s.parse::<f64>() {
        return Ok(v);
    }

    Err(format!(
        "cannot decode string {s:?} as a {} fill value",
        dtype.numpy_name()
    ))
}

fn decode_hex_float(hex: &str, raw: &str) -> Result<f64, String> {
    match hex.len() {
        4 => u16::from_str_radix(hex, 16)
            .map(|bits| f64::from(half::f16::from_bits(bits).to_f32()))
            .map_err(|_| format!("invalid hex float fill value {raw:?}")),
        8 => u32::from_str_radix(hex, 16)
            .map(|bits| f64::from(f32::from_bits(bits)))
            .map_err(|_| format!("invalid hex float fill value {raw:?}")),
        16 => u64::from_str_radix(hex, 16)
            .map(f64::from_bits)
            .map_err(|_| format!("invalid hex float fill value {raw:?}")),
        _ => Err(format!(
            "invalid hex float fill value {raw:?}: expected 4, 8, or 16 hex digits"
        )),
    }
}

fn decode_float_bytes(bytes: &[u8], endianness: Endianness, raw: &str) -> Result<f64, String> {
    let le = endianness == Endianness::Little;
    match bytes {
        &[b0, b1] => {
            let f = if le { half::f16::from_le_bytes([b0, b1]) } else { half::f16::from_be_bytes([b0, b1]) };
            Ok(f64::from(f.to_f32()))
        }
        &[b0, b1, b2, b3] => {
            let arr = [b0, b1, b2, b3];
            Ok(f64::from(if le { f32::from_le_bytes(arr) } else { f32::from_be_bytes(arr) }))
        }
        &[b0, b1, b2, b3, b4, b5, b6, b7] => {
            let arr = [b0, b1, b2, b3, b4, b5, b6, b7];
            Ok(if le { f64::from_le_bytes(arr) } else { f64::from_be_bytes(arr) })
        }
        other => Err(format!(
            "cannot decode base64 fill value {raw:?}: decoded {} bytes, expected 2, 4, or 8 bytes for IEEE 754 float",
            other.len()
        )),
    }
}

/// Extract one or more fill/missing values from a JSON scalar or array (used for CF `missing_value`).
fn decode_fill_values_list(
    v: &Value,
    dtype: SampleType,
    endianness: Endianness,
) -> Result<Vec<f64>, String> {
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for elem in arr {
                if let Some(val) = decode_fill_value(elem, dtype, endianness)? {
                    out.push(val);
                }
            }
            Ok(out)
        }
        scalar => Ok(decode_fill_value(scalar, dtype, endianness)?
            .into_iter()
            .collect()),
    }
}

fn push_unique_f64(out: &mut Vec<f64>, v: f64) {
    let dup = if v.is_nan() {
        out.iter().any(|x| x.is_nan())
    } else {
        out.contains(&v)
    };
    if !dup {
        out.push(v);
    }
}

/// Parse the CF/NetCDF `_Unsigned` attribute (`"true"`/`"false"` case-insensitively, or JSON bool).
fn parse_cf_unsigned(attrs: &BTreeMap<String, Value>) -> Result<bool, ZarrError> {
    let Some(v) = attrs.get("_Unsigned") else {
        return Ok(false);
    };
    match v {
        Value::Null => Ok(false),
        Value::Bool(b) => Ok(*b),
        Value::String(s) if s.eq_ignore_ascii_case("true") => Ok(true),
        Value::String(s) if s.eq_ignore_ascii_case("false") => Ok(false),
        other => Err(ZarrError::BadField {
            field: "_Unsigned",
            detail: format!("expected boolean or \"true\"/\"false\", got {other}"),
        }),
    }
}

/// Apply CF `_Unsigned = true` bit-reinterpretation to a parsed Zarr dtype.
///
/// Returns `(effective_dtype, was_reinterpreted_from_signed)`. Already-unsigned integer dtypes
/// are accepted as a no-op; floating-point, complex, boolean, and string dtypes are rejected with
/// [`ZarrError::BadField`] naming `_Unsigned`.
fn apply_cf_unsigned(
    dtype: SampleType,
    string_dtype: Option<&StringDtype>,
    cf_unsigned_attr: bool,
) -> Result<(SampleType, bool), ZarrError> {
    if !cf_unsigned_attr {
        return Ok((dtype, false));
    }
    if let Some(sd) = string_dtype {
        return Err(ZarrError::BadField {
            field: "_Unsigned",
            detail: format!(
                "_Unsigned=true is not valid for string dtype {}",
                sd.label()
            ),
        });
    }
    match dtype {
        SampleType::Int8 => Ok((SampleType::Uint8, true)),
        SampleType::Int16 => Ok((SampleType::Uint16, true)),
        SampleType::Int32 => Ok((SampleType::Uint32, true)),
        SampleType::Int64 => Ok((SampleType::Uint64, true)),
        SampleType::Uint8 | SampleType::Uint16 | SampleType::Uint32 | SampleType::Uint64 => {
            Ok((dtype, false))
        }
        other => Err(ZarrError::BadField {
            field: "_Unsigned",
            detail: format!(
                "_Unsigned=true requires an integer dtype, got {}",
                other.numpy_name()
            ),
        }),
    }
}

/// Bit-reinterpret a negative signed-integer sentinel value (`_FillValue`, `missing_value`, or
/// Zarr `fill_value`) as the unsigned integer of the same width.
pub(crate) fn reinterpret_unsigned_f64(v: f64, effective_dtype: SampleType) -> f64 {
    if !v.is_finite() || v.fract() != 0.0 || v >= 0.0 {
        return v;
    }
    match effective_dtype {
        SampleType::Uint8 if v >= f64::from(i8::MIN) => f64::from((v as i8) as u8),
        SampleType::Uint16 if v >= f64::from(i16::MIN) => f64::from((v as i16) as u16),
        SampleType::Uint32 if v >= f64::from(i32::MIN) => f64::from((v as i32) as u32),
        SampleType::Uint64 if v >= (i64::MIN as f64) => ((v as i64) as u64) as f64,
        _ => v,
    }
}

#[cfg(test)]
mod tests;
