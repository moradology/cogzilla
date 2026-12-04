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

pub mod array;
pub mod blosc;
mod codec_primitives;
pub mod codecs;
pub mod crs;
pub mod curvilinear;
pub mod decode_pool;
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
    BoxFuture, ChunkLocation, MaybeSend, MaybeSync, ShardIndexTail, VirtualChunkResolver,
    ZarrStore, is_local_or_non_remote_uri,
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
    read_sparse_chunks_for_band_with_caps, read_strided_chunk_sample_for_band_with_caps,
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

/// High-level cause classification for [`ZarrError`], mirroring `cogzilla_io::ErrorKind`
/// without adding a dependency edge from `cogzilla-zarr` to `cogzilla-io`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ZarrErrorKind {
    /// Malformed or invalid caller input (bad selection, ambiguous variable, non-Zarr prefix).
    InvalidInput,
    /// Requested store, group, variable, key, or chunk does not exist.
    NotFound,
    /// Query or `sel` value falls outside the array's spatial or coordinate extent.
    OutOfBounds,
    /// Access refused by local policy/allowlist or upstream authentication/authorization.
    Forbidden,
    /// Zarr version, data type, rank, codec, CRS, calendar, grid, or operation is not supported.
    Unsupported,
    /// Request or decoded chunk exceeded a configured policy cap or size limit.
    LimitExceeded,
    /// Remote origin or upstream service failed or returned a truncated response.
    Upstream,
    /// Upstream store operation timed out.
    Timeout,
    /// Metadata JSON, schema fields, or compressed chunk stream is structurally corrupt.
    Corrupt,
    /// Generic store or filesystem I/O failure.
    Io,
    /// Unexpected internal error.
    Internal,
}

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
        let (dtype, cf_unsigned) = if has_unsupported_dtype {
            (dtype, false)
        } else {
            apply_cf_unsigned(dtype, string_dtype.as_ref(), parse_cf_unsigned(&attributes)?)?
        };
        if !has_unsupported_dtype && string_dtype.is_none()
            && let Err(why) = validate_cf_fill_attrs(&attributes, dtype, endianness)
        {
            unreadable.get_or_insert(why);
        }
        let fill_value_typed = if has_unsupported_dtype || string_dtype.is_some() {
            None
        } else if let Some(fv) = v.get("fill_value") {
            decode_storage_fill_value(fv, dtype, endianness, cf_unsigned).map_err(|detail| {
                ZarrError::BadField {
                    field: "fill_value",
                    detail,
                }
            })?
        } else {
            None
        };
        let fill_value = fill_value_typed.and_then(StorageFillValue::as_scalar_f64);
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

        Ok(ArrayMeta {
            version: ZarrVersion::V2,
            shape,
            chunk_shape,
            dtype,
            string_dtype,
            endianness,
            fill_value,
            fill_value_typed,
            codecs,
            chunk_key: ChunkKeyEncoding::V2 { separator },
            dimension_names,
            attributes,
            unreadable: unreadable.map(Box::new),
            cf_unsigned,
        })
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
        let dimension_names = match dimension_names {
            Some(names) => Some(names),
            None => parse_v3_legacy_array_dimensions(&attributes, shape.len()),
        };
        let (dtype, cf_unsigned) = if has_unsupported_dtype {
            (dtype, false)
        } else {
            apply_cf_unsigned(dtype, string_dtype.as_ref(), parse_cf_unsigned(&attributes)?)?
        };
        if !has_unsupported_dtype && string_dtype.is_none()
            && let Err(why) = validate_cf_fill_attrs(&attributes, dtype, endianness)
        {
            unreadable.get_or_insert(why);
        }
        let fill_value_typed = if has_unsupported_dtype || string_dtype.is_some() {
            None
        } else if let Some(fv) = v.get("fill_value") {
            decode_storage_fill_value(fv, dtype, endianness, cf_unsigned).map_err(|detail| {
                ZarrError::BadField {
                    field: "fill_value",
                    detail,
                }
            })?
        } else {
            None
        };
        let fill_value = fill_value_typed.and_then(StorageFillValue::as_scalar_f64);

        Ok(ArrayMeta {
            version: ZarrVersion::V3,
            shape,
            chunk_shape,
            dtype,
            string_dtype,
            endianness,
            fill_value,
            fill_value_typed,
            codecs,
            chunk_key,
            dimension_names,
            attributes,
            unreadable: unreadable.map(Box::new),
            cf_unsigned,
        })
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
    /// When CF `_Unsigned = "true"` reinterpreted a signed integer dtype as unsigned, negative
    /// sentinel values are bit-reinterpreted to the unsigned type of the same width.
    pub fn effective_nodata(&self) -> Option<f64> {
        let reinterpret = |v: f64| {
            if self.cf_unsigned {
                reinterpret_unsigned_f64(v, self.dtype)
            } else {
                v
            }
        };
        let storage_fallback = match self.version {
            ZarrVersion::V2 => self.fill_value,
            ZarrVersion::V3 => None,
        };
        self.attributes
            .get("_FillValue")
            .and_then(|v| decode_fill_value(v, self.dtype, self.endianness).ok().flatten())
            .map(reinterpret)
            .or_else(|| {
                self.attributes
                    .get("missing_value")
                    .and_then(|v| decode_fill_values_list(v, self.dtype, self.endianness).ok())
                    .and_then(|list| list.into_iter().next())
                    .map(reinterpret)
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
    pub fn nodata_values(&self) -> Vec<f64> {
        let reinterpret = |v: f64| {
            if self.cf_unsigned {
                reinterpret_unsigned_f64(v, self.dtype)
            } else {
                v
            }
        };
        let storage_fallback = match self.version {
            ZarrVersion::V2 => self.fill_value,
            ZarrVersion::V3 => None,
        };
        let mut out = Vec::new();
        let primary = self
            .attributes
            .get("_FillValue")
            .and_then(|v| decode_fill_value(v, self.dtype, self.endianness).ok().flatten())
            .map(reinterpret)
            .or(storage_fallback);
        if let Some(v) = primary {
            push_unique_f64(&mut out, v);
        }
        if let Some(mv) = self.attributes.get("missing_value")
            && let Ok(vals) = decode_fill_values_list(mv, self.dtype, self.endianness)
        {
            for v in vals {
                push_unique_f64(&mut out, reinterpret(v));
            }
        }
        out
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
        let storage_fallback = match self.version {
            ZarrVersion::V2 => self.storage_fill_complex(),
            ZarrVersion::V3 => None,
        };
        let mut out = Vec::new();
        let primary = self
            .attributes
            .get("_FillValue")
            .and_then(|v| {
                decode_complex_fill_value(v, self.dtype, self.endianness)
                    .ok()
                    .flatten()
            })
            .or(storage_fallback);
        if let Some(pair) = primary {
            push_unique_complex(&mut out, pair);
        }
        if let Some(mv) = self.attributes.get("missing_value")
            && let Ok(vals) = decode_complex_fill_values_list(mv, self.dtype, self.endianness)
        {
            for pair in vals {
                push_unique_complex(&mut out, pair);
            }
        }
        out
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

/// Extract a finite scalar `f64` from a CF attribute value (number or single-element numeric array).
fn cf_scalar_f64(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        Value::Array(arr) if arr.len() == 1 => arr[0].as_f64().filter(|x| x.is_finite()),
        _ => None,
    }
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
        SampleType::Int64 => match v {
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    return Ok(Some(StorageFillValue::Int64(i)));
                }
                if let Some(f) = n.as_f64()
                    && let Some(i) = cogzilla_raster::exact_i64_from_f64(f)
                {
                    return Ok(Some(StorageFillValue::Int64(i)));
                }
                Err(format!("fill value {n} is not representable as int64"))
            }
            Value::String(s) => {
                if let Ok(i) = s.trim().parse::<i64>() {
                    return Ok(Some(StorageFillValue::Int64(i)));
                }
                let f = decode_fill_value_str(s, dtype, endianness)?;
                cogzilla_raster::exact_i64_from_f64(f)
                    .map(|i| Some(StorageFillValue::Int64(i)))
                    .ok_or_else(|| format!("fill value {s:?} is not representable as int64"))
            }
            Value::Bool(b) => Ok(Some(StorageFillValue::Int64(i64::from(*b)))),
            other => Err(format!("cannot decode fill value {other}")),
        },
        SampleType::Uint64 => match v {
            Value::Number(n) => {
                if let Some(u) = n.as_u64() {
                    return Ok(Some(StorageFillValue::Uint64(u)));
                }
                if cf_unsigned
                    && let Some(i) = n.as_i64()
                {
                    return Ok(Some(StorageFillValue::Uint64(i as u64)));
                }
                if let Some(f) = n.as_f64() {
                    let f = if cf_unsigned {
                        reinterpret_unsigned_f64(f, SampleType::Uint64)
                    } else {
                        f
                    };
                    if let Some(u) = cogzilla_raster::exact_u64_from_f64(f) {
                        return Ok(Some(StorageFillValue::Uint64(u)));
                    }
                }
                Err(format!("fill value {n} is not representable as uint64"))
            }
            Value::String(s) => {
                let trimmed = s.trim();
                if let Ok(u) = trimmed.parse::<u64>() {
                    return Ok(Some(StorageFillValue::Uint64(u)));
                }
                if cf_unsigned
                    && let Ok(i) = trimmed.parse::<i64>()
                {
                    return Ok(Some(StorageFillValue::Uint64(i as u64)));
                }
                let f = decode_fill_value_str(s, dtype, endianness)?;
                let f = if cf_unsigned {
                    reinterpret_unsigned_f64(f, SampleType::Uint64)
                } else {
                    f
                };
                cogzilla_raster::exact_u64_from_f64(f)
                    .map(|u| Some(StorageFillValue::Uint64(u)))
                    .ok_or_else(|| format!("fill value {s:?} is not representable as uint64"))
            }
            Value::Bool(b) => Ok(Some(StorageFillValue::Uint64(u64::from(*b)))),
            other => Err(format!("cannot decode fill value {other}")),
        },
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
    match bytes.len() {
        2 => {
            let arr = [bytes[0], bytes[1]];
            let f = match endianness {
                Endianness::Little => half::f16::from_le_bytes(arr),
                Endianness::Big => half::f16::from_be_bytes(arr),
            };
            Ok(f64::from(f.to_f32()))
        }
        4 => {
            let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
            let f = match endianness {
                Endianness::Little => f32::from_le_bytes(arr),
                Endianness::Big => f32::from_be_bytes(arr),
            };
            Ok(f64::from(f))
        }
        8 => {
            let arr = [
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ];
            let f = match endianness {
                Endianness::Little => f64::from_le_bytes(arr),
                Endianness::Big => f64::from_be_bytes(arr),
            };
            Ok(f)
        }
        n => Err(format!(
            "cannot decode base64 fill value {raw:?}: decoded {n} bytes, expected 2, 4, or 8 bytes for IEEE 754 float"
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
mod tests {
    use super::*;

    const V2: &[u8] = br#"{
        "zarr_format": 2,
        "shape": [12, 1800, 3600],
        "chunks": [1, 600, 600],
        "dtype": "<f4",
        "fill_value": "NaN",
        "order": "C",
        "dimension_separator": "/",
        "filters": [{"id": "shuffle", "elementsize": 4}],
        "compressor": {"id": "blosc", "cname": "zstd", "clevel": 5, "shuffle": 1}
    }"#;

    const V2_ATTRS: &[u8] = br#"{"_ARRAY_DIMENSIONS": ["time", "lat", "lon"], "units": "K"}"#;

    const V3: &[u8] = br#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1800, 3600],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [512, 512]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "big"}},
            {"name": "blosc", "configuration": {"cname": "lz4", "clevel": 5}}
        ],
        "dimension_names": ["y", "x"],
        "attributes": {"grid_mapping": "spatial_ref"}
    }"#;

    #[test]
    fn v2_metadata_is_strict() {
        use serde_json::json;

        for (field, rejected, accepted, offending) in [
            ("zarr_format", json!(2.0), json!(2), "2.0"),
            ("order", json!("f"), json!("F"), "\"f\""),
            (
                "dimension_separator",
                json!("/rest"),
                json!("/"),
                "\"/rest\"",
            ),
            (
                "filters",
                json!({"id": "shuffle"}),
                json!([{"id": "shuffle"}]),
                "{\"id\":\"shuffle\"}",
            ),
            ("dtype", json!("=f4"), json!("<f4"), "\"=f4\""),
            (
                "compressor",
                json!({"id": "pco"}),
                json!({"id": "pcodec"}),
                "\"pco\"",
            ),
            (
                "filters",
                json!([{"id": "shuffle"}, {"id": "bitround", "keepbits": 10}]),
                json!([{"id": "bitround", "keepbits": 10}, {"id": "shuffle"}]),
                "\"bitround\"",
            ),
        ] {
            let mut meta = json!({"shape": [2, 3], "chunks": [2, 3], "dtype": "<f4"});
            meta[field] = rejected;
            let error = ArrayMeta::from_v2_value(&meta, None).unwrap_err();
            let message = error.to_string();
            assert!(
                message.contains(field) && message.contains(offending),
                "{error}"
            );
            meta[field] = accepted;
            ArrayMeta::from_v2_value(&meta, None).unwrap();
        }
    }

    #[test]
    fn v2_chain_has_the_v3_shape() {
        let v2 = ArrayMeta::from_v2(
            br#"{"dtype":">f4","order":"F","shape":[4,6],"chunks":[4,6],"filters":[{"id":"shuffle","elementsize":4}],"compressor":{"id":"zstd","level":3}}"#,
            None,
        )
        .unwrap();
        let equivalent = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 6],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 6]}},
            "chunk_key_encoding": {"name": "v2"},
            "codecs": [
                {"name": "transpose", "configuration": {"order": [1, 0]}},
                {"name": "bytes", "configuration": {"endian": "big"}},
                {"name": "shuffle", "configuration": {"elementsize": 4}},
                {"name": "zstd", "configuration": {"level": 3}},
            ],
        });
        assert_eq!(
            v2.codecs
                .iter()
                .map(|c| c.name.as_str())
                .collect::<Vec<_>>(),
            ["transpose", "bytes", "shuffle", "zstd"]
        );
        let v3 = ArrayMeta::from_v3_value(&equivalent).unwrap();
        assert_eq!(v2.codecs, v3.codecs);
    }

    #[test]
    fn v2_bytes_codec_takes_its_byte_order_from_the_last_array_codec() {
        // A big-endian array whose filter encodes to a little-endian wire dtype.
        let meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[6],"chunks":[6],"dtype":">f8","fill_value":0.0,"order":"C","filters":[{"id":"fixedscaleoffset","scale":4.0,"offset":0.0,"dtype":">f8","astype":"<i2"}],"compressor":null}"#,
            None,
        )
        .unwrap();
        let names: Vec<_> = meta.codecs.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["fixedscaleoffset", "bytes"]);
        assert_eq!(meta.codecs[1].configuration["endian"], "little");

        // With no declared wire byte order the array dtype decides.
        let meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[6],"chunks":[6],"dtype":">f8","fill_value":0.0,"order":"C","filters":[{"id":"bitround","keepbits":8}],"compressor":null}"#,
            None,
        )
        .unwrap();
        assert_eq!(meta.codecs[1].configuration["endian"], "big");
    }

    #[test]
    fn v2_array_is_read_including_xarray_dimension_names() {
        let m = ArrayMeta::from_v2(V2, Some(V2_ATTRS)).unwrap();
        assert_eq!(m.version, ZarrVersion::V2);
        assert_eq!(m.shape, vec![12, 1800, 3600]);
        assert_eq!(m.chunk_shape, vec![1, 600, 600]);
        assert_eq!(m.dtype, SampleType::Float32);
        assert_eq!(m.endianness, Endianness::Little);
        assert!(m.fill_value.unwrap().is_nan());
        assert_eq!(
            m.codecs.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            ["bytes", "shuffle", "blosc"]
        );
        assert_eq!(
            m.dimension_names,
            Some(vec![
                Some("time".to_string()),
                Some("lat".to_string()),
                Some("lon".to_string())
            ])
        );
        assert_eq!(m.rank(), 3);
        m.require_renderable_rank().unwrap();
    }

    #[test]
    fn v2_chunk_grid_rounds_up_and_keys_use_the_declared_separator() {
        let m = ArrayMeta::from_v2(V2, None).unwrap();
        assert_eq!(m.chunks_per_dim(), vec![12, 3, 6]);
        assert_eq!(m.chunk_count(), 12 * 3 * 6);
        assert_eq!(m.chunk_key(&[0, 1, 2]), "0/1/2");
    }

    #[test]
    fn v2_default_separator_is_a_dot() {
        let src = br#"{"zarr_format":2,"shape":[4,4],"chunks":[2,2],"dtype":"|u1","fill_value":0}"#;
        let m = ArrayMeta::from_v2(src, None).unwrap();
        assert_eq!(m.chunk_key(&[1, 0]), "1.0");
        assert_eq!(m.dtype, SampleType::Uint8);
        assert_eq!(m.fill_value, Some(0.0));
        assert_eq!(
            m.codecs,
            [CodecSpec {
                name: "bytes".into(),
                configuration: Value::Null,
            }]
        );
    }

    #[test]
    fn v3_array_is_read_with_endianness_from_the_bytes_codec() {
        let m = ArrayMeta::from_v3(V3).unwrap();
        assert_eq!(m.version, ZarrVersion::V3);
        assert_eq!(m.shape, vec![1800, 3600]);
        assert_eq!(m.chunk_shape, vec![512, 512]);
        assert_eq!(m.dtype, SampleType::Uint16);
        assert_eq!(m.endianness, Endianness::Big);
        assert_eq!(m.fill_value, Some(0.0));
        assert_eq!(m.chunks_per_dim(), vec![4, 8]);
        assert_eq!(m.chunk_key(&[3, 7]), "c/3/7");
        assert_eq!(
            m.attributes.get("grid_mapping").and_then(Value::as_str),
            Some("spatial_ref")
        );
    }

    #[test]
    fn v3_v2_chunk_key_encoding_is_honoured() {
        let src = br#"{
            "zarr_format": 3, "shape": [8, 8], "data_type": "float64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "chunk_key_encoding": {"name": "v2"},
            "fill_value": "-Infinity", "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        }"#;
        let m = ArrayMeta::from_v3(src).unwrap();
        assert_eq!(m.chunk_key(&[1, 1]), "1.1");
        assert_eq!(m.fill_value, Some(f64::NEG_INFINITY));
        assert_eq!(m.codecs[0].name, "bytes");
        assert!(m.dtype.needs_f64());
    }

    #[test]
    fn v3_falls_back_to_array_dimensions_attribute_when_dimension_names_omitted() {
        // Omitted `dimension_names` falls back to `_ARRAY_DIMENSIONS`.
        let src = br#"{
            "zarr_format": 3, "shape": [2, 4, 8, 8], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 4, 4]}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {"_ARRAY_DIMENSIONS": ["member", "time", "latitude", "longitude"]}
        }"#;
        let m = ArrayMeta::from_v3(src).unwrap();
        assert_eq!(
            m.dimension_names,
            Some(vec![
                Some("member".into()),
                Some("time".into()),
                Some("latitude".into()),
                Some("longitude".into()),
            ])
        );

        // Top-level `"dimension_names": null` also enters the fallback.
        let src_null = br#"{
            "zarr_format": 3, "shape": [2, 8, 8], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 4, 4]}},
            "fill_value": "NaN",
            "dimension_names": null,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {"_ARRAY_DIMENSIONS": ["time", "y", "x"]}
        }"#;
        let m_null = ArrayMeta::from_v3(src_null).unwrap();
        assert_eq!(
            m_null.dimension_names,
            Some(vec![Some("time".into()), Some("y".into()), Some("x".into())])
        );

        // Explicit top-level `dimension_names` (including all-null `[null, null]`) wins in full.
        let src_explicit = br#"{
            "zarr_format": 3, "shape": [8, 8], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "fill_value": "NaN",
            "dimension_names": ["y", "x"],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {"_ARRAY_DIMENSIONS": ["lat", "lon"]}
        }"#;
        let m2 = ArrayMeta::from_v3(src_explicit).unwrap();
        assert_eq!(m2.dimension_names, Some(vec![Some("y".into()), Some("x".into())]));

        let src_all_null = br#"{
            "zarr_format": 3, "shape": [4, 8, 8], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4, 4]}},
            "fill_value": "NaN",
            "dimension_names": [null, null, null],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {"_ARRAY_DIMENSIONS": ["time", "y", "x"]}
        }"#;
        let m_all_null = ArrayMeta::from_v3(src_all_null).unwrap();
        assert_eq!(m_all_null.dimension_names, Some(vec![None, None, None]));

        // Malformed legacy `_ARRAY_DIMENSIONS` hints (non-string, duplicate, empty string, wrong rank)
        // are ignored in full so they cannot silently re-bind or transpose axes.
        for bad_attr in [
            r#"["x", "y", 17]"#,
            r#"["time", "time", "x"]"#,
            r#"["time", "", "x"]"#,
            r#"["y", "x"]"#,
            r#""not-an-array""#,
        ] {
            let src_bad = format!(
                r#"{{
                    "zarr_format": 3, "shape": [4, 3, 4], "data_type": "float32",
                    "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [2, 3, 4]}}}},
                    "fill_value": "NaN",
                    "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                    "attributes": {{"_ARRAY_DIMENSIONS": {bad_attr}}}
                }}"#
            );
            let mb = ArrayMeta::from_v3(src_bad.as_bytes()).unwrap();
            assert_eq!(mb.dimension_names, None, "bad _ARRAY_DIMENSIONS {bad_attr} must be ignored");
        }
    }

    #[test]
    fn a_rank_below_two_is_refused_while_nd_arrays_are_accepted() {
        let src1 = br#"{
            "zarr_format": 3, "shape": [4], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "fill_value": null, "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        }"#;
        let m1 = ArrayMeta::from_v3(src1).unwrap();
        let err1 = m1.require_renderable_rank().unwrap_err();
        assert!(matches!(err1, ZarrError::UnsupportedRank(1)), "{err1}");

        let src4 = br#"{
            "zarr_format": 3, "shape": [2, 3, 4, 5], "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 1, 2, 2]}},
            "fill_value": null, "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
        }"#;
        let m4 = ArrayMeta::from_v3(src4).unwrap();
        assert_eq!(m4.fill_value, None);
        m4.require_renderable_rank().unwrap();
    }

    #[test]
    fn parses_string_coordinate_dtypes_and_refuses_bare_object() {
        let s_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"|S8"}"#,
            None,
        )
        .unwrap();
        assert_eq!(s_meta.string_dtype, Some(StringDtype::FixedBytes(8)));
        assert_eq!(s_meta.dtype_label(), "|S8");
        assert!(s_meta.numeric_dtype().is_err());

        let u_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"<U12"}"#,
            None,
        )
        .unwrap();
        assert_eq!(
            u_meta.string_dtype,
            Some(StringDtype::FixedUtf32 {
                len: 12,
                endianness: Endianness::Little
            })
        );

        let vlen_meta = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"|O","filters":[{"id":"vlen-utf8"}]}"#,
            None,
        )
        .unwrap();
        assert_eq!(vlen_meta.string_dtype, Some(StringDtype::VlenUtf8));

        let bad_obj = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[3],"chunks":[3],"dtype":"|O"}"#,
            None,
        )
        .unwrap_err();
        assert!(matches!(bad_obj, ZarrError::UnsupportedSampleType(_)), "{bad_obj}");

        let v3_str = ArrayMeta::from_v3(
            br#"{"zarr_format":3,"shape":[3],"data_type":"string","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[3]}},"codecs":[{"name":"vlen-utf8"}]}"#,
        )
        .unwrap();
        assert_eq!(v3_str.string_dtype, Some(StringDtype::VlenUtf8));
    }

    #[test]
    fn an_unreadable_dtype_is_refused_by_name() {
        for (raw, want_dt, want_endian) in [
            (r#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":"<c8"}"#, SampleType::CFloat32, Endianness::Little),
            (r#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":">c8"}"#, SampleType::CFloat32, Endianness::Big),
            (r#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":"<c16"}"#, SampleType::CFloat64, Endianness::Little),
            (r#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":">c16"}"#, SampleType::CFloat64, Endianness::Big),
        ] {
            let m = ArrayMeta::from_v2(raw.as_bytes(), None).unwrap();
            assert_eq!(m.dtype, want_dt);
            assert_eq!(m.endianness, want_endian);
        }
        let v3_c64 = ArrayMeta::from_v3(
            br#"{"zarr_format":3,"shape":[2,2],"data_type":"complex64","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"codecs":[]}"#,
        )
        .unwrap();
        assert_eq!(v3_c64.dtype, SampleType::CFloat32);
        let v3_c128 = ArrayMeta::from_v3(
            br#"{"zarr_format":3,"shape":[2,2],"data_type":"complex128","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"codecs":[]}"#,
        )
        .unwrap();
        assert_eq!(v3_c128.dtype, SampleType::CFloat64);

        let src_void = br#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":"|V8"}"#;
        let err = ArrayMeta::from_v2(src_void, None).unwrap_err();
        assert!(
            matches!(&err, ZarrError::UnsupportedSampleType(d) if d == "V8"),
            "{err}"
        );
        let src_f16 = br#"{"zarr_format":2,"shape":[2,2],"chunks":[1,1],"dtype":"<f16"}"#;
        let err_f16 = ArrayMeta::from_v2(src_f16, None).unwrap_err();
        assert!(
            matches!(&err_f16, ZarrError::UnsupportedSampleType(d) if d == "f16"),
            "{err_f16}"
        );
    }

    #[test]
    fn zero_dimensional_arrays_use_the_specified_single_key() {
        assert_eq!(ChunkKeyEncoding::V2 { separator: '.' }.key(&[]), "0");
        assert_eq!(ChunkKeyEncoding::Default { separator: '/' }.key(&[]), "c");
    }

    #[test]
    fn wide_dtypes_are_flagged_so_the_data_paths_keep_them_exact() {
        for dt in [
            SampleType::Int32,
            SampleType::Uint32,
            SampleType::Int64,
            SampleType::Uint64,
            SampleType::Float64,
            SampleType::CInt32,
            SampleType::CFloat64,
        ] {
            assert!(dt.needs_f64(), "{dt:?}");
        }
        for dt in [
            SampleType::Uint8,
            SampleType::Int16,
            SampleType::Float32,
            SampleType::CInt16,
            SampleType::CFloat32,
        ] {
            assert!(!dt.needs_f64(), "{dt:?}");
        }
    }

    #[test]
    fn v2_one_byte_array_widened_by_big_endian_astype_preserves_wire_endianness() {
        let zarray = br#"{
            "zarr_format": 2,
            "shape": [4, 4],
            "chunks": [4, 4],
            "dtype": "|u1",
            "fill_value": 0,
            "order": "C",
            "filters": [{"id": "astype", "decode_dtype": "|u1", "encode_dtype": ">i2"}],
            "compressor": null
        }"#;
        let meta = ArrayMeta::from_v2(zarray, None).expect("parse v2 widened astype");
        let bytes = meta
            .codecs
            .iter()
            .find(|c| c.name == "bytes")
            .expect("bytes codec inserted");
        assert_eq!(bytes.configuration["endian"], "big");
    }

    #[test]
    fn cf_unsigned_reinterprets_signed_integer_dtypes_and_sentinels() {
        for (v2_dtype, v3_dtype, want_dt, want_stored, neg_fill, want_fill, neg_miss, want_miss) in [
            ("|i1", "int8", SampleType::Uint8, SampleType::Int8, -1_i64, 255.0, -128_i64, 128.0),
            ("<i2", "int16", SampleType::Uint16, SampleType::Int16, -1, 65535.0, -32768, 32768.0),
            ("<i4", "int32", SampleType::Uint32, SampleType::Int32, -1, 4_294_967_295.0, i64::from(i32::MIN), 2_147_483_648.0),
            ("<i8", "int64", SampleType::Uint64, SampleType::Int64, -1, (u64::MAX) as f64, i64::MIN, 9_223_372_036_854_775_808.0),
        ] {
            let zarray = serde_json::json!({
                "zarr_format": 2,
                "shape": [4, 4],
                "chunks": [4, 4],
                "dtype": v2_dtype,
                "fill_value": neg_fill,
                "order": "C"
            });
            let zattrs = serde_json::json!({
                "_Unsigned": "true",
                "_FillValue": neg_fill,
                "missing_value": neg_miss
            });
            let m2 = ArrayMeta::from_v2_value(&zarray, Some(&zattrs)).unwrap();
            assert_eq!(m2.dtype, want_dt);
            assert!(m2.cf_unsigned);
            assert_eq!(m2.stored_dtype().unwrap(), want_stored);
            assert_eq!(m2.fill_value, Some(want_fill));
            assert_eq!(m2.effective_nodata(), Some(want_fill));
            assert_eq!(m2.nodata_values(), vec![want_fill, want_miss]);

            let v3 = serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [4, 4],
                "data_type": v3_dtype,
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                "fill_value": neg_fill,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "attributes": { "_Unsigned": true, "_FillValue": neg_fill }
            });
            let m3 = ArrayMeta::from_v3_value(&v3).unwrap();
            assert_eq!(m3.dtype, want_dt);
            assert!(m3.cf_unsigned);
            assert_eq!(m3.stored_dtype().unwrap(), want_stored);
            assert_eq!(m3.effective_nodata(), Some(want_fill));
        }

        // Case-insensitive "TRUE" and "false" / false handling.
        let upper = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<i2","fill_value":-32768}"#,
            Some(br#"{"_Unsigned":"TRUE"}"#),
        )
        .unwrap();
        assert_eq!(upper.dtype, SampleType::Uint16);
        assert_eq!(upper.effective_nodata(), Some(32768.0));

        let false_on_f32 = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f4","fill_value":"NaN"}"#,
            Some(br#"{"_Unsigned":"false"}"#),
        )
        .unwrap();
        assert_eq!(false_on_f32.dtype, SampleType::Float32);
        assert!(!false_on_f32.cf_unsigned);

        // Invalid _Unsigned values or nonsensical dtypes fail with BadField("_Unsigned").
        let bad_f32 = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f4","fill_value":0}"#,
            Some(br#"{"_Unsigned":"true"}"#),
        )
        .unwrap_err();
        assert!(
            matches!(bad_f32, ZarrError::BadField { field: "_Unsigned", .. }),
            "{bad_f32}"
        );

        let bad_val = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<i2","fill_value":0}"#,
            Some(br#"{"_Unsigned":"maybe"}"#),
        )
        .unwrap_err();
        assert!(
            matches!(bad_val, ZarrError::BadField { field: "_Unsigned", .. }),
            "{bad_val}"
        );
    }

    #[test]
    fn nodata_values_includes_both_fill_value_and_missing_value() {
        // Explicit _FillValue + scalar missing_value
        let m = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[4,4],"chunks":[4,4],"dtype":"<f4","fill_value":0}"#,
            Some(br#"{"_FillValue":-9999,"missing_value":-999}"#),
        )
        .unwrap();
        assert_eq!(m.effective_nodata(), Some(-9999.0));
        assert_eq!(m.nodata_values(), vec![-9999.0, -999.0]);

        // Zarr fill_value (no _FillValue attr) + array missing_value
        let m2 = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[4,4],"chunks":[4,4],"dtype":"<f4","fill_value":-9999}"#,
            Some(br#"{"missing_value":[-999, -888, -9999]}"#),
        )
        .unwrap();
        assert_eq!(m2.nodata_values(), vec![-9999.0, -999.0, -888.0]);
    }

    #[test]
    fn zarr_v3_storage_fill_value_is_not_nodata_without_cf_attribute() {
        let make_v3 = |dtype: &str, fill: serde_json::Value, attrs: serde_json::Value| {
            ArrayMeta::from_v3_value(&serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [4, 4],
                "data_type": dtype,
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                "fill_value": fill,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "attributes": attrs,
            }))
            .unwrap()
        };

        // 1) Zarr v3 uint8 with storage fill_value = 0 and no CF attributes -> NOT nodata (#1276)
        let v3_no_cf = make_v3("uint8", serde_json::json!(0), serde_json::json!({}));
        assert_eq!(v3_no_cf.fill_value, Some(0.0));
        assert_eq!(v3_no_cf.effective_nodata(), None);
        assert!(v3_no_cf.nodata_values().is_empty());

        // 2) Zarr v3 uint8 with storage fill_value = 0 AND CF _FillValue = 0 -> 0 IS nodata
        let v3_cf_fill = make_v3(
            "uint8",
            serde_json::json!(0),
            serde_json::json!({"_FillValue": 0}),
        );
        assert_eq!(v3_cf_fill.effective_nodata(), Some(0.0));
        assert_eq!(v3_cf_fill.nodata_values(), vec![0.0]);

        // 3) Zarr v3 uint8 with storage fill_value = 0 AND CF missing_value = 255 -> 255 only, not 0
        let v3_cf_miss = make_v3(
            "uint8",
            serde_json::json!(0),
            serde_json::json!({"missing_value": 255}),
        );
        assert_eq!(v3_cf_miss.effective_nodata(), Some(255.0));
        assert_eq!(v3_cf_miss.nodata_values(), vec![255.0]);

        // 4) Zarr v3 float32 with storage fill_value = "NaN" and no CF attributes
        let v3_f32_nan = make_v3("float32", serde_json::json!("NaN"), serde_json::json!({}));
        assert!(v3_f32_nan.fill_value.unwrap().is_nan());
        assert_eq!(v3_f32_nan.effective_nodata(), None);
        assert!(v3_f32_nan.nodata_values().is_empty());

        // 5) Zarr v2 control: .zarray fill_value = 0 IS nodata; fill_value = null is None
        let v2_zero = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[4,4],"chunks":[4,4],"dtype":"|u1","fill_value":0}"#,
            None,
        )
        .unwrap();
        assert_eq!(v2_zero.effective_nodata(), Some(0.0));
        assert_eq!(v2_zero.nodata_values(), vec![0.0]);

        let v2_null = ArrayMeta::from_v2(
            br#"{"zarr_format":2,"shape":[4,4],"chunks":[4,4],"dtype":"|u1","fill_value":null}"#,
            None,
        )
        .unwrap();
        assert_eq!(v2_null.effective_nodata(), None);
        assert!(v2_null.nodata_values().is_empty());
    }

    #[test]
    fn v3_extension_and_v2_structured_dtypes_report_unsupported_data_type() {
        // v3 fixed_length_utf32 (xarray string coordinate)
        let v3_utf32 = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [3],
            "data_type": {"name": "fixed_length_utf32", "configuration": {"length_bytes": 16}},
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
            "fill_value": "",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["labels"],
            "attributes": {}
        });
        let err = ArrayMeta::from_v3_value(&v3_utf32).unwrap_err();
        assert!(
            matches!(&err, ZarrError::UnsupportedSampleType(name) if name == "fixed_length_utf32"),
            "{err}"
        );
        assert_eq!(err.to_string(), "unsupported data type fixed_length_utf32");
        let listed = ArrayMeta::from_v3_value_listed(&v3_utf32).unwrap();
        assert!(listed.unreadable.is_some());
        assert_eq!(listed.dtype_label(), "fixed_length_utf32");
        assert_eq!(listed.require_readable().unwrap_err().to_string(), err.to_string());

        // v3 numpy.datetime64
        let v3_dt64 = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4],
            "data_type": {"name": "numpy.datetime64", "configuration": {"unit": "ns", "scale_factor": 1}},
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "fill_value": 0,
            "codecs": ["bytes"],
            "attributes": {}
        });
        let err_dt = ArrayMeta::from_v3_value(&v3_dt64).unwrap_err();
        assert_eq!(err_dt.to_string(), "unsupported data type numpy.datetime64");
        let listed_dt = ArrayMeta::from_v3_value_listed(&v3_dt64).unwrap();
        assert_eq!(listed_dt.dtype_label(), "numpy.datetime64");

        // v2 datetime64[ns]
        let v2_dt64 = serde_json::json!({
            "zarr_format": 2,
            "shape": [4, 4],
            "chunks": [4, 4],
            "dtype": "<M8[ns]",
            "fill_value": null,
            "order": "C"
        });
        let err_v2_dt = ArrayMeta::from_v2_value(&v2_dt64, None).unwrap_err();
        assert!(
            matches!(&err_v2_dt, ZarrError::UnsupportedSampleType(d) if d == "M8[ns]"),
            "{err_v2_dt}"
        );
        let listed_v2_dt = ArrayMeta::from_v2_value_listed(&v2_dt64, None).unwrap();
        assert_eq!(
            listed_v2_dt.require_readable().unwrap_err().to_string(),
            err_v2_dt.to_string()
        );

        // v2 structured dtype
        let v2_struct = serde_json::json!({
            "zarr_format": 2,
            "shape": [4, 4],
            "chunks": [4, 4],
            "dtype": [["a", "<i4"], ["b", "<f4"]],
            "fill_value": null,
            "order": "C"
        });
        let err_v2_struct = ArrayMeta::from_v2_value(&v2_struct, None).unwrap_err();
        assert!(
            matches!(&err_v2_struct, ZarrError::UnsupportedSampleType(d) if d.contains("<i4")),
            "{err_v2_struct}"
        );
        let listed_v2_struct = ArrayMeta::from_v2_value_listed(&v2_struct, None).unwrap();
        assert_eq!(
            listed_v2_struct.require_readable().unwrap_err().to_string(),
            err_v2_struct.to_string()
        );
    }

    #[test]
    fn base64_and_hex_float_fill_and_missing_values_decode_and_reject_garbage() {
        let make_v3 = |dtype: &str, endian: &str, attrs: Value| {
            serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [4, 4],
                "data_type": dtype,
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                "fill_value": "NaN",
                "codecs": [{"name": "bytes", "configuration": {"endian": endian}}],
                "attributes": attrs,
            })
        };

        // 1) xarray v3 float32 with 8-byte LE f64 base64 _FillValue ("AAAAAICHw8A=" == -9999.0)
        let m_xarray = ArrayMeta::from_v3_value(&make_v3(
            "float32",
            "little",
            serde_json::json!({"_FillValue": "AAAAAICHw8A="}),
        ))
        .unwrap();
        assert_eq!(m_xarray.effective_nodata(), Some(-9999.0));
        assert_eq!(m_xarray.nodata_values(), vec![-9999.0]);

        // 2) xarray v3 default NaN base64 ("AAAAAAAA+H8=")
        let m_nan = ArrayMeta::from_v3_value(&make_v3(
            "float32",
            "little",
            serde_json::json!({"_FillValue": "AAAAAAAA+H8="}),
        ))
        .unwrap();
        assert!(m_nan.effective_nodata().unwrap().is_nan());

        // 3) 4-byte LE f32 base64 and 4-byte BE f32 base64
        let f32_le_b64 = base64::engine::general_purpose::STANDARD.encode((-9999.0_f32).to_le_bytes());
        let f32_be_b64 = base64::engine::general_purpose::STANDARD.encode((-9999.0_f32).to_be_bytes());
        let m_f32_le = ArrayMeta::from_v3_value(&make_v3(
            "float32",
            "little",
            serde_json::json!({"_FillValue": f32_le_b64}),
        ))
        .unwrap();
        assert_eq!(m_f32_le.effective_nodata(), Some(-9999.0));
        let m_f32_be = ArrayMeta::from_v3_value(&make_v3(
            "float32",
            "big",
            serde_json::json!({"_FillValue": f32_be_b64}),
        ))
        .unwrap();
        assert_eq!(m_f32_be.effective_nodata(), Some(-9999.0));

        // 4) 2-byte LE f16 base64
        let f16_val = half::f16::from_f32(-999.0);
        let f16_b64 = base64::engine::general_purpose::STANDARD.encode(f16_val.to_le_bytes());
        let m_f16 = ArrayMeta::from_v3_value(&make_v3(
            "float16",
            "little",
            serde_json::json!({"_FillValue": f16_b64}),
        ))
        .unwrap();
        assert_eq!(m_f16.effective_nodata(), Some(f64::from(f16_val.to_f32())));

        // 5) 0x hex strings (f32 and f64)
        let m_hex = ArrayMeta::from_v3_value(&make_v3(
            "float32",
            "little",
            serde_json::json!({
                "_FillValue": "0xc61c3c00",
                "missing_value": ["0xc0c3878000000000", "0xc45e0000"]
            }),
        ))
        .unwrap();
        assert_eq!(m_hex.effective_nodata(), Some(-9999.0));
        assert_eq!(m_hex.nodata_values(), vec![-9999.0, -888.0]);

        // 6) Vector missing_value with base64 elements
        let m888_b64 = base64::engine::general_purpose::STANDARD.encode((-888.0_f32).to_le_bytes());
        let m_vec = ArrayMeta::from_v3_value(&make_v3(
            "float32",
            "little",
            serde_json::json!({"missing_value": ["AAAAAICHw8A=", m888_b64]}),
        ))
        .unwrap();
        assert_eq!(m_vec.effective_nodata(), Some(-9999.0));
        assert_eq!(m_vec.nodata_values(), vec![-9999.0, -888.0]);

        // 7) Undecodable _FillValue or missing_value is reported, not silently ignored
        for bad_val in ["not-a-float!", "AAAA", ""] {
            let err = ArrayMeta::from_v3_value(&make_v3(
                "float32",
                "little",
                serde_json::json!({"_FillValue": bad_val}),
            ))
            .unwrap_err();
            assert!(
                matches!(err, ZarrError::BadField { field: "_FillValue", .. }),
                "expected BadField(_FillValue) for {bad_val:?}, got {err:?}"
            );
        }
        let err_mv = ArrayMeta::from_v3_value(&make_v3(
            "float32",
            "little",
            serde_json::json!({"missing_value": ["AAAAAICHw8A=", "bogus!"]}),
        ))
        .unwrap_err();
        assert!(
            matches!(err_mv, ZarrError::BadField { field: "missing_value", .. }),
            "{err_mv:?}"
        );
    }

    #[test]
    fn zarr_error_kind_classifies_every_variant() {
        let json_err = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
        let cases: Vec<(ZarrError, ZarrErrorKind)> = vec![
            (ZarrError::Json(json_err), ZarrErrorKind::Corrupt),
            (ZarrError::MissingField { field: "shape" }, ZarrErrorKind::Corrupt),
            (
                ZarrError::BadField {
                    field: "chunks",
                    detail: "must be positive".into(),
                },
                ZarrErrorKind::Corrupt,
            ),
            (ZarrError::UnsupportedVersion(4), ZarrErrorKind::Unsupported),
            (
                ZarrError::UnsupportedSampleType("V8".into()),
                ZarrErrorKind::Unsupported,
            ),
            (ZarrError::UnsupportedRank(1), ZarrErrorKind::Unsupported),
            (
                ZarrError::NotAZarrStore {
                    searched: "zarr.json",
                },
                ZarrErrorKind::InvalidInput,
            ),
            (
                ZarrError::GroupNotFound {
                    path: "sub".into(),
                },
                ZarrErrorKind::NotFound,
            ),
            (
                ZarrError::Io {
                    key: "k".into(),
                    message: "disk error".into(),
                },
                ZarrErrorKind::Io,
            ),
            (
                ZarrError::UnsupportedCodec {
                    codec: "mystery".into(),
                    chunk_key: "0.0".into(),
                    supported: "gzip",
                },
                ZarrErrorKind::Unsupported,
            ),
            (
                ZarrError::Codec {
                    codec: "zstd".into(),
                    chunk_key: "0.0".into(),
                    detail: "corrupt frame".into(),
                },
                ZarrErrorKind::Corrupt,
            ),
            (
                ZarrError::ChunkTooLarge {
                    chunk_key: "0.0".into(),
                    bytes: 1024,
                    cap: 512,
                },
                ZarrErrorKind::LimitExceeded,
            ),
            (
                ZarrError::MissingChunk {
                    chunk_key: "0.0".into(),
                },
                ZarrErrorKind::NotFound,
            ),
            (
                ZarrError::InvalidSelection {
                    detail: "bad band".into(),
                },
                ZarrErrorKind::InvalidInput,
            ),
            (
                ZarrError::UnsupportedCrs {
                    crs: "EPSG:99999".into(),
                    detail: "unknown".into(),
                },
                ZarrErrorKind::Unsupported,
            ),
            (
                ZarrError::IrregularGrid {
                    dim: "x".into(),
                    index: 2,
                    detail: "non-uniform".into(),
                },
                ZarrErrorKind::Unsupported,
            ),
            (
                ZarrError::VariableNotFound {
                    requested: "t2m".into(),
                    available: vec!["sst".into()],
                },
                ZarrErrorKind::NotFound,
            ),
            (
                ZarrError::AmbiguousVariable {
                    available: vec!["a".into(), "b".into()],
                },
                ZarrErrorKind::InvalidInput,
            ),
            (
                ZarrError::InvalidSel {
                    detail: "bad syntax".into(),
                },
                ZarrErrorKind::InvalidInput,
            ),
            (
                ZarrError::SelOutOfRange {
                    dim: "time".into(),
                    requested: "2099".into(),
                    min: "2000".into(),
                    max: "2020".into(),
                },
                ZarrErrorKind::OutOfBounds,
            ),
            (
                ZarrError::UnsupportedCalendar {
                    calendar: "360_day".into(),
                    detail: "unsupported".into(),
                },
                ZarrErrorKind::Unsupported,
            ),
            (
                ZarrError::NotFound {
                    key: "s3://b/k".into(),
                },
                ZarrErrorKind::NotFound,
            ),
            (
                ZarrError::OutOfBounds {
                    detail: "outside extent".into(),
                },
                ZarrErrorKind::OutOfBounds,
            ),
            (
                ZarrError::UnsupportedOperation {
                    detail: "write".into(),
                },
                ZarrErrorKind::Unsupported,
            ),
            (
                ZarrError::Forbidden("s3://blocked/store".into()),
                ZarrErrorKind::Forbidden,
            ),
            (
                ZarrError::UpstreamRefused {
                    key: "s3://private/store".into(),
                    status: 403,
                },
                ZarrErrorKind::Forbidden,
            ),
            (
                ZarrError::UpstreamTimeout {
                    key: "https://ex/c".into(),
                    detail: "5s".into(),
                },
                ZarrErrorKind::Timeout,
            ),
            (
                ZarrError::UpstreamError {
                    key: "https://ex/c".into(),
                    detail: "502".into(),
                },
                ZarrErrorKind::Upstream,
            ),
            (
                ZarrError::CapExceeded {
                    kind: "chunks",
                    computed: 512,
                    cap: 256,
                },
                ZarrErrorKind::LimitExceeded,
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.kind(), expected, "wrong kind for {err:?}");
        }
    }
}
