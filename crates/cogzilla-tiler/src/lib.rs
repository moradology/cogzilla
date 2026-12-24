//! `cogzilla-tiler`: core dataset reading, rendering, orthorectification, vector extraction,
//! zonal statistics, and optional GPU acceleration for Cogzilla.
//!
//! # Architecture
//!
//! All dataset readers implement the zero-vtable RPITIT [`DatasetReader`] trait with dual
//! zero-compromise execution paths:
//! 1. [`DatasetReader::read`] -> contiguous typed `(C, H, W)` [`RasterBuffer`] + validity [`RasterMask`]
//! 2. [`DatasetReader::render`] -> zero-decode JPEG/WebP passthrough + fused SIMD/GPU tile render
//!
//! Available [`DatasetReader`] implementations:
//! - [`CogReader`] — single Cloud Optimized GeoTIFF
//! - [`MultiCogReader`] — co-registered multi-asset COGs (`[B4, B3, B2]`, `[VV, VH]`)
//! - `ZarrReader` *(requires `zarr`)* — Zarr v2/v3 multidimensional arrays and spatiotemporal cubes
//! - `StacReader` & `StacMultiEpochReader` *(requires `stac`)* — STAC items with mixed COG/Zarr assets & band math
//! - `MosaicReader` & `MosaicDiffReader` *(requires `mosaic`)* — catalog-backed streaming scene mosaics
//!
//! Offline example: [`read_and_render_cog`](https://github.com/moradology/cogzilla/blob/main/crates/cogzilla-tiler/examples/read_and_render_cog.rs).
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Open and read a single COG | [`CogReader`], [`DatasetReader::read`], [`ReadOpts`], [`RasterBuffer`] |
//! | Inspect COG metadata & structural validity | [`metadata`], [`metadata::build_cog_info_with_ortho`], [`metadata::build_cog_validate`] |
//! | Render a styled PNG/WebP/JPEG/NPY tile | [`plan`], [`DatasetReader::render`], [`RenderPlan`], [`RenderStyle`], [`EncodedOutput`] |
//! | Render XYZ tiles from an opened COG | [`cog`], [`TileRequest`], [`RenderStyle`], [`TilerContext::render_tile_with_ortho`] |
//! | Encode RGBA, 16-bit PNG, NumPy `.npy` & GeoTIFF buffers | [`encode`], [`encode::encode_rgba_output`], [`encode::png_of_16_bits`] |
//! | Paint rescaled pixel selections with colormaps & color formulas | [`style`], [`style::Paint`], [`style::rescale_byte`], [`style::formula_levels`] |
//! | Estimate & cache overview-backed percentile rescale bounds | [`auto_rescale`], [`AutoRescaleCache`], [`auto_rescale::range_from_sketch`], [`auto_rescale::quantile_from_sorted`] |
//! | Retype float32 NPY/GeoTIFF arrays & inspect band stacks | [`output`], [`output::array_in_its_type`], [`output::data_band_count`], [`output::target_grid_cog`] |
//! | Render arbitrary-CRS bboxes, previews & exact f64 arrays | [`bbox`], [`BboxRenderRequest`], [`bbox::render_bbox_with_request`] |
//! | Sample a point value or band profile | [`DatasetReader::point`], [`PointOpts`], [`PointResult`], [`point_batch`] |
//! | Discretize geodesic & native raster profiles | [`profile`], [`profile::ProfileParams`], [`profile::discretize_geodesic_profile`] |
//! | Batch point/profile sampling & COG STAC/DEM analytics | [`analytics`], [`analytics::sample_cog_matrix`], [`analytics::apply_batch_expression`], `analytics::build_cog_stac_item` |
//! | Read a multi-asset COG stack (RGB / SAR) | [`multi_cog`], [`MultiCogReader`], [`BandSelection`], [`cogs_share_base_grid`], [`validate_multi_cog_grid`] |
//! | Read a Zarr v2/v3 spatiotemporal cube | `zarr`, `ZarrReader`, `ZarrOpenOpts`, `ZarrBandSelection` *(requires `zarr`)* |
//! | Read a STAC item or multi-epoch stack | `stac`, `StacReader`, `StacMultiEpochReader`, `StacItem` *(requires `stac`)* |
//! | Stream and composite a scene mosaic | `mosaic`, `MosaicReader`, `MosaicDiffReader`, `MosaicQuery` *(requires `mosaic`)*, [`Selection`] |
//! | Compute band statistics (CPU/GPU) & histograms | `band_stats`, `band_stats::compute_f32_band_stats_with_context`, `compute_f32_band_stats` |
//! | Compute COG & polygon-masked statistics | `statistics`, `statistics::compute_statistics_with_options`, `statistics::compute_statistics_with_options_and_ortho` |
//! | Compute dataset & polygon zonal statistics | `zonal_ext`, `compute_dataset_zone_stats` *(requires `zones`)*, `compute_dataset_polygon_stats`, `burn_zones_to_geobox` |
//! | Burn polygons, lines & points onto a pixel grid with sub-cell coverage | `zonal_grid`, `zonal_grid::GridShape`, `zonal_grid::shape_cover_counts` |
//! | Configure stores, caches, and runtime context | [`TilerContext`], `CogStore` *(requires `native-io`)*, [`ByteStore`], [`GpuBackend`] |
//! | Open and render raster/terrain PMTiles archives | `pmtiles` *(requires `pmtiles`)* |
//! | Query supported raster/DEM algorithms & params | [`algorithms`], [`algorithm_math`], [`ALGORITHMS`], [`AlgorithmId`], [`array_type`] |
//! | CRS/bbox reprojection & tile intersection | [`geo`] |
//! | Orthorectify RPC scenes & extract vectors | [`ortho`], [`OrthoOptions`], `vector`, `contours`, `ContourExtractSpec`, `ContourGrid` |
//!
//! # Feature Flags
//!
//! - `default` = `["native", "zarr", "pmtiles", "stac", "mosaic", "zones", "zonal", "parquet", "vector", "expr-vm", "writer", "jxl-encode"]`
//! - `native` = `["native-io", "c-codecs", "mozjpeg", "full-codecs", "vector", "expr-vm", "writer"]`
//! - `native-io` — Tokio/DashMap async I/O and concurrent caches (disable for `wasm32`)
//! - `full-codecs` — all pure-Rust codecs across `cogzilla-codec`, `cogzilla-tiff`, `cogzilla-kernel`, `cogzilla-zarr`, and `parqour`
//! - `c-codecs` / `mozjpeg` — C-accelerated codecs and MozJPEG SIMD encoder (requires a C compiler, with optional `nasm` for x86/x86_64 SIMD)
//! - `zonal` enables polygon masks, dataset statistics, and zonal reducers. `zones` adds catalog-backed zone sources.
//! - Format features: `zarr`, `pmtiles`, `stac`, `mosaic`, `parquet`
//! - `gpu` *(opt-in)* — optional wgpu/Metal/Vulkan compute acceleration via [`GpuBackend`]
//!
//! ## Default vs. Slim Downstream Configurations
//!
//! Default (full native stack with C codecs and all format readers):
//!
//! ```toml
//! [dependencies]
//! cogzilla-tiler = "0.18"
//! ```
//!
//! Slim native COG-only build (Tokio/HTTP/local I/O, no C codecs, no Zarr/PMTiles/STAC/mosaic/GPU):
//!
//! ```toml
//! [dependencies]
//! cogzilla-tiler = { version = "0.18", default-features = false, features = ["native-io", "full-codecs"] }
//! ```
//!
//! Minimal pure-Rust / `wasm32`-compatible core (no Tokio, no C codecs, no optional format crates):
//!
//! ```toml
//! [dependencies]
//! cogzilla-tiler = { version = "0.18", default-features = false }
//! ```
//!
//! ## Runtime
//!
//! On native targets with `native-io` enabled, `cogzilla-tiler` expects a Tokio runtime with the
//! `rt-multi-thread`, `time`, and `net` features enabled (for example `#[tokio::main]` or
//! `tokio::runtime::Builder::new_multi_thread().enable_all()`). Heavy CPU work in
//! `TilerContext::run_heavy_cpu` offloads via `tokio::task::block_in_place` on multi-threaded
//! worker threads and safely falls back to inline execution inside a `tokio::task::LocalSet`
//! or current-thread runtime.
//!
//! For `wasm32` builds, disable default features (`default-features = false`) to omit native
//! Tokio I/O, C codecs, and native GPU backends.
//!
//! If your store attaches a `cogzilla_io::DiskBlockCache`, call `DiskBlockCache::flush()` on
//! shutdown to drain queued background writes to disk before exiting.
//!
//! # Quick Start
//!
//! ```no_run
//! # #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
//! # async fn demo() -> Result<(), cogzilla_tiler::TilerError> {
//! use std::sync::Arc;
//! use cogzilla_tiler::{
//!     CogReader, CogStore, CrsModel, DatasetReader, GeoBox, ReadOpts, RenderPlan, TilerContext,
//! };
//!
//! let store = CogStore::new(64 * 1024 * 1024);
//! let ctx = Arc::new(TilerContext::new(store, 0));
//! let reader = CogReader::open(ctx, "https://example.com/scene.tif").await?;
//! let info = reader.try_info()?;
//! let geobox = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::WGS84, 256, 256).unwrap();
//! let buf = reader.read(&geobox, &ReadOpts::default()).await?;
//! println!("read {} bands ({}x{})", buf.bands(), buf.width(), buf.height());
//! let tile = reader.render(&geobox, &RenderPlan::default()).await?;
//! println!("rendered {} bytes ({})", tile.bytes.len(), tile.content_type);
//! # Ok(())
//! # }
//! ```
//!
//! See the runnable examples in `crates/cogzilla-tiler/examples/` (`cog_reader`, `zarr_reader`,
//! `stac_reader`, and `mosaic_reader`).

#![forbid(unsafe_code)]
#![recursion_limit = "256"] // Native reader futures exceed the default layout-query depth.
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

// Purely internal modules (never exposed outside `cogzilla-tiler`).
pub(crate) mod block_store;
pub(crate) mod buffer;
pub(crate) mod cog_reader;
pub(crate) mod context;
pub(crate) mod engine_stats;
pub(crate) mod error;
pub(crate) mod exact_f64;
#[cfg(feature = "expr-vm")]
mod expr_program;
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[path = "gpu_backend/mod.rs"]
pub(crate) mod gpu_impl;
#[cfg(not(all(feature = "gpu", not(target_arch = "wasm32"))))]
#[path = "gpu_stub.rs"]
pub(crate) mod gpu_impl;
#[path = "gpu_backend/types.rs"]
pub(crate) mod gpu_types;
#[cfg(feature = "zonal")]
pub(crate) mod gpu_zonal;
pub(crate) mod options;
pub(crate) mod reader;
pub(crate) mod shims;
#[cfg(feature = "vector")]
pub mod vector_grid;
pub(crate) mod work;
#[cfg(feature = "zonal")]
pub(crate) mod zonal_native;

// Public domain modules.
pub mod algorithm_math;
pub mod algorithms;
pub mod analytics;
pub mod array_type;
pub mod auto_rescale;
#[cfg(feature = "zonal")]
pub mod band_stats;
#[cfg(feature = "zonal")]
pub use band_stats::CoverageModel;
pub mod bbox;
pub mod cog;
#[cfg(feature = "vector")]
pub mod contours;
pub mod custom;
pub mod dispatch;
pub mod encode;
pub mod geo;
pub mod metadata;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub mod metatile;
#[cfg(feature = "mosaic")]
pub mod mosaic;
pub mod multi_cog;
pub mod ortho;
pub mod output;
pub mod params;
pub use params::{
    BandIndex, HalfPixels, HistogramBins, MAX_BIDX_BANDS, MaxSize, TileBuffer, Zoom,
    validate_bidx_selection,
};
pub mod plan;
#[cfg(feature = "pmtiles")]
pub mod pmtiles;
pub mod point_batch;
#[cfg(feature = "polygon-stats")]
pub mod polygon_stats;
pub mod profile;
pub mod shift_grid;
#[cfg(feature = "stac")]
pub mod stac;
#[cfg(feature = "zonal")]
pub mod statistics;
pub mod style;
#[cfg(feature = "vector")]
pub mod terrain;
#[cfg(feature = "vector")]
pub mod vector;
pub mod vertical;
#[cfg(feature = "zarr")]
pub mod zarr;
#[cfg(feature = "zonal")]
pub mod zonal_ext;
#[cfg(feature = "zonal")]
pub mod zonal_grid;

// Server-bridge module: hidden from public docs.
#[cfg(all(feature = "mosaic", feature = "zonal"))]
#[doc(hidden)]
pub mod pgstac_ops;

/// Unified GPU backend module re-exporting `GpuBackend` (hardware or CPU stub) plus
/// GPU-accelerated weighted polygon zonal stats helpers for `#855` & `#856`.
#[doc(hidden)]
pub mod gpu {
    pub use crate::gpu_impl::*;
    #[cfg(feature = "zonal")]
    pub use crate::gpu_zonal::{
        GpuWeightedExprParams, try_gpu_weighted_polygon_bands, try_gpu_weighted_polygon_exprs,
    };
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    pub use cogzilla_gpu::{
        COALESCER_BATCH_SIZE_BOUNDS, COALESCER_QUEUE_WAIT_US_BOUNDS, COALESCER_READBACK_US_BOUNDS,
        CoalescerRejectionReason, CoalescerTelemetrySnapshot, GPU_POLICY_ENV, PolicyOverride,
        ReadbackFailureReason, StagingEvent,
    };
}

// Without zonal support render requests can only carry an absent polygon mask.
#[cfg(not(feature = "zonal"))]
pub(crate) type PolygonMask = std::convert::Infallible;

pub use bytes::Bytes;
pub use serde_json::Value as JsonValue;

// Core vocabulary re-exports so embedders depending only on `cogzilla-tiler` can open a store,
// construct a `GeoBox` and `RenderPlan`, and render/read/point/stats without extra crates.
pub use crate::shims::{ExprProgram, GeoTiffWriteOptions};
#[cfg(feature = "vector")]
pub use crate::vector_grid::ContourGrid;
#[cfg(all(feature = "browser-parquet", target_arch = "wasm32"))]
pub use cogzilla_catalog::GeoparquetCatalog;
#[cfg(all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32")))]
pub use cogzilla_catalog::load_catalog_json_file;
#[cfg(feature = "mosaic")]
pub use cogzilla_catalog::{
    CatalogError, CatalogLookup, CatalogQuery, CatalogScene, DatetimeRange, InMemoryCatalog,
    MosaicJsonCatalog, SampleGrid, SceneCatalog, SceneEntry, SceneUris, cql2,
    load_catalog_json_str, load_catalog_json_str_for_uri, tile_to_quadkey, wgs84_bbox_to_3857,
};
#[cfg(all(
    feature = "mosaic",
    feature = "parquet",
    feature = "native-io",
    not(target_arch = "wasm32")
))]
pub use cogzilla_catalog::{
    GeoparquetCatalog, GeoparquetOptions, SceneExtent, decoded_column_to_row_values_with_dt,
    geoparquet::normalize_query_bbox, is_geoparquet_catalog_uri, is_geoparquet_path,
    query_geoparquet_extents,
};
#[cfg(all(feature = "mosaic", feature = "parquet"))]
pub use cogzilla_catalog::{wkb, wkb_envelope};
pub use cogzilla_codec::{
    CodecError, compress_brotli, compress_gzip, decode_png_rgba, decompress_gzip_limited,
};
#[cfg(target_arch = "wasm32")]
pub use cogzilla_io::byte_store::{BrowserResponseHeaders, ignored_range_200_cap};
pub use cogzilla_io::env_parse::{env_truthy, parse_bool_str};
#[doc(hidden)]
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use cogzilla_io::internal::find_forbidden_source;
#[doc(hidden)]
pub use cogzilla_io::internal::{
    coalesce_ranges, parse_content_range_total_str, validate_content_range_headers,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use cogzilla_io::store::{RANGE_GAP_KB_ENV, range_gap_threshold_bytes_from_lookup};
pub use cogzilla_io::{
    ByteBudget, ByteRange, ByteStore, CoalescedSpan, CoarseBlockSample, ConditionalBytes,
    EofOutcome, INITIAL_HEADER_FETCH_BYTES, IoError, MaybeSend, MemoryByteStore, OpenedCog,
    PinPolicy, PublishHistory, RangeResponse, RawBlockCache, ReadDecision, ReadShape, ReadSpec,
    RemoteValidator, SingleflightBlockCache, SingleflightLruCache, SourceEpochGate,
    SourceFetchHandle, SpanExtent, SpanPhase, SpanProtocol, TileByteReq, check_bytes_capped,
    classify_read, open_cog_from_header, open_cog_with_store, redact_http_url, redact_urls_in_text,
    resolve_span_extent, slice_bytes_range, slice_bytes_suffix,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use cogzilla_io::{CogSource, CogStore, DiskBlockCache};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use cogzilla_io::{
    CogSourceVersion, EvictTarget, InvalidationDelta, SampledCandidates, StampedMapEvictTarget,
    SyncMap, UPSTREAM_PERMIT_WAIT_US_BOUNDS, UpstreamPermitTimeoutPhase, UpstreamPermitWaitOutcome,
    UpstreamWaitObserver, UpstreamWaitTracker, UriFreshness, check_uri_allowed,
    current_upstream_wait_tracker, is_remote_uri, maybe_scope_upstream_wait, scope_upstream_wait,
    strip_file_uri_prefix, track_upstream_wait,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use cogzilla_io::{
    DEFAULT_SERVER_COALESCE_MAX_MS, DEFAULT_SERVER_COALESCE_MS, MAX_COALESCE_MAX_MS,
    MAX_COALESCE_MS, RANGE_COALESCE_MAX_MS_ENV, RANGE_COALESCE_MS_ENV,
};
#[cfg(target_arch = "wasm32")]
pub use cogzilla_io::{FetchByteStore, WebResponseStreamReader};
pub use cogzilla_io::{PinnedTailReader, ReadBudget};
pub use cogzilla_kernel::colormap_catalog::COLORMAP_CATALOG_NAMES;
pub use cogzilla_kernel::pixel_selection::{PixelSelectionError, Selected, Selection};
#[cfg(feature = "expr-vm")]
pub use cogzilla_kernel::point_expr::NumexprProgram as PointExprProgram;
pub use cogzilla_kernel::{
    ColorFormula, Colormap2dName, ColormapName, ColormapSpace, CustomColormap,
    CustomColormapLookup, DEFAULT_WIND_PNG_RANGE, DemAlgorithm, GLYPH_SPACING_RANGE, GlyphKind,
    GlyphStyle, GlyphVector, JxlIntent, LuptonParams, OutputFormat, PansharpenParams, ResampleMode,
    SpectralExpr, SpeedUnits, UvFrame, VectorAlgorithm, compute_kinematics, pack_wind_png_rgba,
    render_legend_png, render_wind_glyphs, rotate_uv_grid_to_earth,
    rotate_uv_grid_to_earth_sin_cos,
};
pub use cogzilla_kernel::{
    empty_terrain_tile_bytes, empty_tile_bytes, encode_npy_typed_f64, wrap_raw_f32_as_npy_with_mask,
};

/// Whether this build encodes JPEG-XL (`jxl-encode` feature on a non-`wasm32` target).
pub const JXL_ENCODE_ENABLED: bool = cfg!(all(feature = "jxl-encode", not(target_arch = "wasm32")));
pub use crate::vertical::VerticalDatum;
#[cfg(feature = "zones")]
pub use cogzilla_catalog::zones;
#[cfg(feature = "zones")]
pub use cogzilla_catalog::zones_parquet::wkb_to_zone_geometry;
pub use cogzilla_proj::lonlat_deg_to_mercator;
pub use cogzilla_proj::{
    Bounds, mercator_to_lonlat_deg, normalize_geographic_lon, tile_bounds_3857,
};
pub use cogzilla_proj::{CrsError, CrsModel, LonSpan, TileCoord, WEB_MERCATOR_MAX_LAT};
pub use cogzilla_raster::Crs;
pub use cogzilla_raster::geojson::{info_feature, wgs84_bbox_geometry};
pub use cogzilla_raster::{
    Affine2D, AlignedF32Slab, ComplexMode, CurvatureKind, DecodeMask, DecodedTile, OpennessKind,
    PansharpenMethod, ParseEnumError, SampleType, SpeckleAlgorithm, TemporalOp, bboxes_intersect,
    datetime, ffi_abi, hash,
};
pub use cogzilla_raster::{TerrainOverflow, TerrainRgbSpec, TerrainRounding, TerrariumSpec};
pub use cogzilla_rt::work::CancelTrigger;
pub use cogzilla_rt::{
    WorkingMemoryBudget, WorkingMemoryLease, WorkingMemorySite, telemetry, text,
};
#[cfg(feature = "writer")]
pub use cogzilla_tiff::geotiff;
pub use cogzilla_tiff::{Compression, IfdMeta, Predictor, RpcCoeffs, TiffError};
pub use cogzilla_tms::{
    ALL_TMS, GeoBox, ResolvedMatrix, TileMatrixDef, TmsDef, TmsError, auto_utm_epsg,
    get_tms_def_json, lookup_tms, lookup_tms_or_err,
};
#[cfg(all(feature = "zarr", feature = "native-io", not(target_arch = "wasm32")))]
pub use cogzilla_zarr::FsStore;
#[cfg(feature = "zarr")]
pub use cogzilla_zarr::{
    ArrangedDims, ArrayMeta, CfTimeUnits, CoordValues, GroupView, IcechunkRef, OpenMode,
    SelectedVariable, ShardIndexTail, TemporalParams, TemporalSlice, VirtualChunkResolver,
    ZARR_MAX_CHUNKS_PER_REQUEST_ENV, ZARR_MAX_COORD_BYTES_ENV, ZARR_MAX_DECODED_WINDOW_BYTES_ENV,
    ZARR_MAX_TIMESERIES_CHUNKS_ENV, ZarrCaps, ZarrError, ZarrErrorKind, ZarrGeo, ZarrHierarchy,
    ZarrNode, ZarrStore, check_vector_pair, parse_sel_params, read_coord_1d_values,
    resolve_sel_indices_values, select_variable,
};
#[cfg(feature = "zonal")]
pub use cogzilla_zonal::{
    BurnMerge, BurnMode, BurnModeKind, BurnedLabels, COV_EPS, MAX_POLYGON_VERTICES, PolygonMask,
    SCALAR_STAT_NAMES, StatsOptions, ZonalError, ZonalErrorExt, burn_zones_to_grid,
    compute_f32_band_stats, extract_geojson_crs, percentile_key, quantile_linear_type7_f32,
    zone_value_to_json,
};

pub use crate::algorithms::{
    ALGORITHMS, AlgorithmDef, AlgorithmId, AlgorithmKind, DemDefaults, DemParams, OutputDtype,
    ParamDef, ParamDefault, ParamKind, SUPPORTED_ALGORITHMS, dem_defaults, get_algorithm_json,
    is_supported_algorithm, lookup_algorithm, resolve_dem_algorithm, resolve_dem_spec,
    vector_field_algorithm,
};
pub use crate::auto_rescale::AutoRescaleCache;
pub use crate::bbox::BboxRenderRequest;
pub use crate::block_store::{ByteStoreBlockAdapter, CogBlockStore};
pub use crate::buffer::{
    BandBuffer, BandMeta, BandSlice, RasterBuffer, RasterMask, RasterPlanes, RasterStorage,
};
pub use crate::cog::TileRequest;
pub use crate::cog_reader::CogReader;
#[cfg(feature = "writer")]
pub use crate::cog_reader::{NativeCrop, geotiff_mask_placement};
#[cfg(any(feature = "stac", feature = "mosaic"))]
pub use crate::context::{BoundedValidatedCache, CatalogCaches};
pub use crate::context::{
    TilerCacheStats, TilerContext, WORKING_MEM_RESERVE_THRESHOLD, attach_lease_to_bytes,
};
pub use crate::custom::{
    CustomAlgorithm, CustomAlgorithmInvocation, DynDatasetReader, ErasedDatasetReader,
    TilerBoxFuture,
};
pub use crate::dispatch::{ExecutionReceipt, GpuDecision, MosaicReceiptSummary, PathChoice};
pub use crate::encode::{
    encode_f32_plane_png, encode_f32_plane_rgba, encode_npy_f32_planes, encode_rgba_output,
    raster_content_type,
};
pub use crate::engine_stats::EngineStats;
pub use crate::error::{ErrorKind, TilerError, asset_fetch_error, tolerate_asset_failure};
pub use crate::gpu_impl::{GpuBackend, GpuSlot};
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub use crate::gpu_impl::{GpuFallbackReason, GpuFallbackSnapshot, GpuPolicyDeclineReason};
#[cfg(feature = "mosaic")]
pub use crate::mosaic::reader::{MosaicAssetPoint, MosaicRenderReport};
#[cfg(all(
    feature = "mosaic",
    feature = "native-io",
    not(target_arch = "wasm32"),
    feature = "parquet"
))]
pub use crate::mosaic::{BoundedGeoparquetCache, MAX_GEOPARQUET_CACHE_ENTRIES};
#[cfg(feature = "mosaic")]
pub use crate::mosaic::{
    FoldGpuExt, MOSAIC_SCENES_AHEAD, MosaicDiffReader, MosaicQuery, MosaicReader, MosaicWindowSpec,
};
pub use crate::multi_cog::{MultiCogReader, cogs_share_base_grid, validate_multi_cog_grid};
pub use crate::options::{
    CANONICAL_OPTION_NAMES, CanonicalOptionSpec, DEFAULT_COLORMAP, DEFAULT_EXPR_RESCALE,
    DEFAULT_JPEG_QUALITY, DEFAULT_RESAMPLE_MODE, DEFAULT_RGB_RESCALE, DEFAULT_SAR_RGB_RESCALE,
    DEFAULT_SINGLE_BAND_RESCALE, DEFAULT_WEBP_QUALITY, RenderOptions, parse_colormap,
    parse_output_format, parse_output_format_with_quality, parse_resample_mode,
    parse_speckle_algorithm,
};
pub use crate::ortho::{OrthoOptions, PrefetchedDem, ResolvedCogRpc};
pub use crate::plan::{
    BandSelection, ContourExtractSpec, DatasetInfo, EncodedOutput, MAX_CONTOUR_LEVELS, PointOpts,
    PointResult, ReadOpts, RenderPath, RenderPlan, RenderStyle, Target, TilerOutputFormat,
    VectorExtractMode,
};
#[cfg(feature = "zonal")]
pub use crate::plan::{DatasetStatistics, DatasetStatsOpts};
pub use crate::reader::{
    Dataset, DatasetReader, DatasetStore, GeoTiffBufferMask, encode_geotiff_from_buffer,
    encode_raster_buffer, render_via_read,
};
#[cfg(feature = "stac")]
pub use crate::stac::assets::{OpenStacAssetsOpts, ResolvedAssets, StacRasterAsset};
#[cfg(feature = "stac")]
pub use crate::stac::multi_asset::render_mixed_raster_bbox_with_ortho;
#[cfg(feature = "stac")]
pub use crate::stac::{
    AssetFormat, AssetSpec, EpochAssetSelection, EpochFootprintMode, MultiEpochPlan, StacAssetMeta,
    StacItem, StacMultiEpochOpenOpts, StacMultiEpochReader, StacReader, StacZarrSlotOpts,
    stac_item_from_json,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub use crate::work::cancellation;
#[doc(hidden)]
pub use crate::work::run_batch_with_busy_fallback;
#[cfg(all(feature = "zarr", feature = "zonal"))]
pub use crate::zarr::TimeseriesZonesOutput;
#[cfg(feature = "zarr")]
pub use crate::zarr::{
    ByteStoreZarrAdapter, OpenedZarrAsset, TemporalPlan, TemporalRasterCube, TimeseriesPointSeries,
    TimeseriesPointsOutput, ZarrAlg, ZarrAssetOpenOpts, ZarrBandSelection, ZarrCacheStats,
    ZarrCaches, ZarrGeoCache, ZarrHierarchyCache, ZarrMetrics, ZarrOpenOpts, ZarrReader,
    ZarrRefCache, ZarrRemoteChunkCache, ZarrRenderOpts, ZarrRenderSpec, ZarrShardIndexCache,
    build_zarr_asset_info_value, clear_zarr_caches, open_zarr_asset,
};
#[cfg(all(feature = "mosaic", feature = "zonal"))]
pub use crate::zonal_ext::{MosaicFoldStatsParams, compute_native_exact_mosaic_fold_stats};
#[cfg(feature = "zonal")]
pub use crate::zonal_ext::{MultiCogExprStatsParams, compute_native_exact_multi_cog_expr_stats};
#[cfg(feature = "zones")]
pub use crate::zonal_ext::{
    ZoneStatsRecord, ZoneStreamOptions, compute_dataset_zone_stats,
    compute_dataset_zone_stats_with_mode, open_zone_stream, parse_crs_identifier,
};
#[cfg(feature = "zonal")]
pub use crate::zonal_ext::{
    burn_zones_to_geobox, compute_dataset_polygon_stats, compute_dataset_polygon_stats_with_mode,
};
pub use cogzilla_io::DEFAULT_RANGE_GAP_KB;
pub use cogzilla_io::{DynByteStore, ErasedByteStore, HeadProbe};
pub use cogzilla_proj::transform_extent_direct;
pub use cogzilla_raster::{ScalarValue, parse_nodata_value};
pub use cogzilla_rt::WorkError;
#[cfg(feature = "zonal")]
pub use reader::render_via_read_with_poly_mask;

pub mod vector_field;

#[cfg(test)]
pub(crate) mod test_support;
