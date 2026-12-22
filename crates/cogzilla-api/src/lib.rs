#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! TiTiler-compatible HTTP API library for Cogzilla.
//!
//! Shared by `cogzilla-server` (standalone HTTP/1.1+HTTP/2 binary), `cogzilla-lambda`
//! (AWS Lambda API Gateway / ALB adapter), and embedders.
//!
//! Offline example: [`embedded_axum`](https://github.com/moradology/cogzilla/blob/main/crates/cogzilla-api/examples/embedded_axum.rs).
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Embed the HTTP API or mount as a `tower` / `axum` service | [`Api`], [`Api::handle`], [`ApiBody`], [`service`] *(enable `tower` for `tower_service::Service`)* |
//! | Boot an engine from env/CLI config and register mosaic catalogs | [`boot_engine`], [`BootError`], [`Config`], [`CliOverrides`], [`EngineBootConfig`], [`config`] |
//! | Configure engine caches, URL policies, and catalog registries | [`TileEngine`], [`EngineStats`], [`TilerError`], [`TileRequest`], [`RenderStyle`], [`engine`] |
//! | Dispatch raw `hyper` or buffered-bytes HTTP requests | [`handle_request`], [`handle_bytes_request`], [`http`] |
//! | Bake a COG into a streaming PMTiles v3 archive | [`bake_cog_pmtiles`], [`BakeRequest`], [`BakeSummary`] |
//! | Cache rendered HTTP tiles with ETag/singleflight deduplication | [`TileCache`], [`CachedTile`], [`is_binary_content_type`], [`tile_cache`] |
//! | Enforce class-aware AIMD HTTP admission control | [`AimdLimiter`], [`AimdPermit`], [`AimdSnapshot`], [`WorkloadClass`], [`aimd`] |
//! | Build OGC/WMTS/WMS, TileJSON, HTML viewer, and OpenAPI documents | [`api`], [`openapi`], [`stats`] |
//! | Load STAC items and resolve COG/Zarr asset specs | [`stac`], [`stac::load_stac_item`], [`stac::StacItem`] |
//! | Parse TiTiler-pgSTAC queries and shape search/mosaic responses | `pgstac_http`, `pgstac_http::query_params`, `pgstac_http::search_meta`, `pgstac_http::mosaic_meta` *(requires `pgstac`)* |
//! | Load and query spatial mosaic JSON catalogs | [`SceneCatalog`], [`MosaicJsonCatalog`], [`InMemoryCatalog`], [`CatalogQuery`], [`load_catalog_json_file`] |
//!
//! # Feature Flags & Downstream Configurations
//!
//! - `default` = `["gpu", "pgstac", "avif-encode", "jxl-encode"]`
//! - `avif-encode` and `jxl-encode` enable AVIF and JPEG XL output.
//! - `gpu` — enables `cogzilla-tiler/gpu` (`wgpu` Metal/Vulkan/DX12 acceleration).
//! - `pgstac` — enables `cogzilla-pgstac` dynamic pgSTAC mosaic endpoints.
//! - `tower` — implements `tower_service::Service<hyper::Request<B>>` for [`Api`]
//!   (compatible with `axum::Router::fallback_service`).
//!
//! Default (GPU, pgSTAC, AVIF and JPEG XL):
//!
//! ```toml
//! [dependencies]
//! cogzilla-api = "0.18"
//! ```
//!
//! Slim downstream build (no GPU, no pgSTAC):
//!
//! ```toml
//! [dependencies]
//! cogzilla-api = { version = "0.18", default-features = false }
//! ```
//!
//! Slim `axum` / `tower` embedder (no GPU, no pgSTAC, with `tower_service::Service`):
//!
//! ```toml
//! [dependencies]
//! cogzilla-api = { version = "0.18", default-features = false, features = ["tower"] }
//! ```
//!
//! Multiple [`Api`] / [`TileEngine`] instances can coexist in the same process with
//! independent per-engine request and administration policies
//! ([`TileEngine::with_admin_token`], [`TileEngine::with_disable_html_ui`],
//! [`TileEngine::with_trust_proxy_headers`], [`TileEngine::with_public_url`]).
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//! use bytes::Bytes;
//! use cogzilla_api::{Api, TileEngine};
//! use http_body_util::Empty;
//!
//! let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
//! let api = Api::new(engine);
//!
//! let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
//! let req = hyper::Request::builder()
//!     .uri("/healthz")
//!     .body(Empty::<Bytes>::new())
//!     .unwrap();
//! let resp = rt.block_on(api.handle(req));
//! assert_eq!(resp.status(), hyper::StatusCode::OK);
//! ```

pub mod aimd;
pub mod api;
pub mod config;
pub mod engine;
pub mod http;
pub mod openapi;
#[cfg(feature = "pgstac")]
pub mod pgstac_http;
pub mod service;
pub mod stac;
pub mod stats;
pub mod tile_cache;

pub use aimd::{AimdLimiter, AimdPermit, AimdSnapshot, WorkloadClass};
pub use config::{CliOverrides, Config, ConfigSource, ConfigWarning};

pub use cogzilla_tiler::TilerError;
pub use cogzilla_tiler::pmtiles::bake::BakeSummary;
pub use cogzilla_tiler::{
    CatalogLookup, CatalogQuery, CatalogScene, CustomAlgorithm, CustomAlgorithmInvocation,
    CustomColormap, CustomColormapLookup, Dataset, DatasetReader, DynByteStore, DynDatasetReader,
    ErasedByteStore, ErasedDatasetReader, InMemoryCatalog, MosaicJsonCatalog, SceneCatalog,
    SceneEntry, SceneUris, load_catalog_json_file, load_catalog_json_str, tile_to_quadkey,
    wgs84_bbox_to_3857,
};
pub use engine::{EngineBootConfig, EngineStats, RenderStyle, TileEngine, TileRequest};
pub use http::{BakeRequest, bake_cog_pmtiles, handle_bytes_request, handle_request};
pub use service::{Api, ApiBody};
pub use tile_cache::{CachedTile, TileCache, is_binary_content_type};

/// Errors returned while booting a [`TileEngine`] from environment or CLI settings.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BootError {
    /// Invalid pgSTAC database configuration or pool initialization failure.
    #[cfg(feature = "pgstac")]
    #[error("Invalid pgSTAC database settings: {0}")]
    PgStac(#[from] cogzilla_pgstac::PgStacError),
    /// Malformed mosaic specification (expected `name=/path/to/catalog.json`).
    #[error("Invalid mosaic spec '{spec}', expected name=/path/to/catalog.json")]
    InvalidMosaicSpec { spec: String },
    /// Failed to load a STAC-GeoParquet mosaic catalog.
    #[error("Failed to load GeoParquet mosaic catalog '{name}' ({path}): {source}")]
    GeoparquetCatalog {
        name: String,
        path: String,
        #[source]
        source: cogzilla_tiler::CatalogError,
    },
    /// Failed to load a JSON spatial mosaic catalog.
    #[error("Failed to load mosaic catalog '{name}' ({path}): {source}")]
    MosaicCatalog {
        name: String,
        path: String,
        #[source]
        source: cogzilla_tiler::CatalogError,
    },
}

fn is_startup_geoparquet_source(path: &str) -> bool {
    if cogzilla_tiler::is_geoparquet_catalog_uri(path) {
        return true;
    }
    if cogzilla_tiler::is_remote_uri(path) {
        return false;
    }
    let local = match cogzilla_tiler::strip_file_uri_prefix(path) {
        Ok(Some(p)) => p,
        Ok(None) => path,
        Err(_) => return false,
    };
    std::path::Path::new(local).is_dir()
}

/// Boot a [`TileEngine`] from `boot_cfg` (or [`Config::global()`] when `None`), attach pgSTAC
/// from environment variables, and register any `name=path` mosaic catalogs (JSON or
/// STAC-GeoParquet) from `mosaic_overrides` when non-empty, or `COGZILLA_MOSAIC` otherwise.
///
/// When `strict` is `true` (CLI server), invalid pgSTAC settings or mosaic specs return `Err`.
/// When `strict` is `false` (Lambda), invalid settings are logged as warnings and skipped.
pub async fn boot_engine(
    boot_cfg: Option<EngineBootConfig>,
    mosaic_overrides: &[String],
    strict: bool,
) -> Result<std::sync::Arc<TileEngine>, BootError> {
    let cfg = Config::global();
    let boot = boot_cfg.unwrap_or_else(|| cfg.engine_boot_config());
    if boot.disk_cache_mb == 0
        && let Some(ref dir) = boot.disk_cache_dir
    {
        tracing::warn!(
            dir = %dir.display(),
            "disk cache directory is set, but disk cache size is 0 MiB; tier-2 disk cache is disabled (set --disk-cache-mb or {} > 0 to enable)",
            config::DISK_CACHE_MB_ENV,
        );
    }
    let engine = TileEngine::boot(boot);

    match engine.attach_pgstac_from_env() {
        Ok(true) => tracing::info!("pgSTAC database configured; serving /searches"),
        Ok(false) => {}
        Err(e) if strict => return Err(e),
        Err(e) => {
            tracing::warn!(error = %e, "invalid pgSTAC database settings; /searches disabled")
        }
    }

    let mosaics = if mosaic_overrides.is_empty() {
        &cfg.mosaics
    } else {
        mosaic_overrides
    };
    for spec in mosaics {
        let Some((name, path)) = spec.split_once('=') else {
            if strict {
                return Err(BootError::InvalidMosaicSpec { spec: spec.clone() });
            }
            tracing::warn!(spec = %spec, "ignoring invalid mosaic spec");
            continue;
        };
        if is_startup_geoparquet_source(path) {
            match engine
                .open_and_register_startup_geoparquet_catalog(
                    name,
                    path.to_string(),
                    cogzilla_tiler::GeoparquetOptions::default(),
                )
                .await
            {
                Ok(cat) => {
                    let scenes = cat.len();
                    tracing::info!(
                        mosaic = name,
                        scenes,
                        "registered STAC-GeoParquet mosaic catalog"
                    );
                }
                Err(e) if strict => {
                    return Err(BootError::GeoparquetCatalog {
                        name: name.to_string(),
                        path: path.to_string(),
                        source: e,
                    });
                }
                Err(e) => {
                    tracing::warn!(mosaic = name, path, error = %e, "failed to load GeoParquet mosaic catalog");
                }
            }
        } else {
            match engine
                .register_startup_json_catalog(name, path.to_string())
                .await
            {
                Ok(cat) => {
                    let scenes = cat.len();
                    tracing::info!(mosaic = name, scenes, "registered spatial mosaic catalog");
                }
                Err(e) if strict => {
                    return Err(BootError::MosaicCatalog {
                        name: name.to_string(),
                        path: path.to_string(),
                        source: e,
                    });
                }
                Err(e) => {
                    tracing::warn!(mosaic = name, path, error = %e, "failed to load mosaic catalog");
                }
            }
        }
    }

    Ok(engine)
}

#[cfg(test)]
mod tests;
