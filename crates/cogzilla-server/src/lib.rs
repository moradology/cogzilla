#![forbid(unsafe_code)]
#![warn(unreachable_pub)]

//! Thin standalone HTTP/1.1 + HTTP/2 server shell around [`cogzilla_api`].
//!
//! Re-exports the `cogzilla_api` library surface alongside the TCP listener helpers
//! (`serve`, `serve_listener`, `serve_listener_with_shutdown`) so existing integration
//! tests and benchmarks continue to work unchanged.
//!
//! # Example
//!
//! ```no_run
//! use std::sync::Arc;
//! use cogzilla_server::{TileEngine, serve_listener_with_shutdown};
//! use tokio::net::TcpListener;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));
//! let listener = TcpListener::bind("127.0.0.1:0").await?;
//! let shutdown = async { let _ = tokio::signal::ctrl_c().await; };
//! serve_listener_with_shutdown(engine, listener, shutdown).await?;
//! # Ok(())
//! # }
//! ```

pub mod http_server;

pub use cogzilla_api::{
    AimdLimiter, AimdPermit, AimdSnapshot, BakeRequest, RenderStyle, CachedTile, CatalogQuery, CatalogScene,
    CliOverrides, Config, ConfigSource, ConfigWarning, EngineBootConfig, TilerError, EngineStats,
    InMemoryCatalog, MosaicJsonCatalog, SceneCatalog, SceneEntry, TileCache, TileEngine,
    TileRequest, aimd, api, bake_cog_pmtiles, boot_engine, config, engine, handle_bytes_request, handle_request,
    is_binary_content_type, load_catalog_json_file, load_catalog_json_str, openapi, stac, stats,
    tile_cache, tile_to_quadkey, wgs84_bbox_to_3857,
};
pub use http_server::{serve, serve_listener, serve_listener_with_shutdown};

pub mod http {
    pub use cogzilla_api::http::*;
    pub use crate::http_server::{serve, serve_listener, serve_listener_with_shutdown};
}

#[cfg(test)]
mod tests;
