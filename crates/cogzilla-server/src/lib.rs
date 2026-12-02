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
    AimdLimiter, AimdPermit, AimdSnapshot, BandRequest, CachedTile, CatalogQuery, CatalogScene,
    CliOverrides, Config, ConfigSource, ConfigWarning, EngineBootConfig, EngineError, EngineStats,
    InMemoryCatalog, MosaicJsonCatalog, SceneCatalog, SceneEntry, TileCache, TileEngine,
    TileRequest, aimd, api, boot_engine, config, engine, handle_bytes_request, handle_request,
    is_binary_content_type, load_catalog_json_file, load_catalog_json_str, openapi, stac, stats,
    tile_cache, tile_to_quadkey, wgs84_bbox_to_3857,
};
pub use http_server::{serve, serve_listener, serve_listener_with_shutdown};

pub mod http {
    pub use cogzilla_api::http::*;
    pub use crate::http_server::{serve, serve_listener, serve_listener_with_shutdown};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reexports_expose_core_types_and_helpers() {
        let engine = TileEngine::new(4 * 1024 * 1024);
        assert_eq!(engine.stats.tiles_served.load(std::sync::atomic::Ordering::Relaxed), 0);

        let overrides = CliOverrides::default();
        let (cfg, warnings) = Config::from_lookup(&|_| None);
        assert!(warnings.is_empty());
        let effective = cfg.with_cli_overrides(&overrides);
        assert_eq!(effective.cache_mb, config::DEFAULT_CACHE_MB);

        assert_eq!(tile_to_quadkey(1, 0, 0), "0");
        assert!(is_binary_content_type("image/png"));
        assert!(!is_binary_content_type("application/json"));

        // Verify both top-level and `http::` re-export paths resolve to the same helpers.
        let _fn_top: fn(std::sync::Arc<TileEngine>, std::net::SocketAddr) -> _ = serve;
        let _fn_http: fn(std::sync::Arc<TileEngine>, std::net::SocketAddr) -> _ = http::serve;
    }
}
