#![forbid(unsafe_code)]

pub mod aimd;
pub mod config;
pub mod engine;
pub mod http;
pub mod openapi;
pub mod stac;
pub mod tile_cache;
pub mod stats;

pub use aimd::{AimdLimiter, AimdPermit, AimdSnapshot};
pub use config::{Config, ConfigWarning};

pub use cogzilla_catalog::catalog::{
    CatalogQuery, CatalogScene, InMemoryCatalog, MosaicJsonCatalog, SceneCatalog, SceneEntry,
    load_catalog_json_file, load_catalog_json_str, tile_to_quadkey, wgs84_bbox_to_3857,
};
pub use engine::{
    BandRequest, EngineBootConfig, EngineError, EngineStats, TileEngine, TileRequest,
};
pub use http::{handle_bytes_request, handle_request, serve, serve_listener};
pub use tile_cache::{CachedTile, TileCache, is_binary_content_type};

/// Boot a [`TileEngine`] from `boot_cfg` (or [`Config::global()`] when `None`), attach pgSTAC
/// from environment variables, and register any `name=path` mosaic catalogs (JSON or
/// STAC-GeoParquet) from `COGZILLA_MOSAIC` plus `extra_mosaics`.
///
/// When `strict` is `true` (CLI server), invalid pgSTAC settings or mosaic specs return `Err`.
/// When `strict` is `false` (Lambda), invalid settings are logged as warnings and skipped.
pub async fn boot_engine(
    boot_cfg: Option<EngineBootConfig>,
    extra_mosaics: &[String],
    strict: bool,
) -> Result<std::sync::Arc<TileEngine>, String> {
    let cfg = Config::global();
    let engine = TileEngine::boot(boot_cfg.unwrap_or_else(|| cfg.engine_boot_config()));

    match engine.attach_pgstac_from_env() {
        Ok(true) => tracing::info!("pgSTAC database configured; serving /searches"),
        Ok(false) => {}
        Err(e) if strict => return Err(format!("Invalid pgSTAC database settings: {e}")),
        Err(e) => tracing::warn!(error = %e, "invalid pgSTAC database settings; /searches disabled"),
    }

    for spec in cfg.mosaics.iter().chain(extra_mosaics.iter()) {
        let Some((name, path)) = spec.split_once('=') else {
            if strict {
                return Err(format!("Invalid --mosaic '{spec}', expected name=/path/to/catalog.json"));
            }
            tracing::warn!(spec = %spec, "ignoring invalid mosaic spec");
            continue;
        };
        if cogzilla_catalog::geoparquet::is_geoparquet_path(path) {
            match cogzilla_catalog::geoparquet::GeoparquetCatalog::open(
                std::sync::Arc::clone(&engine.store),
                path,
                cogzilla_catalog::geoparquet::GeoparquetOptions::default(),
            )
            .await
            {
                Ok(cat) => {
                    let scenes = cat.len();
                    engine.register_catalog(name, cat);
                    tracing::info!(mosaic = name, scenes, "registered STAC-GeoParquet mosaic catalog");
                }
                Err(e) if strict => {
                    return Err(format!("Failed to load GeoParquet mosaic catalog '{name}' ({path}): {e}"));
                }
                Err(e) => {
                    tracing::warn!(mosaic = name, path, error = %e, "failed to load GeoParquet mosaic catalog");
                }
            }
        } else {
            match load_catalog_json_file(path) {
                Ok(cat) => {
                    let scenes = cat.len();
                    engine.register_catalog(name, cat);
                    tracing::info!(mosaic = name, scenes, "registered spatial mosaic catalog");
                }
                Err(e) if strict => {
                    return Err(format!("Failed to load mosaic catalog '{name}' ({path}): {e}"));
                }
                Err(e) => {
                    tracing::warn!(mosaic = name, path, error = %e, "failed to load mosaic catalog");
                }
            }
        }
    }

    Ok(engine)
}
