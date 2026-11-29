//! Transitional server wrapper delegating COG info/validate/TileJSON/WMTS metadata builders
//! to [`cogzilla_tiler::metadata`] (#854).

pub use cogzilla_tiler::metadata::{
    build_map_html, build_wmts_capabilities, build_wmts_capabilities_multi, xml_escape,
};

use cogzilla_io::OpenedCog;

use crate::engine::{EngineError, TileEngine};

pub fn build_cog_info(
    engine: &TileEngine,
    cog: &OpenedCog,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::metadata::build_cog_info(&engine.tiler, cog).map_err(Into::into)
}

pub fn build_cog_info_with_ortho(
    engine: &TileEngine,
    cog: &OpenedCog,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::metadata::build_cog_info_with_ortho(&engine.tiler, cog, ortho)
        .map_err(Into::into)
}

pub fn build_cog_info_geojson(
    engine: &TileEngine,
    cog: &OpenedCog,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::metadata::build_cog_info_geojson(&engine.tiler, cog).map_err(Into::into)
}

pub fn build_cog_info_geojson_with_ortho(
    engine: &TileEngine,
    cog: &OpenedCog,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::metadata::build_cog_info_geojson_with_ortho(&engine.tiler, cog, ortho)
        .map_err(Into::into)
}

pub fn build_cog_validate(
    engine: &TileEngine,
    cog: &OpenedCog,
    url: &str,
    strict: bool,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::metadata::build_cog_validate(&engine.tiler, cog, url, strict)
        .map_err(Into::into)
}

pub fn build_tilejson(
    engine: &TileEngine,
    cog: &OpenedCog,
    host: &str,
    tms: &str,
    raw_query: &str,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::metadata::build_tilejson(&engine.tiler, cog, host, tms, raw_query)
        .map_err(Into::into)
}

pub fn build_tilejson_with_ortho(
    engine: &TileEngine,
    cog: &OpenedCog,
    host: &str,
    tms: &str,
    raw_query: &str,
    ortho: &cogzilla_tiler::ortho::OrthoOptions,
) -> Result<serde_json::Value, EngineError> {
    cogzilla_tiler::metadata::build_tilejson_with_ortho(
        &engine.tiler,
        cog,
        host,
        tms,
        raw_query,
        ortho,
    )
    .map_err(Into::into)
}
