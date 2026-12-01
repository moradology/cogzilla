//! TiTiler-pgSTAC HTTP compatibility helpers (query parsing, validation, and JSON/XML shaping).
//!
//! Pure HTTP query parameter parsing/validation and TiTiler JSON/WMTS response shaping,
//! plus thin mosaic orchestration helpers that call into [`cogzilla_pgstac::PgStac`].

pub mod item_meta;
pub mod mosaic_meta;
pub mod query_params;
pub mod search_meta;
