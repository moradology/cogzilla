//! Re-export shim for the canonical algorithm registry and DEM decision table extracted to
//! [`cogzilla_tiler::algorithms`] (#854, #848).

pub use cogzilla_tiler::algorithms::{
    ALGORITHMS, AlgorithmDef, AlgorithmId, AlgorithmKind, DemDefaults, DemParams, OutputDtype,
    ParamDef, ParamKind, SUPPORTED_ALGORITHMS, dem_defaults, is_supported_algorithm,
    list_algorithms_json, lookup_algorithm, resolve_dem_algorithm, resolve_dem_spec,
    supported_algorithms_display,
};

use serde_json::Value;

use crate::engine::EngineError;

/// Return TiTiler-compatible metadata for a single algorithm, converting [`cogzilla_tiler::TilerError`]
/// into [`EngineError`].
pub fn get_algorithm_json(id: &str) -> Result<Value, EngineError> {
    cogzilla_tiler::algorithms::get_algorithm_json(id).map_err(Into::into)
}
