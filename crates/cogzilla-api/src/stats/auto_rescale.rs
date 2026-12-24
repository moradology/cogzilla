//! Thin HTTP query adapter for overview-backed quantile `rescale=auto` / `rescale=p<lo>,p<hi>` (#730).
//!
//! Core cache, sketch, and COG/Zarr sampling helpers live in [`cogzilla_tiler::auto_rescale`].

use std::sync::Arc;

use cogzilla_tiler::OpenedCog;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::output::select::DefaultBands;
use cogzilla_tiler::{SelectedVariable, ZarrHierarchy};

pub use cogzilla_tiler::auto_rescale::{
    AutoChannel, AutoRescaleCache, MAX_SAMPLE_BLOCKS, MAX_SKETCH_SAMPLES, cog_validator_tag,
    quantile_from_sorted, range_from_sketch, resolve_stack_slot, sample_channel_from_preloaded,
};
use cogzilla_tiler::auto_rescale::{RescaleInput, resolve_cog_rescale_core};

use crate::engine::TileEngine;
use crate::http::query::{ParsedQuery, RescaleSpec};
use cogzilla_tiler::TilerError;

pub(crate) async fn resolve_cog_rescale(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: DefaultBands,
    sample_type: SampleType,
) -> Result<Option<String>, TilerError> {
    if !pq.has_percentile_rescale() {
        return Ok(None);
    }
    let rescale_inputs: Vec<RescaleInput> = pq
        .rescale
        .iter()
        .map(|r| match *r {
            RescaleSpec::Numeric(a, b) => RescaleInput::Numeric(a, b),
            RescaleSpec::Percentile(a, b) => RescaleInput::Percentile(a, b),
        })
        .collect();
    let query = crate::http::to_auto_channel_query(pq);
    let Some((resolved_pairs, etag_salt)) = resolve_cog_rescale_core(
        &engine.tiler,
        &rescale_inputs,
        &query,
        cogs,
        slot_bands,
        default_bands,
        sample_type,
    )
    .await?
    else {
        return Ok(None);
    };
    pq.rescale = resolved_pairs
        .into_iter()
        .map(|(lo, hi)| RescaleSpec::Numeric(lo, hi))
        .collect();
    Ok(Some(etag_salt))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ZarrRescaleRequest<'a> {
    pub(crate) group_path: Option<&'a str>,
    pub(crate) variable: Option<&'a str>,
    pub(crate) band_idx: Option<u64>,
    pub(crate) expression: Option<&'a str>,
    pub(crate) spec: &'a cogzilla_tiler::zarr::ZarrRenderSpec,
    pub(crate) unscale: bool,
    pub(crate) nodata: Option<cogzilla_tiler::ScalarValue>,
    pub(crate) complex_mode: Option<cogzilla_tiler::ComplexMode>,
    pub(crate) revision: &'a cogzilla_tiler::zarr::ZarrSourceRevision,
}

pub(crate) async fn resolve_zarr_rescale(
    engine: &TileEngine,
    store: &crate::http::zarr::ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    sel_var: &SelectedVariable<'_>,
    rescale: &mut Option<RescaleSpec>,
    req: &ZarrRescaleRequest<'_>,
) -> Result<Option<String>, cogzilla_tiler::TilerError> {
    let Some(RescaleSpec::Percentile(p_lo, p_hi)) = *rescale else {
        return Ok(None);
    };
    let rev_key = req.revision.cache_scope_key();
    let (lo, hi, etag) = cogzilla_tiler::auto_rescale::resolve_zarr_rescale_scalar(
        &engine.auto_rescale_cache,
        store,
        hierarchy,
        sel_var,
        req.group_path,
        req.variable,
        req.band_idx,
        f64::from(p_lo),
        f64::from(p_hi),
        req.expression,
        req.spec,
        req.unscale,
        req.nodata,
        req.complex_mode,
        &rev_key,
    )
    .await?;
    *rescale = Some(RescaleSpec::Numeric(lo, hi));
    Ok(Some(etag))
}
