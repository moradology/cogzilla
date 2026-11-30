//! Thin HTTP query adapter for overview-backed quantile `rescale=auto` / `rescale=p<lo>,p<hi>` (#730).
//!
//! Core cache, sketch, and COG/Zarr sampling helpers live in [`cogzilla_tiler::auto_rescale`].

use std::sync::Arc;

use cogzilla_io::{CoarseBlockSample, OpenedCog};
use cogzilla_kernel::{ExprProgram, OutputFormat, SpectralExpr};
use cogzilla_raster::SampleType;
use cogzilla_zarr::{SelectedVariable, ZarrError, ZarrHierarchy};

pub use cogzilla_tiler::auto_rescale::{
    AutoChannel, AutoRescaleCache, MAX_SAMPLE_BLOCKS, MAX_SKETCH_SAMPLES, cog_validator_tag,
    quantile_from_sorted, range_from_sketch, resolve_stack_slot, sample_channel_from_preloaded,
};

use cogzilla_tiler::algorithms::{AlgorithmId, AlgorithmKind, lookup_algorithm};
use crate::engine::{EngineError, TileEngine};
use crate::http::query::{ParsedQuery, RescaleSpec};

fn format_resolved_etag(specs: &[RescaleSpec], tag: &str) -> String {
    let mut s = format!("ar:{tag}:");
    for (i, r) in specs.iter().enumerate() {
        if i > 0 {
            s.push(';');
        }
        if let RescaleSpec::Numeric(a, b) = *r {
            s.push_str(&format!("{:08x},{:08x}", a.to_bits(), b.to_bits()));
        }
    }
    s
}


fn default_for_sample(st: SampleType, single: bool) -> (f32, f32) {
    crate::http::default_rescale_for_dtype(st, single)
}

fn build_auto_channels(
    pq: &ParsedQuery,
    cogs: &[Arc<OpenedCog>],
    default_bands: u16,
    sample_type: SampleType,
    _fmt: OutputFormat,
    _ct: &str,
) -> Result<(Vec<AutoChannel>, bool), EngineError> {
    if let Some(composed) = crate::http::algorithm_over_expression(pq, Some(sample_type))? {
        return build_auto_channels(&composed, cogs, default_bands, sample_type, _fmt, _ct);
    }
    if let Some(def) = pq.algorithm.as_deref().and_then(lookup_algorithm) {
        if def.kind == AlgorithmKind::Dem {
            return Err(EngineError::BadRequest(format!(
                "rescale=auto / percentile rescale is not supported with terrain/DEM algorithm '{}'",
                def.name
            )));
        }
        let alg_lower = def.name.to_ascii_lowercase();
        let alg = alg_lower.as_str();
        let bands: Vec<u16> = if !pq.bidx.is_empty() {
            pq.bidx.clone()
        } else {
            (1..=default_bands.clamp(1, 16)).collect()
        };
        let whole = crate::http::algorithm_math::whole_numbers(sample_type, pq.unscale);
        let source_range = default_for_sample(sample_type, true);
        if matches!(def.id, AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor)
            && bands.len() >= 3
        {
            let mut ch = Vec::with_capacity(3);
            for &b in &bands[..3] {
                let (expr, range) = crate::http::algorithm_math::integer_band(
                    alg,
                    b,
                    whole,
                    pq.cast_dtype.as_deref(),
                );
                let prog = ExprProgram::compile(&expr).map_err(EngineError::BadRequest)?;
                ch.push(AutoChannel::Expr {
                    raw: expr,
                    prog,
                    fallback: range.unwrap_or(source_range),
                });
            }
            return Ok((ch, true));
        }
        let expr_str = crate::http::algorithm_math::band_math(
            alg,
            &bands,
            whole,
            pq.cast_dtype.as_deref(),
            pq.threshold,
        )
        .map_err(EngineError::BadRequest)?;
        let fallback = match def.id {
            AlgorithmId::NormalizedIndex => (-1.0, 1.0),
            AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor => {
                crate::http::algorithm_math::integer_band(
                    alg,
                    bands[0],
                    whole,
                    pq.cast_dtype.as_deref(),
                )
                .1
                .unwrap_or(source_range)
            }
            AlgorithmId::Bitonal => (0.0, 255.0),
            AlgorithmId::Sum => (source_range.0, source_range.1 * bands.len() as f32),
            _ => source_range,
        };
        let prog = ExprProgram::compile(&expr_str).map_err(EngineError::BadRequest)?;
        return Ok((
            vec![AutoChannel::Expr {
                raw: expr_str,
                prog,
                fallback,
            }],
            false,
        ));
    }

    if let Some(raw_expr) = &pq.expr_raw {
        if let Some(preset) = SpectralExpr::from_str_opt(raw_expr) {
            return match preset {
                SpectralExpr::Db => {
                    let b = pq.bidx.first().copied().unwrap_or(1);
                    Ok((
                        vec![AutoChannel::Spectral1 {
                            expr: preset,
                            band_1based: b,
                            fallback: (-25.0, 0.0),
                        }],
                        false,
                    ))
                }
                SpectralExpr::SarRgb => {
                    let bs = if pq.bidx.len() >= 2 {
                        [pq.bidx[0], pq.bidx[1]]
                    } else {
                        [1, 2]
                    };
                    Ok((
                        vec![
                            AutoChannel::SarRgb {
                                bands: bs,
                                component: 0,
                                fallback: (-20.0, 0.0),
                            },
                            AutoChannel::SarRgb {
                                bands: bs,
                                component: 1,
                                fallback: (-25.0, -5.0),
                            },
                            AutoChannel::SarRgb {
                                bands: bs,
                                component: 2,
                                fallback: (0.0, 15.0),
                            },
                        ],
                        true,
                    ))
                }
                SpectralExpr::Evi => {
                    let bs = if pq.bidx.len() >= 3 {
                        [pq.bidx[0], pq.bidx[1], pq.bidx[2]]
                    } else {
                        [1, 2, 3]
                    };
                    Ok((
                        vec![AutoChannel::Spectral3 {
                            expr: preset,
                            bands: bs,
                            fallback: (-0.2, 0.8),
                        }],
                        false,
                    ))
                }
                _ => {
                    let bs = if pq.bidx.len() >= 2 {
                        [pq.bidx[0], pq.bidx[1]]
                    } else {
                        [1, 2]
                    };
                    Ok((
                        vec![AutoChannel::Spectral2 {
                            expr: preset,
                            bands: bs,
                            fallback: (-1.0, 1.0),
                        }],
                        false,
                    ))
                }
            };
        }

        let parts: Vec<&str> = raw_expr
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(EngineError::BadRequest("empty expression".into()));
        }
        let multi_default = if parts.len() == 3 {
            default_for_sample(sample_type, false)
        } else {
            (-1.0, 1.0)
        };
        let mut ch = Vec::with_capacity(parts.len());
        for p in parts {
            let prog = ExprProgram::compile_with_limit(p, pq.expr_op_budget)
                .map_err(EngineError::BadRequest)?;
            ch.push(AutoChannel::Expr {
                raw: p.to_string(),
                prog,
                fallback: multi_default,
            });
        }
        let is_three = ch.len() == 3;
        return Ok((ch, is_three));
    }

    if !pq.bidx.is_empty() && pq.bidx.len() != 1 && pq.bidx.len() != 3 {
        let fallback = default_for_sample(sample_type, false);
        let ch = pq
            .bidx
            .iter()
            .map(|&b| AutoChannel::Band {
                stack_band_1based: b,
                fallback,
                cache_tag: format!("b{b}"),
            })
            .collect();
        return Ok((ch, false));
    }

    if pq.bidx.len() == 3 || (pq.bidx.is_empty() && default_bands >= 3) {
        let bs = if pq.bidx.len() == 3 {
            [pq.bidx[0], pq.bidx[1], pq.bidx[2]]
        } else {
            [1, 2, 3]
        };
        let fallback = default_for_sample(sample_type, false);
        let ch = bs
            .iter()
            .map(|&b| AutoChannel::Band {
                stack_band_1based: b,
                fallback,
                cache_tag: format!("b{b}"),
            })
            .collect();
        return Ok((ch, true));
    }

    let b = pq.bidx.first().copied().unwrap_or(1);
    let fallback = default_for_sample(sample_type, true);
    let _ = cogs;
    Ok((
        vec![AutoChannel::Band {
            stack_band_1based: b,
            fallback,
            cache_tag: format!("b{b}"),
        }],
        false,
    ))
}


/// Resolve any `RescaleSpec::Percentile` entries in `pq.rescale` using cached overview quantile
/// sketches (`AutoRescaleCache`) before [`crate::http::build_band_request`] runs.
///
/// Returns `Ok(Some(etag_salt))` if percentiles were resolved (so callers can fold the resolved
/// numeric bounds and source validator into the response `ETag` while keeping warm `TileCache`
/// keys path+query based), or `Ok(None)` immediately when no percentile rescale was requested.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn resolve_cog_rescale(
    engine: &TileEngine,
    pq: &mut ParsedQuery,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: u16,
    sample_type: SampleType,
    fmt: OutputFormat,
    ct: &str,
) -> Result<Option<String>, EngineError> {
    if !pq.has_percentile_rescale() {
        return Ok(None);
    }
    if cogs.is_empty() {
        return Err(EngineError::BadRequest("no dataset URL provided".into()));
    }
    if pq.rescale.len() > 1 && pq.rescale.iter().any(RescaleSpec::is_percentile) {
        // Each slot validates normally below.
    }

    let (mut channels, is_three_band) =
        build_auto_channels(pq, cogs, default_bands, sample_type, fmt, ct)?;

    // Single `rescale=auto` on 3-band RGB / multi-band output expands to independent per-band
    // stretches `[p_lo_b, p_hi_b]`, matching #730's resolved multi-band RGB semantics.
    let target_specs: Vec<RescaleSpec> = if pq.rescale.len() == 1 && channels.len() > 1 {
        if pq.rescale[0].is_percentile() {
            vec![pq.rescale[0]; channels.len()]
        } else {
            return Ok(None);
        }
    } else if pq.rescale.len() == channels.len() {
        pq.rescale.clone()
    } else if channels.len() == 3 && pq.rescale.len() > 1 {
        return Err(EngineError::BadRequest(format!(
            "rescale count ({}) does not match band count (3); expected 1 or 3 rescale ranges",
            pq.rescale.len()
        )));
    } else if channels.len() == 1 && pq.rescale.len() > 1 {
        return Err(EngineError::BadRequest(format!(
            "expected 1 rescale pair for single-band output, got {}",
            pq.rescale.len()
        )));
    } else {
        // e.g. MultiBand / CustomExprMulti with partial count: resolve matching prefix.
        let n = pq.rescale.len().min(channels.len());
        channels.truncate(n);
        pq.rescale[..n].to_vec()
    };

    // Build stable dataset stack signature covering all referenced COGs + `slot_bands`.
    let mut stack_sig = String::new();
    for (idx, cog) in cogs.iter().enumerate() {
        if idx > 0 {
            stack_sig.push(',');
        }
        stack_sig.push_str(&cog_validator_tag(cog));
        if let Some(sb) = slot_bands.and_then(|s| s.get(idx)) {
            stack_sig.push_str(&format!(".s{sb}"));
        }
    }

    // Check which percentile channels are misses in `engine.auto_rescale_cache` first.
    let mut keys: Vec<Option<String>> = vec![None; channels.len()];
    let mut cached_sketches: Vec<Option<Arc<Vec<f64>>>> = vec![None; channels.len()];
    let mut per_cog_bands: Vec<Vec<u16>> = vec![Vec::new(); cogs.len()];
    let mut any_miss = false;

    for (i, (spec, ch)) in target_specs.iter().zip(&channels).enumerate() {
        if !spec.is_percentile() {
            continue;
        }
        let k = ch.cache_key(&stack_sig, pq.unscale, pq.nodata);
        if let Some(hit) = engine.auto_rescale_cache.get_cached(&k) {
            cached_sketches[i] = Some(hit);
        } else {
            any_miss = true;
            for stack_b in ch.needed_stack_bands() {
                let (slot, actual_b) = resolve_stack_slot(stack_b, cogs, slot_bands)?;
                per_cog_bands[slot].push(actual_b);
            }
        }
        keys[i] = Some(k);
    }

    // Fetch all uncached overview blocks in at most one coalesced batch per COG!
    let preloaded: Option<Arc<Vec<CoarseBlockSample>>> = if any_miss {
        let mut loaded = Vec::with_capacity(cogs.len());
        for (slot, cog) in cogs.iter().enumerate() {
            if per_cog_bands[slot].is_empty() {
                loaded.push(CoarseBlockSample {
                    ifd_idx: 0,
                    tile_coords: Vec::new(),
                    planar: false,
                    planes: Vec::new(),
                    tiles: Vec::new(),
                });
            } else {
                let s = engine
                    .store
                    .sample_coarse_blocks(cog, &per_cog_bands[slot], MAX_SAMPLE_BLOCKS, true)
                    .await?;
                loaded.push(s);
            }
        }
        Some(Arc::new(loaded))
    } else {
        None
    };

    let mut resolved = Vec::with_capacity(channels.len());
    for (i, (spec, ch)) in target_specs.iter().zip(&channels).enumerate() {
        match *spec {
            RescaleSpec::Numeric(a, b) => resolved.push(RescaleSpec::Numeric(a, b)),
            RescaleSpec::Percentile(p_lo, p_hi) => {
                let sketch = if let Some(hit) = cached_sketches[i].take() {
                    hit
                } else {
                    let key = keys[i].take().expect("key set for percentile channel");
                    let pre = Arc::clone(preloaded.as_ref().expect("preloaded for miss"));
                    let ch_clone = ch.clone();
                    let cogs_vec = cogs.to_vec();
                    let slot_vec = slot_bands.map(|s| s.to_vec());
                    let unscale = pq.unscale;
                    engine
                        .auto_rescale_cache
                        .get_or_sample(key, || async move {
                            sample_channel_from_preloaded(
                                &ch_clone,
                                &cogs_vec,
                                slot_vec.as_deref(),
                                &pre,
                                unscale,
                            )
                            
                        })
                        .await?
                };
                let (lo, hi) =
                    range_from_sketch(&sketch, f64::from(p_lo), f64::from(p_hi), ch.fallback());
                resolved.push(RescaleSpec::Numeric(lo, hi));
            }
        }
    }

    let _ = is_three_band;
    let etag_salt = format_resolved_etag(&resolved, &stack_sig);
    pq.rescale = resolved;
    Ok(Some(etag_salt))
}

/// Resolve an optional Zarr `RescaleSpec::Percentile` against the coarsest `multiscales` pyramid
/// level (or a strided `<= 16`-chunk sample when no `multiscales` pyramid exists / `?group=` is
/// explicitly pinned).
///
/// Returns `Ok(Some(etag_salt))` when a percentile was resolved, or `Ok(None)` if numeric/absent.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn resolve_zarr_rescale(
    engine: &TileEngine,
    store: &crate::http::zarr::ServerZarrStore,
    hierarchy: &ZarrHierarchy,
    sel_var: &SelectedVariable<'_>,
    group_path: Option<&str>,
    variable: Option<&str>,
    band_idx: Option<u64>,
    rescale: &mut Option<RescaleSpec>,
    expression: Option<&str>,
    algorithm: Option<&str>,
    threshold: f32,
    unscale: bool,
    nodata: Option<f32>,
    validator: &str,
) -> Result<Option<String>, ZarrError> {
    let Some(RescaleSpec::Percentile(p_lo, p_hi)) = *rescale else {
        return Ok(None);
    };
    let (lo, hi, etag) = cogzilla_tiler::auto_rescale::resolve_zarr_rescale(
        &engine.auto_rescale_cache,
        store,
        hierarchy,
        sel_var,
        group_path,
        variable,
        band_idx,
        f64::from(p_lo),
        f64::from(p_hi),
        expression,
        algorithm,
        threshold,
        unscale,
        nodata,
        validator,
    )
    .await?;
    *rescale = Some(RescaleSpec::Numeric(lo, hi));
    Ok(Some(etag))
}

