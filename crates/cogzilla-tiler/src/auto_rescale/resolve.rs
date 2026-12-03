//! Overview-backed COG quantile `rescale=auto` / `rescale=p<lo>,p<hi>` resolver (#730).

use std::sync::Arc;

use cogzilla_io::{CoarseBlockSample, OpenedCog};
use cogzilla_kernel::{ExprProgram, SpectralExpr};
use cogzilla_raster::SampleType;

use crate::algorithms::{AlgorithmId, AlgorithmKind, lookup_algorithm};
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::array_type::default_rescale_for_dtype;
use crate::algorithm_math;
use crate::style::resolve::compose_algorithm_over_expression;

use super::{
    AutoChannel, MAX_SAMPLE_BLOCKS, cog_validator_tag, range_from_sketch, resolve_stack_slot,
    sample_channel_from_preloaded,
};

/// Rescale specification slot: either a fixed numeric `(min, max)` or percentile `(p_lo, p_hi)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RescaleInput {
    Numeric(f32, f32),
    Percentile(f32, f32),
}

impl RescaleInput {
    pub fn is_percentile(&self) -> bool {
        matches!(self, Self::Percentile(_, _))
    }
}

/// Query parameters required to build [`AutoChannel`]s for COG percentile rescale resolution.
#[derive(Debug, Clone)]
pub struct AutoChannelQuery {
    pub algorithm: Option<String>,
    pub expr_raw: Option<String>,
    pub expr_op_budget: usize,
    pub bidx: Vec<u16>,
    pub cast_dtype: Option<String>,
    pub threshold: f32,
    pub unscale: bool,
    pub nodata: Option<f64>,
    pub band_math_type: Option<SampleType>,
}

fn format_resolved_etag(specs: &[RescaleInput], tag: &str) -> String {
    let mut s = format!("ar:{tag}:");
    for (i, r) in specs.iter().enumerate() {
        if i > 0 {
            s.push(';');
        }
        if let RescaleInput::Numeric(a, b) = *r {
            s.push_str(&format!("{:08x},{:08x}", a.to_bits(), b.to_bits()));
        }
    }
    s
}

fn build_auto_channels(
    pq: &AutoChannelQuery,
    default_bands: u16,
    sample_type: SampleType,
) -> Result<(Vec<AutoChannel>, bool), TilerError> {
    if let Some(composed) = compose_algorithm_over_expression(
        pq.algorithm.as_deref(),
        pq.expr_raw.as_deref(),
        pq.band_math_type,
        pq.unscale,
        pq.cast_dtype.as_deref(),
        pq.threshold,
        Some(sample_type),
    )? {
        let mut next = pq.clone();
        next.expr_raw = Some(composed.expr_raw);
        next.expr_op_budget = composed.expr_op_budget;
        next.algorithm = None;
        return build_auto_channels(&next, default_bands, sample_type);
    }
    if let Some(def) = pq.algorithm.as_deref().and_then(lookup_algorithm) {
        if def.kind == AlgorithmKind::Dem {
            return Err(TilerError::BadRequest(format!(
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
        let whole = algorithm_math::whole_numbers(sample_type, pq.unscale);
        let source_range = default_rescale_for_dtype(sample_type, true);
        if matches!(
            def.id,
            AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor
        ) && bands.len() >= 3
        {
            let mut ch = Vec::with_capacity(3);
            for &b in &bands[..3] {
                let (expr, range) =
                    algorithm_math::integer_band(alg, b, whole, pq.cast_dtype.as_deref());
                let prog = ExprProgram::compile(&expr).map_err(TilerError::BadRequest)?;
                ch.push(AutoChannel::Expr {
                    raw: expr,
                    prog,
                    fallback: range.unwrap_or(source_range),
                });
            }
            return Ok((ch, true));
        }
        let expr_str = algorithm_math::band_math(
            alg,
            &bands,
            whole,
            pq.cast_dtype.as_deref(),
            pq.threshold,
        )
        .map_err(TilerError::BadRequest)?;
        let fallback = match def.id {
            AlgorithmId::NormalizedIndex => (-1.0, 1.0),
            AlgorithmId::Cast | AlgorithmId::Ceil | AlgorithmId::Floor => {
                algorithm_math::integer_band(alg, bands[0], whole, pq.cast_dtype.as_deref())
                    .1
                    .unwrap_or(source_range)
            }
            AlgorithmId::Bitonal => (0.0, 255.0),
            AlgorithmId::Sum => (source_range.0, source_range.1 * bands.len() as f32),
            _ => source_range,
        };
        let prog = ExprProgram::compile(&expr_str).map_err(TilerError::BadRequest)?;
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
            return Err(TilerError::BadRequest("empty expression".into()));
        }
        let multi_default = if parts.len() == 3 {
            default_rescale_for_dtype(sample_type, false)
        } else {
            (-1.0, 1.0)
        };
        let mut ch = Vec::with_capacity(parts.len());
        for p in parts {
            let prog = ExprProgram::compile_with_limit(p, pq.expr_op_budget)
                .map_err(TilerError::BadRequest)?;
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
        let fallback = default_rescale_for_dtype(sample_type, false);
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
        let fallback = default_rescale_for_dtype(sample_type, false);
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
    let fallback = default_rescale_for_dtype(sample_type, true);
    Ok((
        vec![AutoChannel::Band {
            stack_band_1based: b,
            fallback,
            cache_tag: format!("b{b}"),
        }],
        false,
    ))
}

/// Resolve any `RescaleInput::Percentile` entries via `tiler.auto_rescale_cache` and overview
/// block sampling, returning `Ok(Some((resolved_numeric_bounds, etag_salt)))` when percentiles
/// were resolved or `Ok(None)` when none were requested.
pub async fn resolve_cog_rescale_core<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    rescale: &[RescaleInput],
    pq: &AutoChannelQuery,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    default_bands: u16,
    sample_type: SampleType,
) -> Result<Option<(Vec<(f32, f32)>, String)>, TilerError> {
    if !rescale.iter().any(RescaleInput::is_percentile) {
        return Ok(None);
    }
    if cogs.is_empty() {
        return Err(TilerError::BadRequest("no dataset URL provided".into()));
    }

    let (mut channels, _is_three_band) = build_auto_channels(pq, default_bands, sample_type)?;

    let target_specs: Vec<RescaleInput> = if rescale.len() == 1 && channels.len() > 1 {
        if rescale[0].is_percentile() {
            vec![rescale[0]; channels.len()]
        } else {
            return Ok(None);
        }
    } else if rescale.len() == channels.len() {
        rescale.to_vec()
    } else if channels.len() == 3 && rescale.len() > 1 {
        return Err(TilerError::BadRequest(format!(
            "rescale count ({}) does not match band count (3); expected 1 or 3 rescale ranges",
            rescale.len()
        )));
    } else if channels.len() == 1 && rescale.len() > 1 {
        return Err(TilerError::BadRequest(format!(
            "expected 1 rescale pair for single-band output, got {}",
            rescale.len()
        )));
    } else {
        let n = rescale.len().min(channels.len());
        channels.truncate(n);
        rescale[..n].to_vec()
    };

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

    let mut keys: Vec<Option<String>> = vec![None; channels.len()];
    let mut cached_sketches: Vec<Option<Arc<Vec<f64>>>> = vec![None; channels.len()];
    let mut per_cog_bands: Vec<Vec<u16>> = vec![Vec::new(); cogs.len()];
    let mut any_miss = false;

    for (i, (spec, ch)) in target_specs.iter().zip(&channels).enumerate() {
        if !spec.is_percentile() {
            continue;
        }
        let k = ch.cache_key(&stack_sig, pq.unscale, pq.nodata);
        if let Some(hit) = tiler.auto_rescale_cache.get_cached(&k) {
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
                let s = tiler
                    .store
                    .sample_coarse_blocks(
                        &tiler.block_cache,
                        &tiler.raw_block_cache,
                        cog,
                        &per_cog_bands[slot],
                        MAX_SAMPLE_BLOCKS,
                        true,
                    )
                    .await?;
                loaded.push(s);
            }
        }
        Some(Arc::new(loaded))
    } else {
        None
    };

    let mut resolved = Vec::with_capacity(channels.len());
    let mut resolved_pairs = Vec::with_capacity(channels.len());
    for (i, (spec, ch)) in target_specs.iter().zip(&channels).enumerate() {
        match *spec {
            RescaleInput::Numeric(a, b) => {
                resolved.push(RescaleInput::Numeric(a, b));
                resolved_pairs.push((a, b));
            }
            RescaleInput::Percentile(p_lo, p_hi) => {
                let sketch = if let Some(hit) = cached_sketches[i].take() {
                    hit
                } else {
                    let (Some(key), Some(pre_arc)) = (keys[i].take(), preloaded.as_ref()) else {
                        return Err(TilerError::BadRequest(
                            "internal error: missing auto-rescale key or preloaded sample".into(),
                        ));
                    };
                    let pre = Arc::clone(pre_arc);
                    let ch_clone = ch.clone();
                    let cogs_vec = cogs.to_vec();
                    let slot_vec = slot_bands.map(|s| s.to_vec());
                    let unscale = pq.unscale;
                    let source_ids: Vec<u64> = cogs.iter().map(|c| c.source_id).collect();
                    tiler
                        .auto_rescale_cache
                        .get_or_sample_from(key, &source_ids, || async move {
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
                resolved.push(RescaleInput::Numeric(lo, hi));
                resolved_pairs.push((lo, hi));
            }
        }
    }

    let etag_salt = format_resolved_etag(&resolved, &stack_sig);
    Ok(Some((resolved_pairs, etag_salt)))
}
