//! Multi-epoch STAC asset selection planning (`1..=4` epochs) before opening raster assets.

use std::sync::Arc;

use crate::error::TilerError;
use crate::output::select::DefaultBands;

use super::expr::{
    EpochFootprintMode, EpochToken, classify_footprint_mode_and_validate, parse_epoch_prefix,
    scan_and_rewrite_multi_epoch_expr,
};
use super::{MAX_STAC_EPOCHS, MAX_STAC_EXPR_SLOTS, StacItem};

/// Per-slot Zarr selection modifiers.
#[derive(Debug, Clone, Default)]
pub struct StacZarrSlotOpts {
    pub variable: Option<String>,
    pub group: Option<String>,
    pub sel: Vec<String>,
    pub bidx_0based: Option<u64>,
}

/// Declarative per-asset selection entry for multi-asset and multi-epoch STAC planning.
#[derive(Debug, Clone, Default)]
pub struct AssetSpec {
    pub name: String,
    pub bands: Option<Vec<u16>>,
    pub band_names: Option<String>,
    pub expression: Option<String>,
    pub variable: Option<String>,
    pub group: Option<String>,
    pub sel: Vec<String>,
}

impl AssetSpec {
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Default::default()
        }
    }
}

/// One resolved asset slot in a multi-epoch STAC request, ordered deterministically by epoch.
#[derive(Debug, Clone)]
pub struct EpochAssetSelection {
    pub epoch_1based: usize,
    pub asset_name: String,
    pub explicit_bidx: Option<Vec<u16>>,
    pub own_expr: Option<String>,
    pub zarr_opts: StacZarrSlotOpts,
}

/// Zero-based position of each asset's first band once the chosen bands are stacked.
pub(crate) fn stacked_band_offsets(bands: &[Vec<u16>]) -> Vec<usize> {
    bands
        .iter()
        .scan(0, |next, b| {
            let first = *next;
            *next += b.len();
            Some(first)
        })
        .collect()
}

/// Pre-open plan for a multi-epoch STAC request (`2..=4` epochs).
#[derive(Debug, Clone)]
pub struct MultiEpochPlan {
    pub selections: Vec<EpochAssetSelection>,
    pub qualified_names: Vec<String>,
    pub referenced_epochs: Vec<usize>,
    pub footprint_mode: EpochFootprintMode,
}

/// Post-open bound multi-epoch slots, rewritten `b1..bN` expression, and per-slot descriptions.
#[derive(Debug, Clone)]
pub(crate) struct BoundMultiEpochPlan {
    pub picked: Vec<Vec<u16>>,
    pub rewritten_expr: Option<String>,
    pub slot_descriptions: Vec<String>,
}

/// Plan a multi-epoch STAC request (`items.len() in 1..=4`) BEFORE opening any raster assets.
pub fn plan_multi_epoch_stac(
    items: &[Arc<StacItem>],
    asset_entries: &[AssetSpec],
    asset_bidx_by_name: &[(String, Vec<u16>)],
    expr_raw: Option<&str>,
    top_bidx: &[u16],
) -> Result<MultiEpochPlan, TilerError> {
    let n_epochs = items.len();
    if n_epochs == 0 {
        return Err(TilerError::BadRequest("missing STAC items".into()));
    }
    if n_epochs > MAX_STAC_EPOCHS {
        return Err(TilerError::BadRequest(format!(
            "too many STAC items ({n_epochs}; max {MAX_STAC_EPOCHS})"
        )));
    }

    let mut expr_tokens: Vec<EpochToken> = Vec::new();
    let mut footprint_mode = EpochFootprintMode::Intersection;
    if let Some(expr) = expr_raw {
        let (placeholder_rw, tokens) = scan_and_rewrite_multi_epoch_expr(expr, items, |_| Ok(1))?;
        footprint_mode = classify_footprint_mode_and_validate(&placeholder_rw)?;
        expr_tokens = tokens;
    }

    let mut referenced_epochs: Vec<usize> = Vec::new();
    for tok in &expr_tokens {
        let e = match tok {
            EpochToken::Asset { epoch, .. } | EpochToken::Positional { epoch, .. } => *epoch,
        };
        if !referenced_epochs.contains(&e) {
            referenced_epochs.push(e);
        }
    }
    if referenced_epochs.is_empty() {
        referenced_epochs = (1..=n_epochs).collect();
    } else {
        referenced_epochs.sort_unstable();
    }

    let mut selections: Vec<EpochAssetSelection> = Vec::new();
    let push_selection = |out: &mut Vec<EpochAssetSelection>,
                          epoch: usize,
                          asset_name: &str,
                          entry: Option<&AssetSpec>|
     -> Result<(), TilerError> {
        let item = &items[epoch - 1];
        if !item.assets.contains_key(asset_name) {
            return Err(TilerError::NotFound(format!(
                "STAC asset '{asset_name}' not found in epoch t{epoch} (available: {:?})",
                item.assets.keys().collect::<Vec<_>>()
            )));
        }
        let explicit_bidx = entry
            .and_then(|e| e.band_names.as_deref())
            .map(|names| {
                super::resolve_band_names(asset_name, &item.assets[asset_name].band_names, names)
            })
            .transpose()?
            .or_else(|| entry.and_then(|e| e.bands.clone()))
            .or_else(|| {
                asset_bidx_by_name
                    .iter()
                    .find(|(n, _)| n == asset_name)
                    .map(|(_, b)| b.clone())
            })
            .or_else(|| {
                (!top_bidx.is_empty() && asset_entries.len() <= 1).then(|| top_bidx.to_vec())
            });
        let zarr_opts = StacZarrSlotOpts {
            variable: entry.and_then(|e| e.variable.clone()),
            group: entry.and_then(|e| e.group.clone()),
            sel: entry.map(|e| e.sel.clone()).unwrap_or_default(),
            bidx_0based: explicit_bidx
                .as_ref()
                .and_then(|b| b.first())
                .map(|&v| u64::from(v.saturating_sub(1))),
        };
        out.push(EpochAssetSelection {
            epoch_1based: epoch,
            asset_name: asset_name.to_string(),
            explicit_bidx,
            own_expr: entry.and_then(|e| e.expression.clone()),
            zarr_opts,
        });
        Ok(())
    };

    if asset_entries.is_empty() {
        if expr_tokens.is_empty() {
            return Err(TilerError::BadRequest(
                "missing 'assets' (or epoch-qualified tokens in 'expression')".into(),
            ));
        }
        for &epoch in &referenced_epochs {
            let item = &items[epoch - 1];
            let mut epoch_assets: Vec<String> = Vec::new();
            for tok in &expr_tokens {
                match tok {
                    EpochToken::Asset {
                        epoch: te, asset, ..
                    } if *te == epoch && !epoch_assets.contains(asset) => {
                        epoch_assets.push(asset.clone());
                    }
                    EpochToken::Positional { epoch: te, .. } if *te == epoch => {
                        if item.assets.len() == 1
                            && let Some(sole) = item.assets.keys().next().cloned()
                        {
                            if !epoch_assets.contains(&sole) {
                                epoch_assets.push(sole);
                            }
                        } else {
                            return Err(TilerError::BadRequest(format!(
                                "missing 'assets' for positional band token 't{epoch}_b...' when epoch t{epoch} has {} assets",
                                item.assets.len()
                            )));
                        }
                    }
                    _ => {}
                }
            }
            for asset in epoch_assets {
                push_selection(&mut selections, epoch, &asset, None)?;
            }
        }
    } else {
        let mut epoch_specific: Vec<(usize, String, &AssetSpec)> = Vec::new();
        let mut shared: Vec<&AssetSpec> = Vec::new();
        for entry in asset_entries {
            if entry.name != ":all:"
                && let Some((e, plen)) = parse_epoch_prefix(&entry.name)
                && (1..=n_epochs).contains(&e)
                && !items.iter().all(|it| it.assets.contains_key(&entry.name))
                && items[e - 1].assets.contains_key(&entry.name[plen..])
            {
                epoch_specific.push((e, entry.name[plen..].to_string(), entry));
            } else {
                shared.push(entry);
            }
        }
        for &epoch in &referenced_epochs {
            for entry in &shared {
                if entry.name == ":all:" {
                    for key in items[epoch - 1].assets.keys() {
                        push_selection(&mut selections, epoch, key, None)?;
                    }
                } else {
                    push_selection(&mut selections, epoch, &entry.name, Some(entry))?;
                }
            }
            for (te, sub, entry) in &epoch_specific {
                if *te == epoch {
                    push_selection(&mut selections, epoch, sub, Some(entry))?;
                }
            }
        }
    }

    for tok in &expr_tokens {
        if let EpochToken::Asset { epoch, asset, band } = tok {
            let sel = selections
                .iter()
                .find(|s| s.epoch_1based == *epoch && s.asset_name == *asset)
                .ok_or_else(|| {
                    TilerError::BadRequest(format!(
                        "expression references 't{epoch}_{asset}' which is not included in 'assets'"
                    ))
                })?;
            let k = band.unwrap_or(1);
            if let Some(ref b) = sel.explicit_bidx
                && !b.iter().any(|&v| usize::from(v) == k)
            {
                return Err(TilerError::BadRequest(format!(
                    "band {k} of 't{epoch}:{asset}' is not selected in |bidx="
                )));
            }
        }
    }

    if selections.is_empty() {
        return Err(TilerError::BadRequest(
            "no STAC assets resolved across epochs".into(),
        ));
    }

    let min_slots: usize = selections
        .iter()
        .map(|s| s.explicit_bidx.as_ref().map_or(1, |b| b.len().max(1)))
        .sum();
    if min_slots > MAX_STAC_EXPR_SLOTS {
        return Err(TilerError::BadRequest(format!(
            "too many STAC slots across epochs ({min_slots}; max {MAX_STAC_EXPR_SLOTS})"
        )));
    }

    let qualified_names: Vec<String> = selections
        .iter()
        .map(|s| format!("t{}:{}", s.epoch_1based, s.asset_name))
        .collect();

    Ok(MultiEpochPlan {
        selections,
        qualified_names,
        referenced_epochs,
        footprint_mode,
    })
}

/// Bind opened per-selection band counts into ordered slots and rewrite `expr_raw` once to `b1..bN`.
pub(crate) fn bind_multi_epoch_slots(
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    default_bands: &[impl Into<DefaultBands> + Copy],
    expr_raw: Option<&str>,
    asset_as_band: bool,
) -> Result<BoundMultiEpochPlan, TilerError> {
    if default_bands.len() != plan.selections.len() {
        return Err(TilerError::BadRequest(
            "multi-epoch asset count mismatch".into(),
        ));
    }
    let mut picked: Vec<Vec<u16>> = Vec::with_capacity(default_bands.len());
    for (sel, &default) in plan.selections.iter().zip(default_bands) {
        let default: DefaultBands = default.into();
        let bands = match &sel.explicit_bidx {
            Some(b) => {
                let nb = default.source_count();
                if let Some(&bad_b) = b.iter().find(|&&v| v == 0 || v > nb) {
                    return Err(TilerError::BadRequest(format!(
                        "band {bad_b} out of range for 't{}:{}' (dataset has {nb} bands)",
                        sel.epoch_1based, sel.asset_name
                    )));
                }
                b.clone()
            }
            None if asset_as_band => {
                let nb = default.count();
                if nb != 1 {
                    return Err(TilerError::BadRequest(format!(
                        "Can't use `asset_as_band` for multibands asset ('t{}:{}' gives {nb} bands)",
                        sel.epoch_1based, sel.asset_name
                    )));
                }
                vec![1]
            }
            None => default.iter().collect(),
        };
        picked.push(bands);
    }

    let total_slots: usize = picked.iter().map(Vec::len).sum();
    if total_slots > MAX_STAC_EXPR_SLOTS {
        return Err(TilerError::BadRequest(format!(
            "{total_slots} bands across STAC epochs exceed maximum {MAX_STAC_EXPR_SLOTS} slots; select fewer assets or use |bidx="
        )));
    }

    let offsets = stacked_band_offsets(&picked);

    let mut slot_descriptions = Vec::with_capacity(total_slots);
    for (sel, bands) in plan.selections.iter().zip(&picked) {
        for &b in bands {
            if asset_as_band {
                slot_descriptions.push(format!("t{}:{}", sel.epoch_1based, sel.asset_name));
            } else {
                slot_descriptions.push(format!("t{}:{}_b{b}", sel.epoch_1based, sel.asset_name));
            }
        }
    }

    let rewritten_expr = if let Some(expr) = expr_raw {
        let (rw, _) = scan_and_rewrite_multi_epoch_expr(expr, items, |tok| match tok {
            EpochToken::Asset { epoch, asset, band } => {
                let idx = plan
                    .selections
                    .iter()
                    .position(|s| s.epoch_1based == *epoch && s.asset_name == *asset)
                    .ok_or_else(|| {
                        TilerError::BadRequest(format!(
                            "asset 't{epoch}_{asset}' not in selections"
                        ))
                    })?;
                let k = band.unwrap_or(1);
                let pos = picked[idx]
                    .iter()
                    .position(|&b| usize::from(b) == k)
                    .ok_or_else(|| {
                        TilerError::BadRequest(format!(
                            "band {k} of 't{epoch}:{asset}' is out of range or not read"
                        ))
                    })?;
                Ok(offsets[idx] + pos + 1)
            }
            EpochToken::Positional { epoch, band } => {
                let mut rem = *band;
                let mut total_epoch = 0usize;
                for (idx, s) in plan.selections.iter().enumerate() {
                    if s.epoch_1based == *epoch {
                        let n = picked[idx].len();
                        if rem > 0 && rem <= n {
                            return Ok(offsets[idx] + rem);
                        }
                        rem = rem.saturating_sub(n);
                        total_epoch += n;
                    }
                }
                Err(TilerError::BadRequest(format!(
                    "band t{epoch}_b{band} out of range (epoch t{epoch} has {total_epoch} bands)"
                )))
            }
        })?;
        Some(rw)
    } else {
        None
    };

    Ok(BoundMultiEpochPlan {
        picked,
        rewritten_expr,
        slot_descriptions,
    })
}

#[cfg(test)]
mod tests;
