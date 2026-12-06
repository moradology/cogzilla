//! Multi-epoch STAC asset selection planning (`1..=4` epochs) before opening raster assets.

use std::sync::Arc;

use crate::error::TilerError;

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
            .and_then(|e| e.bands.clone())
            .or_else(|| {
                asset_bidx_by_name
                    .iter()
                    .find(|(n, _)| n == asset_name)
                    .map(|(_, b)| b.clone())
            })
            .or_else(|| {
                (!top_bidx.is_empty() && asset_entries.len() <= 1).then(|| top_bidx.to_vec())
            });
        let zarr_opts = entry
            .map(|e| StacZarrSlotOpts {
                variable: e.variable.clone(),
                group: e.group.clone(),
                sel: e.sel.clone(),
                bidx_0based: explicit_bidx
                    .as_ref()
                    .and_then(|b| b.first())
                    .map(|&v| u64::from(v.saturating_sub(1))),
            })
            .unwrap_or_default();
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
    band_counts: &[u16],
    expr_raw: Option<&str>,
    asset_as_band: bool,
) -> Result<BoundMultiEpochPlan, TilerError> {
    if band_counts.len() != plan.selections.len() {
        return Err(TilerError::BadRequest("multi-epoch asset count mismatch".into()));
    }
    let mut picked: Vec<Vec<u16>> = Vec::with_capacity(band_counts.len());
    for (sel, &nb) in plan.selections.iter().zip(band_counts) {
        let bands = match &sel.explicit_bidx {
            Some(b) => {
                if let Some(&bad_b) = b.iter().find(|&&v| v == 0 || v > nb) {
                    return Err(TilerError::BadRequest(format!(
                        "band {bad_b} out of range for 't{}:{}' (dataset has {nb} bands)",
                        sel.epoch_1based, sel.asset_name
                    )));
                }
                b.clone()
            }
            None if asset_as_band => {
                if nb != 1 {
                    return Err(TilerError::BadRequest(format!(
                        "Can't use `asset_as_band` for multibands asset ('t{}:{}' gives {nb} bands)",
                        sel.epoch_1based, sel.asset_name
                    )));
                }
                vec![1]
            }
            None => (1..=nb).collect(),
        };
        picked.push(bands);
    }

    let total_slots: usize = picked.iter().map(Vec::len).sum();
    if total_slots > MAX_STAC_EXPR_SLOTS {
        return Err(TilerError::BadRequest(format!(
            "{total_slots} bands across STAC epochs exceed maximum {MAX_STAC_EXPR_SLOTS} slots; select fewer assets or use |bidx="
        )));
    }
    if expr_raw.is_none() && total_slots > 15 {
        return Err(TilerError::BadRequest(format!(
            "{total_slots} bands across STAC epochs exceed the 15 output bands allowed without 'expression'"
        )));
    }

    let mut at = 0usize;
    let offsets: Vec<usize> = picked
        .iter()
        .map(|b| {
            let off = at;
            at += b.len();
            off
        })
        .collect();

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
                        TilerError::BadRequest(format!("asset 't{epoch}_{asset}' not in selections"))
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
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::stac::item::StacAssetMeta;

    fn make_item(id: &str, asset_names: &[&str]) -> Arc<StacItem> {
        let mut assets = BTreeMap::new();
        for &name in asset_names {
            assets.insert(
                name.to_string(),
                StacAssetMeta::cog(format!("https://example.com/{id}/{name}.tif")),
            );
        }
        Arc::new(StacItem {
            id: id.to_string(),
            bbox: Some([0.0, 0.0, 1.0, 1.0]),
            geometry: None,
            assets,
            cube_data_variables: Vec::new(),
            renders: BTreeMap::new(),
            item_rpc: None,
            rpc_sidecar_href: None,
        })
    }

    #[test]
    fn asset_spec_named_and_zarr_opts_defaults() {
        let spec = AssetSpec::named("B04");
        assert_eq!(spec.name, "B04");
        assert!(spec.bands.is_none());
        assert!(spec.expression.is_none());
        assert!(spec.variable.is_none());
        assert!(spec.group.is_none());
        assert!(spec.sel.is_empty());

        let zarr = StacZarrSlotOpts::default();
        assert!(zarr.variable.is_none());
        assert!(zarr.group.is_none());
        assert!(zarr.sel.is_empty());
        assert!(zarr.bidx_0based.is_none());
    }

    #[test]
    fn rejects_zero_and_too_many_epochs_and_accepts_bounds() {
        let err = plan_multi_epoch_stac(&[], &[AssetSpec::named("red")], &[], None, &[])
            .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("missing STAC items")),
            "unexpected error: {err:?}"
        );

        let too_many: Vec<Arc<StacItem>> = (1..=MAX_STAC_EPOCHS + 1)
            .map(|i| make_item(&format!("item-{i}"), &["red"]))
            .collect();
        let err = plan_multi_epoch_stac(&too_many, &[AssetSpec::named("red")], &[], None, &[])
            .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("too many STAC items")),
            "unexpected error: {err:?}"
        );

        // 1 epoch (lower bound) succeeds.
        let one = vec![make_item("item-1", &["red"])];
        let plan_one =
            plan_multi_epoch_stac(&one, &[AssetSpec::named("red")], &[], None, &[]).unwrap();
        assert_eq!(plan_one.referenced_epochs, vec![1]);
        assert_eq!(plan_one.qualified_names, vec!["t1:red"]);

        // MAX_STAC_EPOCHS (upper bound) succeeds.
        let max_items: Vec<Arc<StacItem>> = (1..=MAX_STAC_EPOCHS)
            .map(|i| make_item(&format!("item-{i}"), &["red"]))
            .collect();
        let plan_max =
            plan_multi_epoch_stac(&max_items, &[AssetSpec::named("red")], &[], None, &[]).unwrap();
        assert_eq!(plan_max.referenced_epochs, vec![1, 2, 3, 4]);
        assert_eq!(
            plan_max.qualified_names,
            vec!["t1:red", "t2:red", "t3:red", "t4:red"]
        );
    }

    #[test]
    fn rejects_empty_assets_without_epoch_tokens() {
        let items = vec![make_item("e1", &["red"]), make_item("e2", &["red"])];

        let err = plan_multi_epoch_stac(&items, &[], &[], None, &[]).unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("missing 'assets'")),
            "unexpected error: {err:?}"
        );

        // Constant expression contains no epoch tokens, so assets still cannot be inferred.
        let err = plan_multi_epoch_stac(&items, &[], &[], Some("1 + 2"), &[]).unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("missing 'assets'")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn plans_explicit_shared_assets_without_expression() {
        let items = vec![
            make_item("e1", &["red", "nir"]),
            make_item("e2", &["red", "nir"]),
        ];
        let assets = vec![AssetSpec::named("red"), AssetSpec::named("nir")];
        let plan = plan_multi_epoch_stac(&items, &assets, &[], None, &[]).unwrap();

        assert_eq!(plan.referenced_epochs, vec![1, 2]);
        assert_eq!(plan.footprint_mode, EpochFootprintMode::Intersection);
        assert_eq!(
            plan.qualified_names,
            vec!["t1:red", "t1:nir", "t2:red", "t2:nir"]
        );
        assert_eq!(plan.selections.len(), 4);
        assert_eq!(plan.selections[0].epoch_1based, 1);
        assert_eq!(plan.selections[0].asset_name, "red");
        assert_eq!(plan.selections[3].epoch_1based, 2);
        assert_eq!(plan.selections[3].asset_name, "nir");
    }

    #[test]
    fn infers_assets_from_expression_skips_unreferenced_epochs_and_deduplicates() {
        let items = vec![
            make_item("e1", &["red", "nir"]),
            make_item("e2", &["red", "nir"]),
            make_item("e3", &["red", "nir"]),
        ];
        let expr = "(t3_NIR - t3_Red) / (t3_nir + t3_RED) - (t1_nir - t1_red) / (t1_NIR + t1_red)";
        let plan = plan_multi_epoch_stac(&items, &[], &[], Some(expr), &[]).unwrap();

        // Epoch 2 is not referenced and must be skipped; referenced_epochs is sorted ascending.
        assert_eq!(plan.referenced_epochs, vec![1, 3]);
        assert_eq!(plan.footprint_mode, EpochFootprintMode::Intersection);
        assert_eq!(
            plan.qualified_names,
            vec!["t1:nir", "t1:red", "t3:nir", "t3:red"]
        );
        let bound = bind_multi_epoch_slots(&items, &plan, &[1, 1, 1, 1], Some(expr), false).unwrap();
        assert_eq!(
            bound.rewritten_expr.as_deref(),
            Some("(b3 - b4) / (b3 + b4) - (b1 - b2) / (b1 + b2)")
        );
    }

    #[test]
    fn infers_sole_asset_for_positional_tokens_and_rejects_ambiguous_or_empty_items() {
        // Single-asset epochs allow positional tokens without explicit assets.
        let single_asset_items = vec![make_item("e1", &["visual"]), make_item("e2", &["visual"])];
        let expr = "(t2_b1 + t2_b2) - (t1_b1 + t1_b2)";
        let plan = plan_multi_epoch_stac(&single_asset_items, &[], &[], Some(expr), &[]).unwrap();
        assert_eq!(plan.qualified_names, vec!["t1:visual", "t2:visual"]);
        let bound = bind_multi_epoch_slots(&single_asset_items, &plan, &[2, 2], Some(expr), false).unwrap();
        assert_eq!(
            bound.rewritten_expr.as_deref(),
            Some("(b3 + b4) - (b1 + b2)")
        );

        // Multi-asset epoch cannot resolve positional token without explicit `assets`.
        let ambiguous = vec![
            make_item("e1", &["visual"]),
            make_item("e2", &["red", "nir"]),
        ];
        let err =
            plan_multi_epoch_stac(&ambiguous, &[], &[], Some("t2_b1 - t1_b1"), &[]).unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("missing 'assets' for positional band token")),
            "unexpected error: {err:?}"
        );

        // Zero-asset epoch cannot resolve positional token either.
        let empty = vec![make_item("e1", &[])];
        let err = plan_multi_epoch_stac(&empty, &[], &[], Some("t1_b1"), &[]).unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("has 0 assets")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn expands_all_wildcard_deterministically_and_rejects_empty_resolution() {
        let items = vec![
            make_item("e1", &["nir", "blue", "red"]),
            make_item("e2", &["swir"]),
        ];
        let plan =
            plan_multi_epoch_stac(&items, &[AssetSpec::named(":all:")], &[], None, &[]).unwrap();
        // BTreeMap guarantees alphabetical ordering per epoch.
        assert_eq!(
            plan.qualified_names,
            vec!["t1:blue", "t1:nir", "t1:red", "t2:swir"]
        );
        assert!(plan.selections.iter().all(|s| s.zarr_opts.variable.is_none()));

        // `:all:` across items with no raster assets produces empty selections -> BadRequest.
        let empty_items = vec![make_item("e1", &[]), make_item("e2", &[])];
        let err =
            plan_multi_epoch_stac(&empty_items, &[AssetSpec::named(":all:")], &[], None, &[])
                .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("no STAC assets resolved")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn epoch_specific_asset_prefix_routing_and_literal_name_collision() {
        // Epoch-specific prefixes route each entry to its target epoch.
        let items = vec![make_item("e1", &["red"]), make_item("e2", &["nir"])];
        let assets = vec![AssetSpec::named("t1_red"), AssetSpec::named("t2_nir")];
        let plan =
            plan_multi_epoch_stac(&items, &assets, &[], Some("t2_nir - t1_red"), &[]).unwrap();
        assert_eq!(plan.qualified_names, vec!["t1:red", "t2:nir"]);
        let bound = bind_multi_epoch_slots(&items, &plan, &[1, 1], Some("t2_nir - t1_red"), false).unwrap();
        assert_eq!(bound.rewritten_expr.as_deref(), Some("b2 - b1"));

        // When every item literally has an asset named `t1_red`, treat it as a shared asset.
        let literal_items = vec![
            make_item("e1", &["t1_red", "red"]),
            make_item("e2", &["t1_red"]),
        ];
        let plan_lit = plan_multi_epoch_stac(
            &literal_items,
            &[AssetSpec::named("t1_red")],
            &[],
            None,
            &[],
        )
        .unwrap();
        assert_eq!(plan_lit.qualified_names, vec!["t1:t1_red", "t2:t1_red"]);

        // Out-of-range epoch prefix (`t3_red` with 2 items) falls back to shared lookup -> NotFound.
        let err =
            plan_multi_epoch_stac(&items, &[AssetSpec::named("t3_red")], &[], None, &[])
                .unwrap_err();
        assert!(
            matches!(err, TilerError::NotFound(ref msg) if msg.contains("t3_red")),
            "unexpected error: {err:?}"
        );

        // Epoch-specific entry only for epoch 2 while expression only references epoch 1 -> empty selections.
        let err = plan_multi_epoch_stac(
            &items,
            &[AssetSpec::named("t2_nir")],
            &[],
            Some("t1_b1"),
            &[],
        )
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("no STAC assets resolved")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn band_selection_precedence_own_expr_and_zarr_opts() {
        let items = vec![make_item("e1", &["red", "nir"])];

        // 1. `entry.bands` wins over `asset_bidx_by_name` and `top_bidx`; Zarr opts & own_expr propagate.
        let spec = AssetSpec {
            name: "red".into(),
            bands: Some(vec![3, 1]),
            expression: Some("b1 * 0.0001".into()),
            variable: Some("reflectance".into()),
            group: Some("measurements".into()),
            sel: vec!["time=2025-01-01".into()],
        };
        let by_name = vec![("red".to_string(), vec![2])];
        let plan = plan_multi_epoch_stac(&items, &[spec], &by_name, None, &[4]).unwrap();
        let sel = &plan.selections[0];
        assert_eq!(sel.explicit_bidx, Some(vec![3, 1]));
        assert_eq!(sel.own_expr.as_deref(), Some("b1 * 0.0001"));
        assert_eq!(sel.zarr_opts.variable.as_deref(), Some("reflectance"));
        assert_eq!(sel.zarr_opts.group.as_deref(), Some("measurements"));
        assert_eq!(sel.zarr_opts.sel, vec!["time=2025-01-01"]);
        assert_eq!(sel.zarr_opts.bidx_0based, Some(2));

        // 2. `asset_bidx_by_name` wins over `top_bidx` when `entry.bands` is None, and feeds `bidx_0based`.
        let plan = plan_multi_epoch_stac(
            &items,
            &[AssetSpec::named("red")],
            &by_name,
            None,
            &[4],
        )
        .unwrap();
        assert_eq!(plan.selections[0].explicit_bidx, Some(vec![2]));
        assert_eq!(plan.selections[0].zarr_opts.bidx_0based, Some(1));

        // 3. `top_bidx` applies when `asset_entries.len() == 1` and neither higher source is set.
        let plan =
            plan_multi_epoch_stac(&items, &[AssetSpec::named("red")], &[], None, &[1]).unwrap();
        assert_eq!(plan.selections[0].explicit_bidx, Some(vec![1]));
        assert_eq!(plan.selections[0].zarr_opts.bidx_0based, Some(0));

        // 4. `top_bidx` also applies when `asset_entries` is empty (inferred from expr),
        //    while `zarr_opts` stays default because no `AssetSpec` entry was provided.
        let plan = plan_multi_epoch_stac(&items, &[], &[], Some("t1_red_b2"), &[2]).unwrap();
        assert_eq!(plan.selections[0].explicit_bidx, Some(vec![2]));
        assert_eq!(plan.selections[0].zarr_opts.bidx_0based, None);
        let bound = bind_multi_epoch_slots(&items, &plan, &[2], Some("t1_red_b2"), false).unwrap();
        assert_eq!(bound.rewritten_expr.as_deref(), Some("b1"));

        // 5. `top_bidx` does NOT apply when `asset_entries.len() > 1`.
        let multi = vec![AssetSpec::named("red"), AssetSpec::named("nir")];
        let plan = plan_multi_epoch_stac(&items, &multi, &[], None, &[2]).unwrap();
        assert!(plan.selections[0].explicit_bidx.is_none());
        assert!(plan.selections[1].explicit_bidx.is_none());
        assert_eq!(plan.selections[0].zarr_opts.bidx_0based, None);

        // 6. Band 0 saturates cleanly to 0 for `bidx_0based`.
        let zero_band = AssetSpec {
            name: "red".into(),
            bands: Some(vec![0]),
            ..Default::default()
        };
        let plan = plan_multi_epoch_stac(&items, &[zero_band], &[], None, &[]).unwrap();
        assert_eq!(plan.selections[0].zarr_opts.bidx_0based, Some(0));
    }

    #[test]
    fn rewrites_explicit_bidx_asset_bands_and_rejects_unselected_band() {
        let items = vec![make_item("e1", &["visual"]), make_item("e2", &["visual"])];
        let assets = vec![
            AssetSpec {
                name: "t1_visual".into(),
                bands: Some(vec![4, 2]),
                ..Default::default()
            },
            AssetSpec {
                name: "t2_visual".into(),
                bands: Some(vec![3, 1]),
                ..Default::default()
            },
        ];

        // Slots: t1_visual_b4 -> b1, t1_visual_b2 -> b2, t2_visual_b3 -> b3, t2_visual_b1/t2_visual -> b4.
        let expr = "t1_visual_b4 + t1_visual_b2 + t2_visual_b3 + t2_visual";
        let plan = plan_multi_epoch_stac(&items, &assets, &[], Some(expr), &[]).unwrap();
        let bound = bind_multi_epoch_slots(&items, &plan, &[4, 4], Some(expr), false).unwrap();
        assert_eq!(bound.rewritten_expr.as_deref(), Some("b1 + b2 + b3 + b4"));

        // Requesting a band not present in `explicit_bidx` returns BadRequest.
        let err = plan_multi_epoch_stac(
            &items,
            &assets,
            &[],
            Some("t1_visual_b1 + t2_visual_b3"),
            &[],
        )
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("is not selected in |bidx=")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn rewrites_positional_bands_for_single_and_multi_asset_epochs() {
        // Single multi-band asset per epoch: positional band indexes within the asset's bands.
        let single_items = vec![make_item("e1", &["rgb"]), make_item("e2", &["rgb"])];
        let single_assets = vec![AssetSpec {
            name: "rgb".into(),
            bands: Some(vec![1, 2]),
            ..Default::default()
        }];
        let single_expr = "t1_b1 + t1_b2 + t2_b1 + t2_b2";
        let plan = plan_multi_epoch_stac(&single_items, &single_assets, &[], Some(single_expr), &[]).unwrap();
        let bound = bind_multi_epoch_slots(&single_items, &plan, &[3, 3], Some(single_expr), false).unwrap();
        assert_eq!(bound.rewritten_expr.as_deref(), Some("b1 + b2 + b3 + b4"));

        // Multiple assets per epoch with heterogeneous band counts (2 + 1 = 3 bands per epoch):
        // positional bands bind once post-open across expanded slots, so `t1_b3` resolves to nir.
        let multi_items = vec![
            make_item("e1", &["rgb", "nir"]),
            make_item("e2", &["rgb", "nir"]),
        ];
        let multi_assets = vec![
            AssetSpec {
                name: "rgb".into(),
                bands: Some(vec![1, 2]),
                ..Default::default()
            },
            AssetSpec::named("nir"),
        ];
        let multi_expr = "t1_b1 + t1_b2 + t1_b3 + t2_b1 + t2_b3";
        let plan = plan_multi_epoch_stac(&multi_items, &multi_assets, &[], Some(multi_expr), &[]).unwrap();
        let bound = bind_multi_epoch_slots(&multi_items, &plan, &[3, 1, 3, 1], Some(multi_expr), false).unwrap();
        assert_eq!(bound.rewritten_expr.as_deref(), Some("b1 + b2 + b3 + b4 + b6"));

        // Out-of-range positional band for multi-asset epoch -> BadRequest during post-open bind.
        let oob_expr = "t1_b4 - t2_b1";
        let oob_plan = plan_multi_epoch_stac(&multi_items, &multi_assets, &[], Some(oob_expr), &[]).unwrap();
        let err = bind_multi_epoch_slots(&multi_items, &oob_plan, &[3, 1, 3, 1], Some(oob_expr), false).unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("out of range")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn classifies_footprint_mode_intersection_vs_union_and_validates_expr_syntax() {
        let items = vec![make_item("e1", &["red"]), make_item("e2", &["red"])];
        let assets = vec![AssetSpec::named("red")];

        let inter =
            plan_multi_epoch_stac(&items, &assets, &[], Some("t2_red - t1_red"), &[]).unwrap();
        assert_eq!(inter.footprint_mode, EpochFootprintMode::Intersection);

        let union_expr = "where(t1_red > 0, t1_red, t2_red)";
        let union = plan_multi_epoch_stac(&items, &assets, &[], Some(union_expr), &[]).unwrap();
        assert_eq!(union.footprint_mode, EpochFootprintMode::Union);
        let bound = bind_multi_epoch_slots(&items, &union, &[1, 1], Some(union_expr), false).unwrap();
        assert_eq!(bound.rewritten_expr.as_deref(), Some("where(b1 > 0, b1, b2)"));

        // Multi-part semicolon expression where any part uses `where(...)` upgrades to Union.
        let multi_part = plan_multi_epoch_stac(
            &items,
            &assets,
            &[],
            Some("t1_red; where(t2_red > 0, t2_red, t1_red)"),
            &[],
        )
        .unwrap();
        assert_eq!(multi_part.footprint_mode, EpochFootprintMode::Union);

        // Invalid syntax fails before returning a plan.
        let err = plan_multi_epoch_stac(&items, &assets, &[], Some("t1_red +"), &[]).unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "{err:?}");
    }

    #[test]
    fn rejects_missing_unincluded_unqualified_and_invalid_band_tokens() {
        let items = vec![
            make_item("e1", &["red", "nir"]),
            make_item("e2", &["red"]),
        ];

        // Shared asset missing in epoch 2 -> NotFound.
        let err =
            plan_multi_epoch_stac(&items, &[AssetSpec::named("nir")], &[], None, &[]).unwrap_err();
        assert!(
            matches!(err, TilerError::NotFound(ref msg) if msg.contains("not found in epoch t2")),
            "unexpected error: {err:?}"
        );

        // Expression references an asset that exists on the item but wasn't included in `assets`.
        let err = plan_multi_epoch_stac(
            &items,
            &[AssetSpec::named("red")],
            &[],
            Some("t1_nir - t1_red"),
            &[],
        )
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("not included in 'assets'")),
            "unexpected error: {err:?}"
        );

        // Expression references an epoch outside `1..=items.len()`.
        let err = plan_multi_epoch_stac(
            &items,
            &[AssetSpec::named("red")],
            &[],
            Some("t3_red - t1_red"),
            &[],
        )
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "{err:?}");

        let err = plan_multi_epoch_stac(
            &items,
            &[AssetSpec::named("red")],
            &[],
            Some("t0_red"),
            &[],
        )
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "{err:?}");

        // Unqualified bare band or asset identifier -> BadRequest.
        let err = plan_multi_epoch_stac(
            &items,
            &[AssetSpec::named("red")],
            &[],
            Some("b1 + t1_red"),
            &[],
        )
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("must qualify band")),
            "unexpected error: {err:?}"
        );

        let err = plan_multi_epoch_stac(
            &items,
            &[AssetSpec::named("red")],
            &[],
            Some("red + t1_red"),
            &[],
        )
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("must qualify asset")),
            "unexpected error: {err:?}"
        );

        // Zero band index in asset or positional token -> BadRequest.
        let err = plan_multi_epoch_stac(
            &items,
            &[AssetSpec::named("red")],
            &[],
            Some("t1_red_b0"),
            &[],
        )
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("must be >= 1")),
            "unexpected error: {err:?}"
        );

        let err = plan_multi_epoch_stac(
            &items,
            &[AssetSpec::named("red")],
            &[],
            Some("t1_b0"),
            &[],
        )
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("must be >= 1")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn enforces_max_stac_expr_slots_boundary() {
        // 4 epochs * 4 assets = 16 slots (exact MAX_STAC_EXPR_SLOTS) succeeds.
        let items: Vec<Arc<StacItem>> = (1..=4)
            .map(|i| make_item(&format!("e{i}"), &["a", "b", "c", "d", "e"]))
            .collect();
        let four_assets = vec![
            AssetSpec::named("a"),
            AssetSpec::named("b"),
            AssetSpec::named("c"),
            AssetSpec::named("d"),
        ];
        let plan = plan_multi_epoch_stac(&items, &four_assets, &[], None, &[]).unwrap();
        assert_eq!(plan.selections.len(), MAX_STAC_EXPR_SLOTS);

        // 4 epochs * 5 assets = 20 slots > MAX_STAC_EXPR_SLOTS fails.
        let mut five_assets = four_assets;
        five_assets.push(AssetSpec::named("e"));
        let err = plan_multi_epoch_stac(&items, &five_assets, &[], None, &[]).unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("too many STAC slots across epochs")),
            "unexpected error: {err:?}"
        );

        // Multi-band explicit_bidx counts toward slot budget: 2 * 8 = 16 passes, 2 * 9 = 18 fails.
        let two_items = vec![make_item("e1", &["cube"]), make_item("e2", &["cube"])];
        let eight_bands = vec![AssetSpec {
            name: "cube".into(),
            bands: Some((1..=8).collect()),
            ..Default::default()
        }];
        plan_multi_epoch_stac(&two_items, &eight_bands, &[], None, &[]).unwrap();

        let nine_bands = vec![AssetSpec {
            name: "cube".into(),
            bands: Some((1..=9).collect()),
            ..Default::default()
        }];
        let err = plan_multi_epoch_stac(&two_items, &nine_bands, &[], None, &[]).unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(ref msg) if msg.contains("too many STAC slots across epochs (18; max 16)")),
            "unexpected error: {err:?}"
        );
    }
}
