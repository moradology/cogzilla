//! Pure STAC expression stacking, band-token substitution, and bbox rendering helpers.

use crate::array_type::ArrayRule;
use crate::error::TilerError;
use crate::stac::item::{rewrite_stac_expr_to, rewrite_stac_expr_with};
pub use crate::stac::server_helpers::{
    expression_parts, names_in_expression, substitute_band_tokens,
};
use cogzilla_raster::SampleType;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::Arc;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use bytes::Bytes;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::OpenedCog;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_kernel::{OutputFormat, ResampleMode};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_proj::CrsModel;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::bbox::{render_crs_bbox_style_with_ortho, render_native_preview_style};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::block_store::CogBlockStore;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::cog::TilerContext;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::plan::RenderStyle;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::ortho::OrthoOptions;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::stac::multi_asset::{
    render_mixed_raster_bbox_with_ortho, render_multi_asset_bbox_with_ortho,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::stac::native_assets::NativeStacAsset;

/// How many times each of `names` came before it in `names`.
pub fn occurrences(names: &[String]) -> Vec<usize> {
    names
        .iter()
        .enumerate()
        .map(|(i, n)| names[..i].iter().filter(|m| *m == n).count())
        .collect()
}

pub use crate::algorithm_math::compose_over_results;

/// Output of [`expand_stac_asset_bidx_plan`] describing how to update query state and expand slots.
#[derive(Debug)]
pub struct StacAssetExpansionPlan {
    pub expr_raw: Option<String>,
    pub clear_asset_exprs: bool,
    pub clear_asset_bidx: bool,
    pub clear_bidx: bool,
    pub override_bidx: Option<Vec<u16>>,
    pub band_math_type: Option<SampleType>,
    /// If `Some`, each `(asset_idx, band_1based)` produces one expanded slot.
    pub expanded_slots: Option<Vec<(usize, u16)>>,
}

/// Pure planning core for STAC asset stacking, per-asset `|bidx=`/`|expression=` folding,
/// and request expression rewriting.
#[allow(clippy::too_many_arguments)]
pub fn expand_stac_asset_bidx_plan(
    names: &[String],
    band_counts: &[u16],
    sample_types: &[SampleType],
    options: &[(Option<String>, Option<Vec<u16>>)],
    original_expr: Option<String>,
    rewritten: Option<String>,
    asset_as_band: bool,
    unscale: bool,
    bidx_empty: bool,
    read_names: bool,
) -> Result<StacAssetExpansionPlan, TilerError> {
    let mut expr_raw = rewritten;
    let named = read_names
        && original_expr
            .as_deref()
            .is_some_and(|expr| names_in_expression(expr, names));
    let mut picked: Vec<Vec<u16>> = Vec::with_capacity(names.len());
    for ((name, &nb), (own, sel)) in names.iter().zip(band_counts).zip(options) {
        let bands: Vec<u16> = match (own, sel) {
            (Some(_), _) | (None, None) => (1..=nb).collect(),
            (None, Some(sel)) => {
                if let Some(&b) = sel.iter().find(|&&b| b == 0 || b > nb) {
                    return Err(TilerError::BadRequest(format!(
                        "band {b} out of range for asset '{name}' (dataset has {nb} bands)"
                    )));
                }
                sel.clone()
            }
        };
        let gives = own.as_deref().map_or(bands.len(), |o| expression_parts(o).count());
        if asset_as_band && gives != 1 {
            return Err(TilerError::BadRequest(format!(
                "Can't use `asset_as_band` for multibands asset ('{name}' gives {gives} bands)"
            )));
        }
        picked.push(bands);
    }

    let band_math_type = if options.iter().any(|(own, _)| own.is_some()) {
        let own: Vec<Option<String>> = options.iter().map(|(own, _)| own.clone()).collect();
        ArrayRule::Math { unscale }.staged_kind(sample_types, &own, expr_raw.as_deref().unwrap_or(""))
    } else {
        None
    };

    let (mut clear_asset_exprs, mut clear_asset_bidx, mut clear_bidx, mut override_bidx) =
        (false, false, false, None);

    if names.len() == 1 {
        match &options[0] {
            (Some(own), _) => {
                let results: Vec<String> = expression_parts(own).map(str::to_string).collect();
                expr_raw = Some(match expr_raw.take() {
                    None => own.clone(),
                    Some(request) => compose_over_results(&request, &results)?,
                });
                clear_asset_exprs = true;
                clear_asset_bidx = true;
                clear_bidx = true;
            }
            (None, Some(sel)) => match original_expr.as_deref() {
                Some(expr) if expr_raw.is_some() => {
                    let read = if read_names { names } else { &[] };
                    expr_raw = Some(rewrite_stac_expr_with(
                        expr,
                        read,
                        |_, name, band| match band {
                            Some(k) if sel.iter().any(|&b| usize::from(b) == k) => Ok(k),
                            Some(k) => Err(TilerError::BadRequest(format!(
                                "band {k} of asset '{name}' is not read"
                            ))),
                            None => Ok(sel.first().map_or(1, |&b| usize::from(b))),
                        },
                        |k| match sel.get(k.wrapping_sub(1)) {
                            Some(&b) => Ok(Some(usize::from(b))),
                            None => Err(TilerError::BadRequest(format!(
                                "band {k} out of range for asset '{}' ({} bands chosen)",
                                names[0], sel.len()
                            ))),
                        },
                    )?);
                }
                _ if bidx_empty => override_bidx = Some(sel.clone()),
                _ => {}
            },
            _ => {}
        }
        return Ok(StacAssetExpansionPlan {
            expr_raw, clear_asset_exprs, clear_asset_bidx, clear_bidx, override_bidx,
            band_math_type, expanded_slots: None,
        });
    }

    let mut at = 0usize;
    let offsets: Vec<usize> = picked.iter().map(|b| { let f = at; at += b.len(); f }).collect();
    if options.iter().any(|(own, _)| own.is_some()) {
        if named {
            return Err(TilerError::BadRequest(
                "an expression over the results of the assets' own band math takes b1..bn, not asset names"
                    .into(),
            ));
        }
        let mut results: Vec<String> = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let count = picked[i].len();
            match &options[i].0 {
                Some(own) => {
                    for part in expression_parts(own) {
                        let mut beyond = None;
                        let shifted = substitute_band_tokens(part, |j| {
                            if (1..=count).contains(&j) {
                                Some(format!("b{}", offsets[i] + j))
                            } else {
                                beyond.get_or_insert(j);
                                None
                            }
                        });
                        if let Some(j) = beyond {
                            return Err(TilerError::BadRequest(format!(
                                "band {j} out of range for asset '{name}' (dataset has {count} bands)"
                            )));
                        }
                        results.push(shifted);
                    }
                }
                None => results.extend((1..=count).map(|k| format!("b{}", offsets[i] + k))),
            }
        }
        expr_raw = Some(match expr_raw.take() {
            None => results.join(";"),
            Some(request) => compose_over_results(&request, &results)?,
        });
        clear_asset_exprs = true;
        clear_bidx = true;
    } else if named
        && let Some(expr) = original_expr
    {
        expr_raw = Some(rewrite_stac_expr_to(&expr, names, |asset, name, band| {
            let at = asset - 1;
            let place = match band {
                None => Some(0),
                Some(k) => picked[at].iter().position(|&b| usize::from(b) == k),
            };
            place.map(|p| offsets[at] + p + 1).ok_or_else(|| {
                TilerError::BadRequest(format!(
                    "band {} of asset '{name}' is not read",
                    band.unwrap_or(0)
                ))
            })
        })?);
    }

    if picked.iter().all(|bands| bands.as_slice() == [1]) {
        return Ok(StacAssetExpansionPlan {
            expr_raw, clear_asset_exprs, clear_asset_bidx, clear_bidx, override_bidx,
            band_math_type, expanded_slots: None,
        });
    }
    let slots: usize = picked.iter().map(Vec::len).sum();
    if slots > 16 {
        return Err(TilerError::BadRequest(format!(
            "{slots} bands over the assets are more than the 16 read at once; choose bands with `|bidx=`"
        )));
    }
    if expr_raw.is_none() && (bidx_empty || clear_bidx) && slots > 15 {
        return Err(TilerError::BadRequest(format!(
            "{slots} bands over the assets are more than the 15 an answer holds; choose bands with `|bidx=` or `expression`"
        )));
    }
    let expanded_slots = picked
        .into_iter()
        .enumerate()
        .flat_map(|(idx, bands)| bands.into_iter().map(move |b| (idx, b)))
        .collect();
    Ok(StacAssetExpansionPlan {
        expr_raw, clear_asset_exprs, clear_asset_bidx, clear_bidx, override_bidx,
        band_math_type, expanded_slots: Some(expanded_slots),
    })
}

/// Build `(description, expr_part)` pairs for STAC statistics band math, preserving verbatim
/// asset names before substituting positional `bN` tokens.
pub fn describe_stac_stats_expr_parts(
    names: &[String],
    stack_names: Vec<String>,
    orig_expr_raw: Option<&str>,
    expanded_expr: &str,
    on_stac: bool,
) -> Result<Vec<(String, String)>, TilerError> {
    let parts: Vec<&str> = expression_parts(expanded_expr).collect();
    if parts.len() > 16 {
        return Err(TilerError::BadRequest(
            "expression exceeds max 16 semicolon-separated outputs".into(),
        ));
    }
    let descriptions: Vec<String> = match orig_expr_raw {
        Some(request) => {
            let mut sorted_names: Vec<&str> = names.iter().map(String::as_str).collect();
            sorted_names.sort_by_key(|b| std::cmp::Reverse(b.len()));
            expression_parts(request)
                .map(|part| {
                    let sub_tokens = |s: &str| {
                        substitute_band_tokens(s, |k| stack_names.get(k.wrapping_sub(1)).cloned())
                    };
                    if on_stac && !sorted_names.is_empty() {
                        let bytes = part.as_bytes();
                        let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
                        let mut out = String::with_capacity(part.len());
                        let (mut seg_start, mut i) = (0usize, 0usize);
                        while i < bytes.len() {
                            let at_start = i == 0 || !is_ident(bytes[i - 1]);
                            let matched = at_start.then(|| {
                                sorted_names.iter().copied().find(|name| {
                                    part[i..].starts_with(name)
                                        && !bytes.get(i + name.len()).is_some_and(|&c| is_ident(c))
                                })
                            }).flatten();
                            if let Some(name) = matched {
                                out.push_str(&sub_tokens(&part[seg_start..i]));
                                out.push_str(name);
                                i += name.len();
                                seg_start = i;
                            } else {
                                i += part[i..].chars().next().map_or(1, char::len_utf8);
                            }
                        }
                        out.push_str(&sub_tokens(&part[seg_start..]));
                        out
                    } else {
                        sub_tokens(part)
                    }
                })
                .collect()
        }
        None => stack_names,
    };
    Ok(parts
        .iter()
        .enumerate()
        .map(|(idx, part)| {
            (
                descriptions.get(idx).cloned().unwrap_or_else(|| (*part).to_string()),
                (*part).to_string(),
            )
        })
        .collect())
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub async fn render_stac_raster_bbox_opt_with_ortho<S: CogBlockStore + crate::stac::ZarrByteStore>(
    tiler: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    slot_bands: Option<&[u16]>,
    req: &crate::bbox::BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    if assets.iter().all(|a| matches!(a, NativeStacAsset::Cog(_))) {
        let cogs: Vec<Arc<OpenedCog>> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        return render_stac_bbox_opt_with_ortho(tiler, &cogs, slot_bands, req).await;
    }
    let tiler_assets: Vec<crate::stac::StacRasterAsset<Arc<S>>> =
        assets.iter().map(NativeStacAsset::to_tiler_asset).collect();
    render_mixed_raster_bbox_with_ortho(tiler, &tiler_assets, req, slot_bands).await
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub async fn render_stac_bbox_opt_with_ortho<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    req: &crate::bbox::BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    if let Some(ab) = slot_bands {
        render_multi_asset_bbox_with_ortho(tiler, cogs, ab, req).await
    } else if req.native_preview {
        render_native_preview_style(
            tiler,
            cogs,
            req.bbox,
            req.width,
            req.height,
            req.style,
            req.resample,
            req.format,
            req.nodata_override,
            req.custom_lut,
            req.color_formula,
            req.return_mask,
            req.unscale,
        )
        .await
    } else {
        render_crs_bbox_style_with_ortho(
            tiler,
            cogs,
            req.bbox,
            req.dst_crs,
            req.width,
            req.height,
            req.poly_mask,
            req.style,
            req.resample,
            req.format,
            req.nodata_override,
            req.custom_lut,
            req.color_formula,
            req.return_mask,
            req.unscale,
            req.ortho,
        )
        .await
    }
}

/// Render a single-epoch STAC spatial/DEM algorithm preview for `GET /stac/statistics`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
pub async fn eval_single_epoch_spatial_alg_stats_native<S: CogBlockStore + crate::stac::ZarrByteStore>(
    tiler: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
    all_cog: bool,
    dem_slots: Option<&[u16]>,
    bands: &RenderStyle,
    bbox: [f64; 4],
    out_w: u32,
    out_h: u32,
    resample: ResampleMode,
    nodata: Option<f64>,
    unscale: bool,
    alg_name: &str,
    stats_opts: &cogzilla_zonal::StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    if all_cog
        && dem_slots.is_none()
        && crate::stac::server_ops::is_single_band_fast_stats(bands)
    {
        let cogs: Vec<_> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        let default_ortho = OrthoOptions::default();
        let stat = crate::bbox::render_native_preview_stats_style(
            tiler,
            &cogs,
            &crate::bbox::BboxStatsRequest {
                bbox,
                width: out_w,
                height: out_h,
                poly_mask: None,
                style: bands,
                resample,
                nodata_override: nodata,
                unscale,
                description: alg_name,
                stats_opts,
                ortho: &default_ortho,
            },
        )
        .await?;
        return Ok(serde_json::json!({ "b1": stat }));
    }
    let default_ortho = OrthoOptions::default();
    let raw = render_stac_raster_bbox_opt_with_ortho(
        tiler,
        assets,
        dem_slots,
        &crate::bbox::BboxRenderRequest {
            bbox,
            dst_crs: &CrsModel::Geographic,
            native_preview: true,
            width: out_w,
            height: out_h,
            poly_mask: None,
            style: bands,
            resample,
            format: OutputFormat::RawF32,
            nodata_override: nodata,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
            unscale,
            ortho: &default_ortho,
        },
    )
    .await?;
    Ok(crate::stac::server_helpers::raw_f32_planes_to_stats_map(
        tiler, &raw, (out_w as usize) * (out_h as usize), alg_name, stats_opts,
    ))
}

/// Union WGS84 bounds across `assets` (fallback when single STAC item has no `bbox`).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub fn union_assets_wgs84_bounds<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    assets: &[NativeStacAsset<S>],
) -> Option<[f64; 4]> {
    let default_ortho = OrthoOptions::default();
    let mut acc = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for asset in assets {
        if let Ok(b) = asset.wgs84_bounds_with_ortho(tiler, &default_ortho) {
            acc = [acc[0].min(b[0]), acc[1].min(b[1]), acc[2].max(b[2]), acc[3].max(b[3])];
        }
    }
    acc.iter().all(|v| v.is_finite()).then_some(acc)
}

#[cfg(test)]
mod tests {
    use cogzilla_raster::SampleType;

    use super::{
        describe_stac_stats_expr_parts, expand_stac_asset_bidx_plan, occurrences,
    };
    use crate::error::TilerError;

    fn strs(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn assert_bad_request(err: TilerError, expected_substr: &str) {
        match err {
            TilerError::BadRequest(msg) => assert!(
                msg.contains(expected_substr),
                "expected BadRequest containing {expected_substr:?}, got {msg:?}"
            ),
            other => panic!("expected BadRequest({expected_substr:?}), got {other:?}"),
        }
    }

    #[test]
    fn occurrences_counts_prior_duplicates() {
        assert_eq!(occurrences(&[]), Vec::<usize>::new());
        assert_eq!(occurrences(&strs(&["solo"])), vec![0]);
        assert_eq!(occurrences(&strs(&["red", "green", "blue"])), vec![0, 0, 0]);
        assert_eq!(
            occurrences(&strs(&["a", "b", "a", "c", "a", "b"])),
            vec![0, 0, 1, 0, 2, 1]
        );
    }

    #[test]
    fn single_asset_passthrough_without_options() {
        let names = strs(&["rgb"]);
        let plan = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(None, None)],
            Some("b1 + b2".into()),
            Some("b1 + b2".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap();

        assert_eq!(plan.expr_raw.as_deref(), Some("b1 + b2"));
        assert!(!plan.clear_asset_exprs);
        assert!(!plan.clear_asset_bidx);
        assert!(!plan.clear_bidx);
        assert_eq!(plan.override_bidx, None);
        assert_eq!(plan.band_math_type, None);
        assert_eq!(plan.expanded_slots, None);
    }

    #[test]
    fn single_asset_bidx_sets_override_only_when_bidx_empty_and_no_rewritten_expr() {
        let names = strs(&["rgb"]);
        let opts = [(None, Some(vec![3, 1]))];

        // No expression + bidx_empty=true -> override_bidx populated.
        let plan = expand_stac_asset_bidx_plan(
            &names,
            &[4],
            &[SampleType::Uint16],
            &opts,
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan.expr_raw, None);
        assert_eq!(plan.override_bidx, Some(vec![3, 1]));
        assert!(!plan.clear_asset_exprs);
        assert!(!plan.clear_asset_bidx);
        assert!(!plan.clear_bidx);
        assert_eq!(plan.expanded_slots, None);

        // No expression + bidx_empty=false -> caller's bidx is preserved (override_bidx is None).
        let plan_nonempty = expand_stac_asset_bidx_plan(
            &names,
            &[4],
            &[SampleType::Uint16],
            &opts,
            None,
            None,
            false,
            false,
            false,
            true,
        )
        .unwrap();
        assert_eq!(plan_nonempty.override_bidx, None);

        // original_expr present but rewritten is None -> still takes the override_bidx branch.
        let plan_unrewritten = expand_stac_asset_bidx_plan(
            &names,
            &[4],
            &[SampleType::Uint16],
            &opts,
            Some("rgb".into()),
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan_unrewritten.override_bidx, Some(vec![3, 1]));
    }

    #[test]
    fn single_asset_bidx_rewrites_named_and_positional_expressions() {
        let names = strs(&["visual"]);
        let opts = [(None, Some(vec![3, 1]))];

        // Named asset with explicit band suffix + bare asset name (maps to sel[0] = 3).
        let plan = expand_stac_asset_bidx_plan(
            &names,
            &[4],
            &[SampleType::Uint8],
            &opts,
            Some("(visual_b3 - visual_b1) / visual".into()),
            Some("(b3 - b1) / b1".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan.expr_raw.as_deref(), Some("(b3 - b1) / b3"));
        assert_eq!(plan.override_bidx, None);

        // Positional tokens map through sel (b1 -> b3, b2 -> b1).
        let plan_pos = expand_stac_asset_bidx_plan(
            &names,
            &[4],
            &[SampleType::Uint8],
            &opts,
            Some("b1 + b2".into()),
            Some("b1 + b2".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan_pos.expr_raw.as_deref(), Some("b3 + b1"));

        // read_names=false disables asset-name lookup but still maps positional bK through sel.
        let plan_no_names = expand_stac_asset_bidx_plan(
            &names,
            &[4],
            &[SampleType::Uint8],
            &opts,
            Some("b2 - b1".into()),
            Some("b2 - b1".into()),
            false,
            false,
            true,
            false,
        )
        .unwrap();
        assert_eq!(plan_no_names.expr_raw.as_deref(), Some("b1 - b3"));

        // Named band not included in sel -> BadRequest.
        let err_unread = expand_stac_asset_bidx_plan(
            &names,
            &[4],
            &[SampleType::Uint8],
            &opts,
            Some("visual_b2 + visual_b1".into()),
            Some("b2 + b1".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err_unread, "band 2 of asset 'visual' is not read");

        // Positional band out of range of chosen sel -> BadRequest.
        let err_pos = expand_stac_asset_bidx_plan(
            &names,
            &[4],
            &[SampleType::Uint8],
            &opts,
            Some("b3".into()),
            Some("b3".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err_pos, "band 3 out of range for asset 'visual' (2 bands chosen)");
    }

    #[test]
    fn single_asset_own_expression_standalone_and_composed() {
        let names = strs(&["rgb"]);

        // Standalone asset expression (no request expression).
        let plan = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(Some("b1 + b2".into()), None)],
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan.expr_raw.as_deref(), Some("b1 + b2"));
        assert!(plan.clear_asset_exprs);
        assert!(plan.clear_asset_bidx);
        assert!(plan.clear_bidx);
        assert_eq!(plan.override_bidx, None);
        assert_eq!(plan.band_math_type, Some(SampleType::Int32));
        assert_eq!(plan.expanded_slots, None);

        // Unscaled promotes Uint8 math to Float32.
        let plan_unscaled = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(Some("b1 + b2".into()), None)],
            None,
            None,
            false,
            true,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan_unscaled.band_math_type, Some(SampleType::Float32));

        // Request expression composed over multi-output asset expression.
        // Also verifies `own` takes precedence over `sel` (out-of-range sel is ignored when own is Some).
        let composed = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(Some("b1 + b2; b3 - b1".into()), Some(vec![99]))],
            Some("b2 / b1".into()),
            Some("b2 / b1".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(composed.expr_raw.as_deref(), Some("(b3 - b1) / (b1 + b2)"));
        assert!(composed.clear_asset_exprs);
        assert!(composed.clear_asset_bidx);
        assert!(composed.clear_bidx);
        assert_eq!(composed.band_math_type, Some(SampleType::Float64));

        // Out-of-range result reference in request expression -> BadRequest.
        let err = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(Some("b1; b2".into()), None)],
            Some("b3".into()),
            Some("b3".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err, "band 3 out of range (2 bands)");
    }

    #[test]
    fn bidx_out_of_range_errors() {
        let names = strs(&["rgb"]);

        let err_zero = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(None, Some(vec![0]))],
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err_zero, "band 0 out of range for asset 'rgb' (dataset has 3 bands)");

        let err_high = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(None, Some(vec![1, 4]))],
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err_high, "band 4 out of range for asset 'rgb' (dataset has 3 bands)");
    }

    #[test]
    fn asset_as_band_validation() {
        let names = strs(&["a"]);

        // Single-band asset -> ok.
        assert!(expand_stac_asset_bidx_plan(
            &names,
            &[1],
            &[SampleType::Uint8],
            &[(None, None)],
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .is_ok());

        // Multi-band asset narrowed to 1 band via |bidx= -> ok.
        assert!(expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(None, Some(vec![2]))],
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .is_ok());

        // Multi-band asset reduced to 1 output via |expression= -> ok.
        assert!(expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(Some("b1 + b2".into()), None)],
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .is_ok());

        // Multi-band asset with no bidx/expression -> BadRequest.
        let err_multi = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(None, None)],
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(
            err_multi,
            "Can't use `asset_as_band` for multibands asset ('a' gives 3 bands)",
        );

        // Multi-band asset selecting 2 bands via |bidx= -> BadRequest.
        let err_two = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(None, Some(vec![1, 2]))],
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err_two, "'a' gives 2 bands");

        // Multi-output |expression= -> BadRequest.
        let err_expr = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(Some("b1; b2".into()), None)],
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err_expr, "'a' gives 2 bands");

        // Empty |bidx= -> gives 0 bands -> BadRequest.
        let err_empty = expand_stac_asset_bidx_plan(
            &names,
            &[3],
            &[SampleType::Uint8],
            &[(None, Some(vec![]))],
            None,
            None,
            true,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err_empty, "'a' gives 0 bands");
    }

    #[test]
    fn multi_asset_single_band_fast_path_skips_slot_expansion() {
        let names = strs(&["red", "green", "blue"]);
        let plan = expand_stac_asset_bidx_plan(
            &names,
            &[1, 1, 1],
            &[SampleType::Uint16; 3],
            &[(None, None), (None, None), (None, None)],
            None,
            Some("b1 + b2".into()),
            true,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan.expr_raw.as_deref(), Some("b1 + b2"));
        assert_eq!(plan.expanded_slots, None);
        assert!(!plan.clear_asset_exprs);
        assert!(!plan.clear_bidx);

        // Even >16 single-band assets (all selecting [1]) bypass expansion and slot caps.
        let many_names: Vec<String> = (1..=20).map(|i| format!("a{i}")).collect();
        let many_opts = vec![(None, None); 20];
        let plan_many = expand_stac_asset_bidx_plan(
            &many_names,
            &[1; 20],
            &[SampleType::Uint8; 20],
            &many_opts,
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan_many.expanded_slots, None);

        // Selecting band 2 on one asset breaks the all-[1] fast path and expands slots.
        let plan_b2 = expand_stac_asset_bidx_plan(
            &strs(&["a", "b"]),
            &[1, 2],
            &[SampleType::Uint8; 2],
            &[(None, None), (None, Some(vec![2]))],
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan_b2.expanded_slots, Some(vec![(0, 1), (1, 2)]));
    }

    #[test]
    fn multi_asset_expands_slots_and_rewrites_named_expressions() {
        let names = strs(&["rgb", "nir"]);
        let opts = [(None, Some(vec![3, 1])), (None, None)];

        // rgb -> [3, 1] (slots 1, 2); nir -> [1, 2] (slots 3, 4).
        let plan = expand_stac_asset_bidx_plan(
            &names,
            &[3, 2],
            &[SampleType::Uint16; 2],
            &opts,
            Some("(nir_b2 - rgb_b1) / (nir + rgb)".into()),
            Some("placeholder".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan.expr_raw.as_deref(), Some("(b4 - b2) / (b3 + b1)"));
        assert_eq!(plan.expanded_slots, Some(vec![(0, 3), (0, 1), (1, 1), (1, 2)]));
        assert!(!plan.clear_asset_exprs);
        assert!(!plan.clear_bidx);
        assert_eq!(plan.band_math_type, None);

        // Referencing an unread band of an asset returns BadRequest.
        let err = expand_stac_asset_bidx_plan(
            &names,
            &[3, 2],
            &[SampleType::Uint16; 2],
            &opts,
            Some("rgb_b2 + nir".into()),
            Some("placeholder".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err, "band 2 of asset 'rgb' is not read");

        // read_names=false leaves rewritten untouched even when original_expr contains asset names.
        let plan_no_names = expand_stac_asset_bidx_plan(
            &names,
            &[3, 2],
            &[SampleType::Uint16; 2],
            &opts,
            Some("rgb + nir".into()),
            Some("b1 + b3".into()),
            false,
            false,
            true,
            false,
        )
        .unwrap();
        assert_eq!(plan_no_names.expr_raw.as_deref(), Some("b1 + b3"));
    }

    #[test]
    fn multi_asset_duplicate_asset_names_expand_independently() {
        let names = strs(&["red", "red"]);
        let opts = [(None, Some(vec![2])), (None, Some(vec![1]))];

        let plan = expand_stac_asset_bidx_plan(
            &names,
            &[2, 2],
            &[SampleType::Uint8; 2],
            &opts,
            Some("red * 2".into()),
            Some("b1 * 2".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan.expanded_slots, Some(vec![(0, 2), (1, 1)]));
        assert_eq!(plan.expr_raw.as_deref(), Some("b1 * 2"));
    }

    #[test]
    fn multi_asset_own_expressions_shift_bands_and_compose() {
        let names = strs(&["rgb", "nir", "swir"]);
        let opts = [
            (Some("b1 + b2; b3 * 2".into()), None),
            (None, Some(vec![2])),
            (Some("b2 - b1".into()), None),
        ];

        // Without request expression: joined shifted parts.
        // offsets: rgb=0 (3 bands), nir=3 (1 band: band 2), swir=4 (2 bands).
        let plan = expand_stac_asset_bidx_plan(
            &names,
            &[3, 2, 2],
            &[SampleType::Uint8, SampleType::Uint8, SampleType::Uint8],
            &opts,
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(plan.expr_raw.as_deref(), Some("b1 + b2;b3 * 2;b4;b6 - b5"));
        assert!(plan.clear_asset_exprs);
        assert!(!plan.clear_asset_bidx);
        assert!(plan.clear_bidx);
        assert_eq!(plan.band_math_type, Some(SampleType::Int32));
        assert_eq!(
            plan.expanded_slots,
            Some(vec![(0, 1), (0, 2), (0, 3), (1, 2), (2, 1), (2, 2)])
        );

        // With request expression over the 4 results: b1..b4.
        let composed = expand_stac_asset_bidx_plan(
            &names,
            &[3, 2, 2],
            &[SampleType::Uint8; 3],
            &opts,
            Some("(b4 - b1) / b3".into()),
            Some("(b4 - b1) / b3".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(
            composed.expr_raw.as_deref(),
            Some("((b6 - b5) - (b1 + b2)) / (b4)")
        );
        assert_eq!(composed.band_math_type, Some(SampleType::Float64));

        // Named request expression with per-asset expressions -> BadRequest.
        let err_named = expand_stac_asset_bidx_plan(
            &names,
            &[3, 2, 2],
            &[SampleType::Uint8; 3],
            &opts,
            Some("rgb + nir".into()),
            Some("b1 + b2".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err_named, "takes b1..bn, not asset names");

        // Asset expression referencing band out of range -> BadRequest.
        let err_own_range = expand_stac_asset_bidx_plan(
            &names,
            &[3, 2, 2],
            &[SampleType::Uint8; 3],
            &[
                (Some("b4".into()), None),
                (None, None),
                (None, None),
            ],
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(
            err_own_range,
            "band 4 out of range for asset 'rgb' (dataset has 3 bands)",
        );

        // Asset expression referencing b0 -> BadRequest.
        let err_own_zero = expand_stac_asset_bidx_plan(
            &names,
            &[3, 2, 2],
            &[SampleType::Uint8; 3],
            &[
                (Some("b0 + b1".into()), None),
                (None, None),
                (None, None),
            ],
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(
            err_own_zero,
            "band 0 out of range for asset 'rgb' (dataset has 3 bands)",
        );

        // Request expression referencing out-of-range result band -> BadRequest.
        let err_req_range = expand_stac_asset_bidx_plan(
            &names,
            &[3, 2, 2],
            &[SampleType::Uint8; 3],
            &opts,
            Some("b5".into()),
            Some("b5".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(err_req_range, "band 5 out of range (4 bands)");
    }

    #[test]
    fn multi_asset_slot_guards_at_15_and_16_boundaries() {
        let names = strs(&["a", "b"]);
        let opts = [(None, None), (None, None)];

        // 17 slots exceeds the 16-band hard read cap even with an expression.
        let err_17 = expand_stac_asset_bidx_plan(
            &names,
            &[9, 8],
            &[SampleType::Uint8; 2],
            &opts,
            Some("b1".into()),
            Some("b1".into()),
            false,
            false,
            false,
            true,
        )
        .unwrap_err();
        assert_bad_request(err_17, "17 bands over the assets are more than the 16 read at once");

        // 16 slots with no expression and bidx_empty=true exceeds the 15-band output cap.
        let err_16_no_expr = expand_stac_asset_bidx_plan(
            &names,
            &[8, 8],
            &[SampleType::Uint8; 2],
            &opts,
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap_err();
        assert_bad_request(
            err_16_no_expr,
            "16 bands over the assets are more than the 15 an answer holds",
        );

        // 16 slots with an expression is allowed.
        let ok_16_expr = expand_stac_asset_bidx_plan(
            &names,
            &[8, 8],
            &[SampleType::Uint8; 2],
            &opts,
            Some("b1 + b16".into()),
            Some("b1 + b16".into()),
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(ok_16_expr.expanded_slots.as_ref().map(Vec::len), Some(16));

        // 16 slots with explicit caller bidx (bidx_empty=false) is allowed.
        let ok_16_bidx = expand_stac_asset_bidx_plan(
            &names,
            &[8, 8],
            &[SampleType::Uint8; 2],
            &opts,
            None,
            None,
            false,
            false,
            false,
            true,
        )
        .unwrap();
        assert_eq!(ok_16_bidx.expanded_slots.as_ref().map(Vec::len), Some(16));

        // 15 slots with no expression and bidx_empty=true is allowed.
        let ok_15 = expand_stac_asset_bidx_plan(
            &names,
            &[8, 7],
            &[SampleType::Uint8; 2],
            &opts,
            None,
            None,
            false,
            false,
            true,
            true,
        )
        .unwrap();
        assert_eq!(ok_15.expanded_slots.as_ref().map(Vec::len), Some(15));
    }

    #[test]
    fn describe_stac_stats_expr_parts_without_orig_expr() {
        let out = describe_stac_stats_expr_parts(
            &strs(&["red", "nir"]),
            strs(&["red_b1"]),
            None,
            "b1 + b2 ; ; b2 - b1",
            true,
        )
        .unwrap();
        assert_eq!(
            out,
            vec![
                ("red_b1".to_string(), "b1 + b2".to_string()),
                ("b2 - b1".to_string(), "b2 - b1".to_string()),
            ]
        );
    }

    #[test]
    fn describe_stac_stats_expr_parts_preserves_asset_names_longest_first() {
        let names = strs(&["b1", "b1_extra", "red", "red-edge"]);
        let stack = strs(&["b1_b1", "b1_extra_b1", "red_b1", "red-edge_b1", "nir_b1"]);

        // on_stac=true preserves verbatim asset names (longest match first) and substitutes other bK tokens.
        let stac_out = describe_stac_stats_expr_parts(
            &names,
            stack.clone(),
            Some("b1_extra + b1 + b5; red-edge - red"),
            "b2 + b1 + b5; b4 - b3",
            true,
        )
        .unwrap();
        assert_eq!(
            stac_out,
            vec![
                ("b1_extra + b1 + nir_b1".to_string(), "b2 + b1 + b5".to_string()),
                ("red-edge - red".to_string(), "b4 - b3".to_string()),
            ]
        );

        // on_stac=false substitutes `b1` via stack_names instead of preserving it as an asset name.
        let non_stac_out = describe_stac_stats_expr_parts(
            &names,
            stack,
            Some("b1_extra + b1 + b5"),
            "b2 + b1 + b5",
            false,
        )
        .unwrap();
        assert_eq!(
            non_stac_out,
            vec![("b1_extra + b1_b1 + nir_b1".to_string(), "b2 + b1 + b5".to_string())]
        );
    }

    #[test]
    fn describe_stac_stats_expr_parts_boundaries_utf8_and_fallback() {
        // Identifier boundaries prevent partial matches inside larger tokens;
        // non-ASCII characters advance cleanly by UTF-8 char length;
        // extra expanded parts beyond orig_expr_raw fall back to the expanded part.
        let out = describe_stac_stats_expr_parts(
            &strs(&["b1"]),
            strs(&["first_b1", "second_b1"]),
            Some("α + foo_b1 + b1 + b2 + b99"),
            "b1 + b2; b2 * 2",
            true,
        )
        .unwrap();
        assert_eq!(
            out,
            vec![
                ("α + foo_b1 + b1 + second_b1 + b99".to_string(), "b1 + b2".to_string()),
                ("b2 * 2".to_string(), "b2 * 2".to_string()),
            ]
        );
    }

    #[test]
    fn describe_stac_stats_expr_parts_enforces_max_16_outputs() {
        let expr_16 = (1..=16).map(|i| format!("b{i}")).collect::<Vec<_>>().join(";");
        let ok = describe_stac_stats_expr_parts(&[], vec![], None, &expr_16, true).unwrap();
        assert_eq!(ok.len(), 16);

        let expr_17 = (1..=17).map(|i| format!("b{i}")).collect::<Vec<_>>().join(";");
        let err = describe_stac_stats_expr_parts(&[], vec![], None, &expr_17, true).unwrap_err();
        assert_bad_request(err, "expression exceeds max 16 semicolon-separated outputs");
    }
}
