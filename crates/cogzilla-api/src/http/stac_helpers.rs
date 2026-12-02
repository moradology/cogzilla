//! Thin HTTP adapter over [`cogzilla_tiler::stac::tile_helpers`].

use bytes::Bytes;
use cogzilla_tiler::deps::kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_tiler::RenderStyle;
use crate::engine::{EngineError, TileEngine};
use crate::http::format::{StacAssetLike, item_stack_names};
use crate::http::ogc::{compile_stats_parts, reads_type};
use crate::http::parsing::parse_wxh_ext;
use crate::http::query::ParsedQuery;
use crate::stats::PolygonMask;
use std::sync::Arc;
use cogzilla_tiler::stac::tile_helpers;


pub(super) use cogzilla_tiler::stac::tile_helpers::{
    expression_parts, names_in_expression, occurrences,
};

pub(super) fn stac_zarr_slot_opts(pq: &ParsedQuery, names: &[String]) -> Vec<crate::stac::StacZarrSlotOpts> {
    let to_opt = |e: &super::query::AssetEntry| crate::stac::StacZarrSlotOpts {
        variable: e.variable.clone(),
        group: e.group.clone(),
        sel: e.sel.clone(),
        bidx_0based: e.bands.as_ref().and_then(|b| b.first()).map(|&v| u64::from(v.saturating_sub(1))),
    };
    if pq.asset_entries.len() == names.len() && pq.asset_entries.iter().zip(names).all(|(e, n)| &e.name == n) {
        return pq.asset_entries.iter().map(to_opt).collect();
    }
    names.iter().map(|name| pq.asset_entries.iter().find(|e| &e.name == name).map(to_opt).unwrap_or_default()).collect()
}

fn stac_asset_expr_nth<'a>(pq: &'a ParsedQuery, asset_name: &str, nth: usize) -> Option<&'a str> {
    let mut of_it = pq.asset_exprs.iter().filter(|(n, _)| n == asset_name).map(|(_, e)| e.as_str());
    let last = of_it.clone().next_back();
    of_it.nth(nth).or(last)
}

pub(super) fn stac_entry_options(pq: &ParsedQuery, names: &[String]) -> Vec<(Option<String>, Option<Vec<u16>>)> {
    if pq.asset_entries.len() == names.len() && pq.asset_entries.iter().zip(names).all(|(e, n)| &e.name == n) {
        return pq.asset_entries.iter().map(|e| {
            let named = || pq.asset_bidx_by_name.iter().find(|(n, _)| n == &e.name).map(|(_, b)| b.clone());
            (e.expression.clone(), e.bands.clone().or_else(named))
        }).collect();
    }
    names.iter().zip(occurrences(names)).map(|(name, nth)| {
        (stac_asset_expr_nth(pq, name, nth).map(str::to_string), stac_asset_selected_bands(pq, name).map(<[u16]>::to_vec))
    }).collect()
}

pub(super) fn expand_stac_asset_bidx<A: StacAssetLike>(
    pq: &mut ParsedQuery,
    names: &[String],
    cogs: Vec<A>,
    rewritten: Option<String>,
    read_names: bool,
) -> Result<(Vec<A>, Option<Vec<u16>>), EngineError> {
    let original = pq.expr_raw.take();
    let options = stac_entry_options(pq, names);
    let band_counts: Vec<u16> = cogs.iter().map(StacAssetLike::asset_band_count).collect();
    let sample_types: Vec<cogzilla_tiler::deps::raster::SampleType> = cogs.iter().map(StacAssetLike::asset_sample_type).collect();
    let plan = tile_helpers::expand_stac_asset_bidx_plan(
        names, &band_counts, &sample_types, &options, original, rewritten,
        pq.asset_as_band, pq.unscale, pq.bidx.is_empty(), read_names,
    )?;
    pq.expr_raw = plan.expr_raw;
    if plan.band_math_type.is_some() { pq.band_math_type = plan.band_math_type; }
    if plan.clear_asset_exprs { pq.asset_exprs.clear(); }
    if plan.clear_asset_bidx { pq.asset_bidx.clear(); }
    if plan.clear_bidx { pq.bidx.clear(); } else if let Some(bidx) = plan.override_bidx { pq.bidx = bidx; }
    let Some(slots) = plan.expanded_slots else { return Ok((cogs, None)); };
    let (expanded_cogs, slot_bands): (Vec<_>, Vec<_>) = slots.into_iter().map(|(i, b)| (cogs[i].clone(), b)).unzip();
    Ok((expanded_cogs, Some(slot_bands)))
}

pub(super) type StacStatsBandMathResult<A> =
    (Vec<A>, Option<Vec<u16>>, Option<cogzilla_tiler::statistics::options::CompiledStatsParts>);

pub(super) fn stac_stats_band_math<A: StacAssetLike>(
    pq: &ParsedQuery,
    names: &[String],
    cogs: Vec<A>,
    rewritten_expr: Option<String>,
    on_stac: bool,
) -> Result<StacStatsBandMathResult<A>, EngineError> {
    let options = stac_entry_options(pq, names);
    if rewritten_expr.is_none() && options.iter().all(|(own, _)| own.is_none()) {
        return Ok((cogs, None, None));
    }
    let counts: Vec<u16> = cogs.iter().map(StacAssetLike::asset_band_count).collect();
    let stack_names = item_stack_names(names, &counts, &options, pq.asset_as_band);
    let one_band_each = counts.iter().all(|&c| c == 1) && options.iter().all(|(own, sel)| own.is_none() && sel.is_none());
    let (mut slot_bands, mut expanded) = (None, None);
    let (cogs, expr) = if one_band_each {
        (cogs, rewritten_expr.unwrap_or_default())
    } else {
        let mut stacked = pq.clone();
        let (cogs, slots) = expand_stac_asset_bidx(&mut stacked, names, cogs, rewritten_expr, on_stac)?;
        slot_bands = slots;
        let expr = stacked.expr_raw.clone().unwrap_or_default();
        expanded = Some(stacked);
        (cogs, expr)
    };
    let described = tile_helpers::describe_stac_stats_expr_parts(
        names, stack_names, pq.expr_raw.as_deref(), &expr, on_stac,
    )?;
    let compiled = compile_stats_parts(expanded.as_ref().unwrap_or(pq), described, Some(reads_type(&cogs)))?;
    Ok((cogs, slot_bands, Some(compiled)))
}

pub(super) struct StacBboxRenderSpec<'a> {
    pub(super) slot_bands: Option<&'a [u16]>,
    pub(super) bbox: [f64; 4],
    pub(super) dst_crs: &'a cogzilla_tiler::deps::proj::CrsModel,
    pub(super) native_preview: bool,
    pub(super) out_w: u32,
    pub(super) out_h: u32,
    pub(super) poly_mask: Option<&'a PolygonMask>,
    pub(super) bands: &'a RenderStyle,
    pub(super) resample: ResampleMode,
    pub(super) fmt: OutputFormat,
    pub(super) nodata: Option<f64>,
    pub(super) custom_lut: Option<&'a CustomColormap>,
    pub(super) cf: Option<&'a ColorFormula>,
    pub(super) return_mask: bool,
    pub(super) unscale: bool,
    pub(super) ortho: &'a cogzilla_tiler::ortho::OrthoOptions,
}

pub(super) async fn render_stac_bbox_opt_with_ortho(
    engine: &TileEngine,
    cogs: &[Arc<cogzilla_tiler::deps::io::OpenedCog>],
    spec: &StacBboxRenderSpec<'_>,
) -> Result<Bytes, EngineError> {
    tile_helpers::render_stac_bbox_opt_with_ortho(
        &engine.tiler,
        cogs,
        spec.slot_bands,
        &cogzilla_tiler::bbox::BboxRenderRequest {
            bbox: spec.bbox,
            dst_crs: spec.dst_crs,
            native_preview: spec.native_preview,
            width: spec.out_w,
            height: spec.out_h,
            poly_mask: spec.poly_mask,
            style: spec.bands,
            resample: spec.resample,
            format: spec.fmt,
            nodata_override: spec.nodata,
            custom_lut: spec.custom_lut,
            color_formula: spec.cf,
            return_mask: spec.return_mask,
            unscale: spec.unscale,
            ortho: spec.ortho,
        },
    )
    .await
}

pub(super) fn resolve_bbox_dst_crs(pq: &ParsedQuery) -> Option<(cogzilla_tiler::deps::proj::CrsModel, u16)> {
    pq.dst_crs.clone().or_else(|| pq.coord_crs.clone().zip(pq.coord_crs_epsg))
}

pub(super) fn stac_asset_selected_bands<'a>(pq: &'a ParsedQuery, asset_name: &str) -> Option<&'a [u16]> {
    pq.asset_bidx.iter().find(|(n, _)| n == asset_name).map(|(_, bands)| bands.as_slice())
}

pub(super) type ParsedDimsAndExt<'a> = (Option<(u32, u32)>, Option<&'a str>);

pub(super) fn parse_dims_and_ext<'a>(dims_ext_opt: Option<&'a str>, fallback_ext: Option<&'a str>) -> Result<ParsedDimsAndExt<'a>, EngineError> {
    match dims_ext_opt {
        Some(de) => { let (w, h, e) = parse_wxh_ext(de).map_err(|err| EngineError::BadRequest(err.to_string()))?; Ok((Some((w, h)), e)) }
        None => Ok((None, fallback_ext)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::{AssetEntry, parse_query};
    use cogzilla_tiler::deps::raster::SampleType;

    #[derive(Clone, Debug)]
    struct MockAsset {
        bands: u16,
        sample_type: SampleType,
    }

    impl StacAssetLike for MockAsset {
        fn asset_band_count(&self) -> u16 { self.bands }
        fn asset_sample_type(&self) -> SampleType { self.sample_type }
        fn asset_scale_offset(&self, _band_0based: usize) -> (f32, f32) { (1.0, 0.0) }
        fn asset_nodata_f64(&self) -> Option<f64> { None }
        fn asset_as_cog(&self) -> Option<&cogzilla_tiler::deps::io::OpenedCog> { None }
    }

    #[test]
    fn stac_zarr_slot_opts_aligned_and_fallback_lookup() {
        let mut pq = parse_query(None);
        pq.asset_entries = vec![
            AssetEntry {
                name: "temp".into(),
                variable: Some("t2m".into()),
                group: Some("surface".into()),
                sel: vec!["time=0".into()],
                bands: Some(vec![3]),
                ..Default::default()
            },
            AssetEntry {
                name: "precip".into(),
                variable: Some("tp".into()),
                bands: Some(vec![1]),
                ..Default::default()
            },
        ];

        // Aligned names path.
        let aligned = stac_zarr_slot_opts(&pq, &["temp".into(), "precip".into()]);
        assert_eq!(aligned.len(), 2);
        assert_eq!(aligned[0].variable.as_deref(), Some("t2m"));
        assert_eq!(aligned[0].group.as_deref(), Some("surface"));
        assert_eq!(aligned[0].sel, vec!["time=0"]);
        assert_eq!(aligned[0].bidx_0based, Some(2));
        assert_eq!(aligned[1].variable.as_deref(), Some("tp"));
        assert_eq!(aligned[1].bidx_0based, Some(0));

        // Unaligned names path (reordered + unknown asset falls back to Default).
        let unaligned = stac_zarr_slot_opts(&pq, &["precip".into(), "missing".into()]);
        assert_eq!(unaligned.len(), 2);
        assert_eq!(unaligned[0].variable.as_deref(), Some("tp"));
        assert_eq!(unaligned[1].variable, None);
        assert_eq!(unaligned[1].bidx_0based, None);
    }

    #[test]
    fn stac_asset_expr_nth_and_selected_bands_handle_duplicates_and_missing() {
        let mut pq = parse_query(None);
        pq.asset_exprs = vec![
            ("visual".into(), "b1*2".into()),
            ("visual".into(), "b2+1".into()),
        ];
        pq.asset_bidx = vec![("visual".into(), vec![1, 3])];

        assert_eq!(stac_asset_expr_nth(&pq, "visual", 0), Some("b1*2"));
        assert_eq!(stac_asset_expr_nth(&pq, "visual", 1), Some("b2+1"));
        // Out-of-range occurrence falls back to last expression for that asset.
        assert_eq!(stac_asset_expr_nth(&pq, "visual", 5), Some("b2+1"));
        assert_eq!(stac_asset_expr_nth(&pq, "other", 0), None);

        assert_eq!(stac_asset_selected_bands(&pq, "visual"), Some([1, 3].as_slice()));
        assert_eq!(stac_asset_selected_bands(&pq, "other"), None);
    }

    #[test]
    fn stac_entry_options_aligned_uses_named_bidx_fallback_and_unaligned_uses_occurrences() {
        let mut pq = parse_query(None);
        pq.asset_entries = vec![
            AssetEntry {
                name: "red".into(),
                expression: Some("b1/10000".into()),
                bands: None,
                ..Default::default()
            },
            AssetEntry {
                name: "nir".into(),
                expression: None,
                bands: Some(vec![2]),
                ..Default::default()
            },
        ];
        pq.asset_bidx_by_name = vec![("red".into(), vec![1])];

        let aligned = stac_entry_options(&pq, &["red".into(), "nir".into()]);
        assert_eq!(aligned[0], (Some("b1/10000".into()), Some(vec![1])));
        assert_eq!(aligned[1], (None, Some(vec![2])));

        // Fallback path when names do not match asset_entries.
        pq.asset_exprs = vec![
            ("b".into(), "b1".into()),
            ("b".into(), "b2".into()),
        ];
        pq.asset_bidx = vec![("b".into(), vec![1, 2])];
        let unaligned = stac_entry_options(&pq, &["b".into(), "b".into()]);
        assert_eq!(unaligned[0], (Some("b1".into()), Some(vec![1, 2])));
        assert_eq!(unaligned[1], (Some("b2".into()), Some(vec![1, 2])));
    }

    #[test]
    fn expand_stac_asset_bidx_expands_multiband_asset_slots() {
        // Single multi-band asset with asset_bidx overrides pq.bidx without duplicating the COG.
        let mut pq_single = parse_query(Some("asset_bidx=visual|1,2"));
        let (single_cogs, single_slots) = expand_stac_asset_bidx(
            &mut pq_single,
            &["visual".to_string()],
            vec![MockAsset { bands: 3, sample_type: SampleType::Uint8 }],
            None,
            true,
        )
        .unwrap();
        assert_eq!(single_cogs.len(), 1);
        assert!(single_slots.is_none());
        assert_eq!(pq_single.bidx, vec![1, 2]);

        // Multi-asset stack with asset_bidx expands into per-band slots.
        let mut pq_multi = parse_query(Some("asset_bidx=visual|1,2"));
        let names = vec!["visual".to_string(), "nir".to_string()];
        let cogs = vec![
            MockAsset { bands: 3, sample_type: SampleType::Uint8 },
            MockAsset { bands: 1, sample_type: SampleType::Uint8 },
        ];
        let (expanded, slot_bands) = expand_stac_asset_bidx(&mut pq_multi, &names, cogs, None, true).unwrap();
        assert_eq!(expanded.len(), 3);
        assert_eq!(slot_bands, Some(vec![1, 2, 1]));
    }

    #[test]
    fn stac_stats_band_math_noop_without_expr_and_compiles_with_expr() {
        let pq_plain = parse_query(None);
        let names = vec!["red".to_string(), "nir".to_string()];
        let cogs = vec![
            MockAsset { bands: 1, sample_type: SampleType::Uint16 },
            MockAsset { bands: 1, sample_type: SampleType::Uint16 },
        ];
        let (out_cogs, slots, compiled) =
            stac_stats_band_math(&pq_plain, &names, cogs.clone(), None, true).unwrap();
        assert_eq!(out_cogs.len(), 2);
        assert!(slots.is_none());
        assert!(compiled.is_none());

        let pq_expr = parse_query(Some("expression=(nir-red)/(nir+red)"));
        let (out_cogs2, slots2, compiled2) = stac_stats_band_math(
            &pq_expr,
            &names,
            cogs,
            Some("(b2-b1)/(b2+b1)".into()),
            true,
        )
        .unwrap();
        assert_eq!(out_cogs2.len(), 2);
        assert!(slots2.is_none());
        assert!(compiled2.is_some());
    }

    #[test]
    fn resolve_bbox_dst_crs_prefers_dst_crs_then_coord_crs() {
        let pq_none = parse_query(None);
        assert!(resolve_bbox_dst_crs(&pq_none).is_none());

        let pq_coord = parse_query(Some("coord_crs=EPSG:4326"));
        let (_, epsg_c) = resolve_bbox_dst_crs(&pq_coord).expect("falls back to coord_crs");
        assert_eq!(epsg_c, 4326);

        let pq_both = parse_query(Some("coord_crs=EPSG:4326&dst_crs=EPSG:3857"));
        let (_, epsg_d) = resolve_bbox_dst_crs(&pq_both).expect("prefers dst_crs");
        assert_eq!(epsg_d, 3857);
    }

    #[test]
    fn parse_dims_and_ext_handles_valid_fallback_and_invalid_inputs() {
        assert_eq!(
            parse_dims_and_ext(Some("256x128.png"), Some("jpg")).unwrap(),
            (Some((256, 128)), Some("png"))
        );
        assert_eq!(
            parse_dims_and_ext(Some("512x512"), Some("jpg")).unwrap(),
            (Some((512, 512)), None)
        );
        assert_eq!(
            parse_dims_and_ext(None, Some("webp")).unwrap(),
            (None, Some("webp"))
        );
        assert!(matches!(
            parse_dims_and_ext(Some("badxdims"), None),
            Err(EngineError::BadRequest(_))
        ));
    }
}
