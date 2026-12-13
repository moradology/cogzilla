use cogzilla_raster::SampleType;

use super::{
    AssetQueryEdit, describe_stac_stats_expr_parts, expand_stac_asset_bidx_plan, occurrences,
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
    assert_eq!(plan.query_edit, AssetQueryEdit::Keep);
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
    assert_eq!(
        plan.query_edit,
        AssetQueryEdit::ReplaceGlobalBands(vec![3, 1])
    );
    assert_eq!(plan.expanded_slots, None);

    // No expression + bidx_empty=false -> caller's bidx is preserved.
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
    assert_eq!(plan_nonempty.query_edit, AssetQueryEdit::Keep);

    // original_expr present but rewritten is None -> still replaces global bands.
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
    assert_eq!(
        plan_unrewritten.query_edit,
        AssetQueryEdit::ReplaceGlobalBands(vec![3, 1])
    );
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
    assert_eq!(plan.query_edit, AssetQueryEdit::Keep);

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
    assert_bad_request(
        err_pos,
        "band 3 out of range for asset 'visual' (2 bands chosen)",
    );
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
    assert_eq!(plan.query_edit, AssetQueryEdit::ConsumeSingleAssetExpr);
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
    assert_eq!(composed.query_edit, AssetQueryEdit::ConsumeSingleAssetExpr);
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
    assert_bad_request(
        err_zero,
        "band 0 out of range for asset 'rgb' (dataset has 3 bands)",
    );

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
    assert_bad_request(
        err_high,
        "band 4 out of range for asset 'rgb' (dataset has 3 bands)",
    );
}

#[test]
fn asset_as_band_validation() {
    let names = strs(&["a"]);

    // Single-band asset -> ok.
    assert!(
        expand_stac_asset_bidx_plan(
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
        .is_ok()
    );

    // Multi-band asset narrowed to 1 band via |bidx= -> ok.
    assert!(
        expand_stac_asset_bidx_plan(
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
        .is_ok()
    );

    // Multi-band asset reduced to 1 output via |expression= -> ok.
    assert!(
        expand_stac_asset_bidx_plan(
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
        .is_ok()
    );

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
    assert_eq!(plan.query_edit, AssetQueryEdit::Keep);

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
    assert_eq!(
        plan.expanded_slots,
        Some(vec![(0, 3), (0, 1), (1, 1), (1, 2)])
    );
    assert_eq!(plan.query_edit, AssetQueryEdit::Keep);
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
    assert_eq!(plan.query_edit, AssetQueryEdit::ConsumeStackedAssetExpr);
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
        &[(Some("b4".into()), None), (None, None), (None, None)],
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
        &[(Some("b0 + b1".into()), None), (None, None), (None, None)],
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
    assert_bad_request(
        err_17,
        "17 bands over the assets are more than the 16 read at once",
    );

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
            (
                "b1_extra + b1 + nir_b1".to_string(),
                "b2 + b1 + b5".to_string()
            ),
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
        vec![(
            "b1_extra + b1_b1 + nir_b1".to_string(),
            "b2 + b1 + b5".to_string()
        )]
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
            (
                "α + foo_b1 + b1 + second_b1 + b99".to_string(),
                "b1 + b2".to_string()
            ),
            ("b2 * 2".to_string(), "b2 * 2".to_string()),
        ]
    );
}

#[test]
fn describe_stac_stats_expr_parts_enforces_max_16_outputs() {
    let expr_16 = (1..=16)
        .map(|i| format!("b{i}"))
        .collect::<Vec<_>>()
        .join(";");
    let ok = describe_stac_stats_expr_parts(&[], vec![], None, &expr_16, true).unwrap();
    assert_eq!(ok.len(), 16);

    let expr_17 = (1..=17)
        .map(|i| format!("b{i}"))
        .collect::<Vec<_>>()
        .join(";");
    let err = describe_stac_stats_expr_parts(&[], vec![], None, &expr_17, true).unwrap_err();
    assert_bad_request(err, "expression exceeds max 16 semicolon-separated outputs");
}
