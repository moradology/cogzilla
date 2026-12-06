use super::*;

#[test]
fn sample_extent_bound_lives_only_in_common_extent() {
    for (name, wgsl) in [
        ("COLORMAP_WGSL", COLORMAP_WGSL),
        ("BATCH_TILE_WGSL", BATCH_TILE_WGSL),
        ("TERRAIN_WGSL", TERRAIN_WGSL),
        ("EXPR_WGSL", EXPR_WGSL.as_str()),
        ("SPECKLE_WGSL", SPECKLE_WGSL),
    ] {
        assert!(
            wgsl.contains("fn in_sample_extent("),
            "{name} must include common_extent.wgsl"
        );
        assert_eq!(
            wgsl.matches("u >= -0.5").count(),
            1,
            "{name} should define the sample-extent bound exactly once"
        );
        assert!(
            !wgsl.contains("u < -0.5") && !wgsl.contains("v < -0.5"),
            "{name} must not inline raw sample-extent comparisons"
        );
    }
}

#[test]
fn srgb_transfer_is_shared_and_dead_inv_range_254_removed() {
    assert!(
        TERRAIN_WGSL.contains("fn lin_to_srgb(")
            && TERRAIN_WGSL.contains("fn lin_to_srgb_u32_rounded("),
        "TERRAIN_WGSL must share common_color.wgsl sRGB transfer"
    );
    assert!(
        !TERRAIN_WGSL.contains("fn srgb_to_linear_ch(")
            && !TERRAIN_WGSL.contains("fn linear_to_srgb_ch("),
        "TERRAIN_WGSL must not duplicate sRGB transfer helpers"
    );
    for (name, wgsl) in [
        ("colormap.wgsl", COLORMAP_WGSL),
        ("batch_tile.wgsl", BATCH_TILE_WGSL),
        ("mosaic.wgsl", MOSAIC_WGSL),
        ("expr.wgsl", EXPR_WGSL.as_str()),
        ("speckle.wgsl", SPECKLE_WGSL),
    ] {
        assert!(
            !wgsl.contains("inv_range_254"),
            "{name} must not retain dead inv_range_254 uniform"
        );
    }
}
