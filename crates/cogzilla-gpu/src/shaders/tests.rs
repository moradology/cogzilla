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

#[test]
fn saturation_clips_before_truncation_in_both_shaders() {
    for wgsl in [EXPR_WGSL.as_str(), TERRAIN_WGSL] {
        let convert = wgsl
            .split_once("fn lin_to_srgb_u32(")
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0;
        let (endpoint, interior) = convert.split_once("return 255u;").unwrap();
        assert!(endpoint.contains("u >= 1.0"));
        assert!(interior.contains("u32(clamp(lin_to_srgb(u), 0.0, 1.0) * 255.0)"));
    }
}

#[test]
fn terrain_avoids_scaled_cancellation_and_unscaled_squares() {
    // A contracted multiply-subtract can leave a residual even for equal products.
    let inv = 1.0_f32 / 0.03;
    let scaled = 2.0 * inv * inv;
    assert_ne!(scaled.mul_add(scaled, -(scaled * scaled)), 0.0);
    assert_eq!(2.0_f32.mul_add(2., -4.), 0.);
    assert!(TERRAIN_WGSL.contains("let det = dxx * dyy - dxy * dxy;"));
    assert!(TERRAIN_WGSL.contains("return det * scale * scale;"));

    let diff = 1e19_f32;
    assert!((diff * diff * 8.).is_infinite());
    assert_eq!(
        diff * 8.0_f32.sqrt(),
        (f64::from(diff) * 8.0_f64.sqrt()) as f32
    );
    assert!(TERRAIN_WGSL.contains("let d = diffs[i] / max_diff;"));
    assert!(TERRAIN_WGSL.contains("max_diff * sqrt(sum_sq * (8.0 / f32(cnt)))"));
}
