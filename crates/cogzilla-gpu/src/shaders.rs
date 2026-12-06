//! Composed WGSL shader sources assembled at compile time from shared fragments.

use std::sync::LazyLock;

const PILOT_CASES_MARKER: &str = "// __COGZILLA_PILOT_EXPR_CASES__";

pub(crate) static COMMON_EXPR_VM_WGSL: LazyLock<String> = LazyLock::new(|| {
    let template = include_str!("shaders/common_expr_vm.wgsl");
    assert_eq!(
        template.matches(PILOT_CASES_MARKER).count(),
        1,
        "common_expr_vm.wgsl must contain exactly one `{PILOT_CASES_MARKER}` marker"
    );
    template.replacen(
        PILOT_CASES_MARKER,
        cogzilla_kernel::expr_ops::PILOT_WGSL_SWITCH_CASES.trim_end_matches('\n'),
        1,
    )
});

pub(crate) const COLORMAP_WGSL: &str = concat!(
    include_str!("shaders/common_math.wgsl"),
    "\n",
    include_str!("shaders/colormap.wgsl"),
    "\n",
    include_str!("shaders/common_colormap.wgsl"),
    "\n",
    include_str!("shaders/common_extent.wgsl"),
    "\n",
    include_str!("shaders/common_sample_1band.wgsl"),
    "\n",
    include_str!("shaders/common_sample.wgsl"),
    "\n",
    include_str!("shaders/common_eval_uv.wgsl"),
);

pub(crate) const BATCH_TILE_WGSL: &str = concat!(
    include_str!("shaders/common_math.wgsl"),
    "\n",
    include_str!("shaders/batch_tile.wgsl"),
    "\n",
    include_str!("shaders/common_colormap.wgsl"),
    "\n",
    include_str!("shaders/common_extent.wgsl"),
    "\n",
    include_str!("shaders/common_sample_1band.wgsl"),
    "\n",
    include_str!("shaders/common_sample.wgsl"),
);

pub(crate) const TERRAIN_WGSL: &str = concat!(
    include_str!("shaders/common_math.wgsl"),
    "\n",
    include_str!("shaders/common_color.wgsl"),
    "\n",
    include_str!("shaders/terrain.wgsl"),
    "\n",
    include_str!("shaders/common_extent.wgsl"),
    "\n",
    include_str!("shaders/common_sample_1band.wgsl"),
    "\n",
    include_str!("shaders/common_sample.wgsl"),
    "\n",
    include_str!("shaders/common_eval_uv.wgsl"),
);

pub(crate) static EXPR_WGSL: LazyLock<String> = LazyLock::new(|| {
    let mut out = String::with_capacity(COMMON_EXPR_VM_WGSL.len() + 42_000);
    for part in [
        include_str!("shaders/common_math.wgsl"),
        include_str!("shaders/common_color.wgsl"),
        COMMON_EXPR_VM_WGSL.as_str(),
        include_str!("shaders/expr.wgsl"),
        include_str!("shaders/common_extent.wgsl"),
        include_str!("shaders/common_sample_multiband.wgsl"),
        include_str!("shaders/common_sample.wgsl"),
        include_str!("shaders/common_eval_uv.wgsl"),
    ] {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(part);
    }
    out
});

pub(crate) const SPECKLE_WGSL: &str = concat!(
    include_str!("shaders/common_math.wgsl"),
    "\n",
    include_str!("shaders/speckle.wgsl"),
    "\n",
    include_str!("shaders/common_extent.wgsl"),
    "\n",
    include_str!("shaders/common_sample_multiband.wgsl"),
    "\n",
    include_str!("shaders/common_sample.wgsl"),
    "\n",
    include_str!("shaders/common_eval_uv.wgsl"),
);

pub(crate) const MOSAIC_WGSL: &str = concat!(
    include_str!("shaders/common_math.wgsl"),
    "\n",
    include_str!("shaders/mosaic.wgsl"),
);

pub(crate) static WEIGHTED_EXPR_WGSL: LazyLock<String> = LazyLock::new(|| {
    let mut out = String::with_capacity(COMMON_EXPR_VM_WGSL.len() + 6_000);
    for part in [
        include_str!("shaders/common_math.wgsl"),
        COMMON_EXPR_VM_WGSL.as_str(),
        include_str!("shaders/weighted_expr.wgsl"),
    ] {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(part);
    }
    out
});

pub(crate) const JPEG_DCT_WGSL: &str = include_str!("shaders/jpeg_dct.wgsl");
pub(crate) const STATS_WGSL: &str = concat!(
    include_str!("shaders/common_math.wgsl"),
    "\n",
    include_str!("shaders/stats.wgsl"),
);
pub(crate) const WEIGHTED_STATS_WGSL: &str = concat!(
    include_str!("shaders/common_math.wgsl"),
    "\n",
    include_str!("shaders/weighted_stats.wgsl"),
);
pub(crate) const TEMPORAL_WELFORD_WGSL: &str = concat!(
    include_str!("shaders/common_math.wgsl"),
    "\n",
    include_str!("shaders/temporal_welford.wgsl"),
);

#[cfg(test)]
mod tests {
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
}
