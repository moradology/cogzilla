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
    // Keep rastermath's opcode/stack generation, adapting only native calls
    // whose implementations overflow prematurely on Metal.
    let mut cases = cogzilla_kernel::expr_vm::wire::WGSL_SWITCH_CASES
        .trim_end()
        .to_owned();
    for name in ["sinh", "cosh", "tanh"] {
        // Prefix with a space so `sinh(a)` never matches `asinh(a)` if added upstream.
        let call = format!(" {name}(a)");
        assert_eq!(
            cases.matches(&call).count(),
            1,
            "unexpected wire call {call}"
        );
        cases = cases.replacen(&call, &format!(" eval_{name}_f32(a)"), 1);
    }
    template.replacen(PILOT_CASES_MARKER, &cases, 1)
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

fn pan_eval_uv_wgsl() -> String {
    let src = include_str!("shaders/common_eval_uv.wgsl");
    let Some((head, _)) = src.split_once("\nfn eval_uv_extrap_col") else {
        panic!("common_eval_uv.wgsl must define eval_uv_extrap_col");
    };
    head.replace("fn eval_uv(", "fn eval_pan_uv(")
        .replace("params.coord_mode", "pan_params.pan_coord_mode")
        .replace("params.dst_w", "pan_params.dst_w")
        .replace("params.dst_h", "pan_params.dst_h")
        .replace("u_coords", "pan_u_coords")
        .replace("v_coords", "pan_v_coords")
}

fn pan_sample_wgsl() -> String {
    let src = include_str!("shaders/common_sample.wgsl");
    let Some(start) = src.find("fn sample_checked(") else {
        panic!("common_sample.wgsl must define sample_checked");
    };
    let Some((body, _)) = src[start..].split_once("\n/// Evaluate widened GDAL convolution") else {
        panic!("common_sample.wgsl must define sample_widened_band_pass");
    };
    body.replace("sample_checked(", "pan_sample_checked(")
        .replace("sample_bilinear_raw(", "pan_sample_bilinear_raw(")
        .replace("sample_cubic(", "pan_sample_cubic(")
        .replace("sample_lanczos3(", "pan_sample_lanczos3(")
        .replace("sample_fixed_band(", "pan_sample_fixed_band(")
        .replace("params.src_w", "pan_params.pan_src_w")
        .replace("params.src_h", "pan_params.pan_src_h")
        .replace("params.src_stride", "pan_params.pan_src_stride")
        .replace(
            "in_sample_extent(u, v)",
            "dims_contain_sample(u, v, pan_params.pan_src_w, pan_params.pan_src_h)",
        )
        .replace(
            "sample_load(sample_band_base(band) + u32(y) * pan_params.pan_src_stride + u32(x))",
            "pan_slab[u32(y) * pan_params.pan_src_stride + u32(x)]",
        )
}

pub(crate) static EXPR_WGSL: LazyLock<String> = LazyLock::new(|| {
    let pan_uv = pan_eval_uv_wgsl();
    let pan_sample = pan_sample_wgsl();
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
        pan_uv.as_str(),
        pan_sample.as_str(),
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
    include_str!("shaders/histogram.wgsl"),
);
pub(crate) const WEIGHTED_STATS_WGSL: &str = concat!(
    include_str!("shaders/common_math.wgsl"),
    "\n",
    include_str!("shaders/weighted_stats.wgsl"),
    include_str!("shaders/histogram.wgsl"),
);
pub(crate) const TEMPORAL_WELFORD_WGSL: &str = concat!(
    include_str!("shaders/common_math.wgsl"),
    "\n",
    include_str!("shaders/temporal_welford.wgsl"),
);

#[cfg(test)]
mod tests;
