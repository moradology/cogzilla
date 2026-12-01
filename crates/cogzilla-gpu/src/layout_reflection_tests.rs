//! Checks every `#[repr(C)]` buffer struct against the WGSL struct it is bound to.
//!
//! Each test parses the shader with naga, finds the struct behind a `@group`/`@binding`,
//! and compares member offsets and total size (array stride for array elements) with the
//! Rust struct. Padding fields (`_pad*`) are skipped on both sides. A new field on either
//! side fails the test until the other side and the field list below are updated.
//! Runs on the CPU; no GPU adapter is needed.

use crate::expr::GpuInstr;
use crate::jpeg::JpegParams;
use crate::stats::{PartialStats, ResolvedStats, StatsParams};
use wgpu::naga::{self, TypeInner};

fn parse_shader(name: &str, source: &str) -> naga::Module {
    naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)))
}

fn is_padding(name: &str) -> bool {
    name.starts_with("_pad") || name.starts_with("pad")
}

pub(crate) fn assert_layout(
    shader_name: &str,
    source: &str,
    (group, binding): (u32, u32),
    rust_type: &str,
    rust_fields: &[(&str, usize)],
    rust_size: usize,
) {
    let module = parse_shader(shader_name, source);
    let context = format!("{rust_type} at {shader_name} @group({group}) @binding({binding})");
    let (_, global) = module
        .global_variables
        .iter()
        .find(|(_, global)| {
            global
                .binding
                .as_ref()
                .is_some_and(|resource| resource.group == group && resource.binding == binding)
        })
        .unwrap_or_else(|| panic!("{context}: missing binding"));
    let (ty, stride) = match &module.types[global.ty].inner {
        TypeInner::Array { base, stride, .. } => (&module.types[*base], Some(*stride)),
        _ => (&module.types[global.ty], None),
    };
    let TypeInner::Struct { members, span } = &ty.inner else {
        panic!("{context}: expected a WGSL struct, found {:?}", ty.inner);
    };

    let rust_members: Vec<_> = rust_fields
        .iter()
        .filter(|(name, _)| !is_padding(name))
        .collect();
    let wgsl_members: Vec<_> = members
        .iter()
        .filter(|member| !member.name.as_deref().is_some_and(is_padding))
        .collect();
    assert_eq!(
        rust_members.len(),
        wgsl_members.len(),
        "{context}: non-padding member count (Rust vs WGSL)"
    );
    for ((rust_field, offset), member) in rust_members.into_iter().zip(wgsl_members) {
        let wgsl_field = member.name.as_deref().unwrap_or("<unnamed>");
        assert_eq!(
            *offset, member.offset as usize,
            "{context}: Rust {rust_field} offset vs WGSL {wgsl_field} offset"
        );
    }
    let (wgsl_size, layout) = match stride {
        Some(stride) => (stride, "array stride"),
        None => (*span, "struct span"),
    };
    assert_eq!(
        rust_size, wgsl_size as usize,
        "{context}: Rust size vs WGSL {layout}"
    );
}

macro_rules! layout_tests {
    ($(
        $test:ident: $rust:ident { $($field:ident),+ $(,)? }
            => $($shader:ident($group:literal, $binding:literal)),+;
    )+) => {
        $(
            #[test]
            fn $test() {
                // Destructure exhaustively so every Rust field is accounted for.
                let $rust { $($field: _,)+ } = <$rust as bytemuck::Zeroable>::zeroed();
                let offsets = [$((stringify!($field), std::mem::offset_of!($rust, $field))),+];
                $(
                    $crate::layout_reflection_tests::assert_layout(
                        stringify!($shader),
                        $crate::shaders::$shader,
                        ($group, $binding),
                        stringify!($rust),
                        &offsets,
                        std::mem::size_of::<$rust>(),
                    );
                )+
            }
        )+
    };
}
pub(crate) use layout_tests;

// Expand in each owning module to access its private types and fields.
macro_rules! private_layout_tests {
    (coalesce) => {
        $crate::layout_reflection_tests::layout_tests! {
            layout_colormap_params: ColormapParams {
                src_w, src_h, src_stride, dst_w, dst_h, mode, rescale_min, inv_range_255,
                inv_range_254, coord_mode, _pad1, _pad2,
            } => COLORMAP_WGSL(0, 0);
            layout_terrain_params: TerrainParams {
                src_w, src_h, src_stride, dst_w, dst_h, resample_mode, alg_mode, coord_mode,
                inv_dx, inv_dy, z_factor, sun_e, sun_n, sun_u, rescale_min, inv_range_255,
                inv_range_254, _pad1, _pad2, _pad3, horizon_radius, horizon_dirs, penumbra_deg,
                ambient_svf, formula_flags, saturation, _pad4, _pad5,
            } => TERRAIN_WGSL(0, 0);
            layout_expr_params: ExprParams {
                src_w, src_h, src_stride, band_stride, dst_w, dst_h, num_bands, num_instrs,
                resample_mode, formula_flags, coord_mode, _pad1, rescale_min, inv_range_255,
                inv_range_254, saturation, rgb_min, rgb_inv_255, rgb_nodata_fill,
            } => EXPR_WGSL(0, 0);
            layout_speckle_params: SpeckleParams {
                src_w, src_h, src_stride, band_stride, dst_w, dst_h, num_bands, resample_mode,
                alg_mode, radius, coord_mode, to_db, looks, rescale_min, inv_range_255, inv_range_254,
            } => SPECKLE_WGSL(0, 0);
            layout_pan_params: PanParams {
                pan_src_w, pan_src_h, pan_src_stride, dst_w, dst_h, pan_resample_mode,
                pan_coord_mode, method, has_nir, _pad0, _pad1, _pad2, weights,
            } => EXPR_WGSL(1, 0);
        }
    };
    (batch) => {
        $crate::layout_reflection_tests::layout_tests! {
            layout_batch_params: BatchParams {
                src_w, src_h, src_stride, tile_w, tile_h, batch_size, mode, _pad0, rescale_min,
                inv_range_255, inv_range_254, _pad1,
            } => BATCH_TILE_WGSL(0, 0);
        }
    };
    (weighted_stats) => {
        $crate::layout_reflection_tests::layout_tests! {
            layout_weighted_expr_params: WeightedExprParams {
                len, band_mask, pc_start, pc_end, cov_eps, _pad0, _pad1, _pad2,
            } => WEIGHTED_EXPR_WGSL(0, 0);
            layout_weighted_stats_params: WeightedStatsParams {
                len, win_w, num_wg, num_bins, has_hist_range, area_weighted, h_min, h_max,
                cov_eps, pixel_set_eps, _pad0, _pad1,
            } => WEIGHTED_STATS_WGSL(0, 0);
            layout_weighted_partial: WeightedPartial {
                min_val, max_val, w_total, w_sum, c_total, c_sum, area_valid, max_w, valid_px,
                masked_px, _pad0, _pad1,
            } => WEIGHTED_STATS_WGSL(0, 4);
            layout_weighted_resolved: WeightedResolved {
                min_val, max_val, w_total, w_sum, mean, c_total, c_sum, area_valid, p_inv_span,
                h_min, h_max, h_inv_span, inv_max_w, valid_px, masked_px, _pad0,
            } => WEIGHTED_STATS_WGSL(0, 5);
        }
    };
    (temporal) => {
        $crate::layout_reflection_tests::layout_tests! {
            layout_temporal_params: TemporalParams {
                width, height, state_row_stride, state_base, num_slices, merge_mode, op,
                num_groups, group_state_stride, _pad0, _pad1, _pad2,
            } => TEMPORAL_WELFORD_WGSL(0, 0);
            layout_slice_meta: SliceMeta { t_val, is_last } => TEMPORAL_WELFORD_WGSL(0, 2);
        }
    };
    (mosaic) => {
        $crate::layout_reflection_tests::layout_tests! {
            layout_mosaic_params: MosaicParams {
                width, height, plane_stride, num_scenes, method, band_stride, quantile, num_bands,
                rescale_min, inv_range_255, inv_range_254, _pad3, rescale_min_g, inv_range_255_g,
                rescale_min_b, inv_range_255_b,
            } => MOSAIC_WGSL(0, 0);
        }
    };
}
pub(crate) use private_layout_tests;

layout_tests! {
    layout_stats_params: StatsParams {
        len, num_wg, has_nodata, num_bins, has_hist_range, nodata_val, h_min, h_max,
    } => STATS_WGSL(0, 0);
    layout_partial_stats: PartialStats { min_val, max_val, sum, count } => STATS_WGSL(0, 2);
    layout_resolved_stats: ResolvedStats {
        min_val, max_val, sum, mean, p_inv_span, h_min, h_max, h_inv_span, valid_count,
        _pad0, _pad1, _pad2,
    } => STATS_WGSL(0, 3);
    layout_gpu_instr: GpuInstr { opcode, imm_u32, imm_f32, _pad }
        => EXPR_WGSL(0, 4), WEIGHTED_EXPR_WGSL(0, 3);
    layout_jpeg_params: JpegParams { width, height, mcu_w, mcu_h } => JPEG_DCT_WGSL(0, 0);
}
