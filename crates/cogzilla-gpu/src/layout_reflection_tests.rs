//! Checks every `#[repr(C)]` buffer struct against the WGSL struct it is bound to.
//!
//! Each test parses the shader with naga, finds the struct behind a `@group`/`@binding`,
//! and compares it with the Rust struct member by member, in declaration order:
//!
//! - name, after stripping leading underscores on both sides (so a Rust `pad1` would match
//!   WGSL `_pad1`); there is no alias table, a real rename has to be made on both sides;
//! - element kind, element width and element count (`u32`, `i32` and `f32` are distinct;
//!   `[f32; 4]` matches `vec4<f32>` or `array<f32, 4>`);
//! - byte offset;
//!
//! and then the total size (array stride for array elements). `_pad*` members are compared
//! like any other: several of them carry data (`terrain.wgsl` reads `_pad1`..`_pad3`).
//! The Rust side is taken from the struct itself (`offset_of!`, and the field's type through
//! [`RustShape`]), so the field list in each test only has to name the fields; the
//! exhaustive destructure fails to compile when a Rust field is missing from it.
//!
//! `WelfordState` has no Rust struct: Rust only sizes and clears the buffers. Its test pins
//! the stride at both bindings to `WELFORD_STATE_BYTES` and the members to a written list.
//! Runs on the CPU; no GPU adapter is needed.

use crate::expr::GpuInstr;
use crate::jpeg::JpegParams;
use crate::stats::{PartialStats, ResolvedStats, StatsParams};
use wgpu::naga::{self, ScalarKind, TypeInner};

fn parse_shader(name: &str, source: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .unwrap_or_else(|error| {
        panic!(
            "{name}: naga validation failed: {}",
            error.emit_to_string(source)
        )
    });
    module
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    U32,
    I32,
    F32,
}

/// What a member is made of: `count` elements of `kind`, tightly packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) kind: Kind,
    pub(crate) count: u32,
}

/// The [`Shape`] of a Rust field type that may appear in a buffer struct.
pub(crate) trait RustShape {
    const SHAPE: Shape;
}
impl RustShape for u32 {
    const SHAPE: Shape = Shape {
        kind: Kind::U32,
        count: 1,
    };
}
impl RustShape for i32 {
    const SHAPE: Shape = Shape {
        kind: Kind::I32,
        count: 1,
    };
}
impl RustShape for f32 {
    const SHAPE: Shape = Shape {
        kind: Kind::F32,
        count: 1,
    };
}
impl<T: RustShape, const N: usize> RustShape for [T; N] {
    const SHAPE: Shape = Shape {
        kind: T::SHAPE.kind,
        count: T::SHAPE.count * N as u32,
    };
}

/// The shape of the field a projection closure returns, without needing a value.
pub(crate) fn shape_of<S, T: RustShape>(_: fn(&S) -> &T) -> Shape {
    T::SHAPE
}

fn wgsl_shape(module: &naga::Module, ty: naga::Handle<naga::Type>, context: &str) -> Shape {
    let scalar_kind = |scalar: naga::Scalar| match (scalar.kind, scalar.width) {
        (ScalarKind::Uint, 4) => Kind::U32,
        (ScalarKind::Sint, 4) => Kind::I32,
        (ScalarKind::Float, 4) => Kind::F32,
        other => panic!("{context}: unsupported WGSL scalar {other:?}"),
    };
    match &module.types[ty].inner {
        TypeInner::Scalar(scalar) => Shape {
            kind: scalar_kind(*scalar),
            count: 1,
        },
        TypeInner::Vector { size, scalar } => {
            // vec3 is 12 bytes with 16-byte alignment; the offset check covers what follows it.
            Shape {
                kind: scalar_kind(*scalar),
                count: *size as u32,
            }
        }
        TypeInner::Array {
            base,
            size: naga::ArraySize::Constant(len),
            stride,
        } => {
            let element = wgsl_shape(module, *base, context);
            assert_eq!(
                *stride,
                element.count * 4,
                "{context}: WGSL array element is padded, which a Rust array cannot mirror"
            );
            Shape {
                kind: element.kind,
                count: element.count * len.get(),
            }
        }
        other => panic!("{context}: unsupported WGSL member type {other:?}"),
    }
}

/// One member as both sides are compared: normalised name, shape, byte offset.
type Member = (String, Shape, usize);

fn normalise(name: &str) -> String {
    name.trim_start_matches('_').to_owned()
}

/// The members and size (array stride for array elements) of the WGSL struct at a binding.
fn wgsl_layout(
    shader_name: &str,
    source: &str,
    (group, binding): (u32, u32),
    context: &str,
) -> (Vec<Member>, usize) {
    let module = parse_shader(shader_name, source);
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
    let members = members
        .iter()
        .map(|member| {
            let name = member.name.as_deref().unwrap_or("<unnamed>");
            let shape = wgsl_shape(&module, member.ty, &format!("{context}: WGSL {name}"));
            (normalise(name), shape, member.offset as usize)
        })
        .collect();
    (members, stride.unwrap_or(*span) as usize)
}

pub(crate) fn assert_layout(
    shader_name: &str,
    source: &str,
    binding: (u32, u32),
    rust_type: &str,
    rust_fields: &[(&str, Shape, usize)],
    rust_size: usize,
) {
    let context = format!(
        "{rust_type} at {shader_name} @group({}) @binding({})",
        binding.0, binding.1
    );
    let (wgsl_members, wgsl_size) = wgsl_layout(shader_name, source, binding, &context);
    let rust_members: Vec<Member> = rust_fields
        .iter()
        .map(|(name, shape, offset)| (normalise(name), *shape, *offset))
        .collect();
    assert_eq!(
        rust_members, wgsl_members,
        "{context}: members as (name, shape, offset), Rust vs WGSL"
    );
    assert_eq!(
        rust_size, wgsl_size,
        "{context}: Rust size vs WGSL struct span or array stride"
    );
}

/// `WelfordState` as `temporal_welford.wgsl` must declare it. Rust never reads or writes a
/// member; it allocates, binds and clears `WELFORD_STATE_BYTES` per element.
pub(crate) fn assert_welford_state_layout(source: &str, rust_bytes: usize) {
    const U: Kind = Kind::U32;
    const F: Kind = Kind::F32;
    let expected: Vec<Member> = [
        ("n", U),
        ("y_anchor", F),
        ("last_y", F),
        ("flags", U),
        ("min_val", F),
        ("max_val", F),
        ("mean_y_hi", F),
        ("mean_y_lo", F),
        ("m2_y_hi", F),
        ("m2_y_lo", F),
        ("mean_t_hi", F),
        ("mean_t_lo", F),
        ("m2_t_hi", F),
        ("m2_t_lo", F),
        ("c_ty_hi", F),
        ("c_ty_lo", F),
    ]
    .iter()
    .enumerate()
    .map(|(index, (name, kind))| {
        (
            normalise(name),
            Shape {
                kind: *kind,
                count: 1,
            },
            index * 4,
        )
    })
    .collect();
    let binding = (0, 3);
    let context = format!(
        "WelfordState at TEMPORAL_WELFORD_WGSL @group({}) @binding({})",
        binding.0, binding.1
    );
    let (members, stride) = wgsl_layout("TEMPORAL_WELFORD_WGSL", source, binding, &context);
    assert_eq!(
        expected, members,
        "{context}: members as (name, shape, offset)"
    );
    assert_eq!(
        rust_bytes, stride,
        "{context}: WELFORD_STATE_BYTES vs WGSL array stride"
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
                let fields = [$((
                    stringify!($field),
                    $crate::layout_reflection_tests::shape_of(|value: &$rust| &value.$field),
                    std::mem::offset_of!($rust, $field),
                )),+];
                $(
                    $crate::layout_reflection_tests::assert_layout(
                        stringify!($shader),
                        &*$crate::shaders::$shader,
                        ($group, $binding),
                        stringify!($rust),
                        &fields,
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
                src_w, src_h, src_stride, dst_w, dst_h, mode, rescale_min, rescale_max, inv_range_255,
                nodata_merged, coord_mode, scale_x, scale_y,
            } => COLORMAP_WGSL(0, 0);
            layout_terrain_params: TerrainParams {
                src_w, src_h, src_stride, dst_w, dst_h, resample_mode, alg_mode, coord_mode,
                inv_dx, inv_dy, z_factor, sun_e, sun_n, sun_u, rescale_min, rescale_max, inv_range_255,
                inv_range_254, _pad1, _pad2, _pad3, horizon_radius, horizon_dirs, penumbra_deg,
                ambient_svf, formula_flags, saturation, alg_submode, altitude_deg, nodata_merged,
            } => TERRAIN_WGSL(0, 0);
            layout_expr_params: ExprParams {
                src_w, src_h, src_stride, band_stride, dst_w, dst_h, num_bands, num_instrs,
                resample_mode, formula_flags, coord_mode, rescale_min, rescale_max, inv_range_255,
                nodata_merged, saturation, rgb_min, rgb_max, rgb_inv_255, rgb_nodata_fill,
                scale_x, scale_y, _pad2, _pad3,
            } => EXPR_WGSL(0, 0);
            layout_speckle_params: SpeckleParams {
                src_w, src_h, src_stride, band_stride, dst_w, dst_h, num_bands, resample_mode,
                alg_mode, radius, coord_mode, to_db, looks, rescale_min, rescale_max,
                inv_range_255, nodata_merged,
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
                src_w, src_h, src_stride, tile_w, tile_h, batch_size, mode, nodata_merged, rescale_min,
                inv_range_255, rescale_max, _pad1,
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
                cov_eps, pixel_set_eps, member_min, member_max, thresholds,
            } => WEIGHTED_STATS_WGSL(0, 0);
            layout_weighted_partial: WeightedPartial {
                min_val, max_val, w_total, w_sum, c_total, c_sum, area_valid, _pad, valid_px,
                masked_px,
            } => WEIGHTED_STATS_WGSL(0, 4);
            layout_weighted_resolved: WeightedResolved {
                min_val, max_val, w_total, w_sum, mean, c_total, c_sum, area_valid, p_inv_span,
                h_min, h_max, h_inv_span, set_eps, valid_px, masked_px, moment_scale,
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

        #[test]
        fn layout_welford_state() {
            $crate::layout_reflection_tests::assert_welford_state_layout(
                $crate::shaders::TEMPORAL_WELFORD_WGSL,
                WELFORD_STATE_BYTES,
            );
        }
    };
    (mosaic) => {
        $crate::layout_reflection_tests::layout_tests! {
            layout_mosaic_params: MosaicParams {
                width, height, plane_stride, num_scenes, method, band_stride, quantile, num_bands,
                rescale_min, rescale_max, inv_range_255, nodata_merged, _pad3,
                rescale_min_g, rescale_max_g, inv_range_255_g,
                rescale_min_b, rescale_max_b, inv_range_255_b, _pad4,
            } => MOSAIC_WGSL(0, 0);
        }
    };
}
pub(crate) use private_layout_tests;

layout_tests! {
    layout_stats_params: StatsParams {
        len, num_wg, has_nodata, num_bins, width, stride, member_min, member_max, has_hist_range, nodata_val, h_min, h_max, thresholds,
    } => STATS_WGSL(0, 0);
    layout_partial_stats: PartialStats { min_val, max_val, sum, count, anchor } => STATS_WGSL(0, 2);
    layout_resolved_stats: ResolvedStats {
        min_val, max_val, sum, mean, p_inv_span, h_min, h_max, h_inv_span, valid_count,
        anchor, _pad1, _pad2,
    } => STATS_WGSL(0, 3);
    layout_gpu_instr: GpuInstr { opcode, imm_u32, imm_f32, _pad }
        => EXPR_WGSL(0, 4), WEIGHTED_EXPR_WGSL(0, 3);
    layout_jpeg_params: JpegParams { width, height, mcu_w, mcu_h } => JPEG_DCT_WGSL(0, 0);
}

#[test]
fn all_composed_wgsl_shaders_pass_naga_validator() {
    let shaders: [(&str, &str); 11] = [
        ("COLORMAP_WGSL", crate::shaders::COLORMAP_WGSL),
        ("BATCH_TILE_WGSL", crate::shaders::BATCH_TILE_WGSL),
        ("TERRAIN_WGSL", crate::shaders::TERRAIN_WGSL),
        ("EXPR_WGSL", crate::shaders::EXPR_WGSL.as_str()),
        ("SPECKLE_WGSL", crate::shaders::SPECKLE_WGSL),
        ("MOSAIC_WGSL", crate::shaders::MOSAIC_WGSL),
        (
            "WEIGHTED_EXPR_WGSL",
            crate::shaders::WEIGHTED_EXPR_WGSL.as_str(),
        ),
        ("JPEG_DCT_WGSL", crate::shaders::JPEG_DCT_WGSL),
        ("STATS_WGSL", crate::shaders::STATS_WGSL),
        ("WEIGHTED_STATS_WGSL", crate::shaders::WEIGHTED_STATS_WGSL),
        (
            "TEMPORAL_WELFORD_WGSL",
            crate::shaders::TEMPORAL_WELFORD_WGSL,
        ),
    ];
    for (name, source) in shaders {
        let module = parse_shader(name, source);
        assert!(
            !module.entry_points.is_empty(),
            "{name} must define at least one compute entry point"
        );
        #[cfg(target_os = "macos")]
        check_metal_translation(&module);
    }
}

// Exercise Naga's Metal backend even when the runner has no visible device.
// Assign a distinct buffer slot to each binding and require every entry point.
#[cfg(target_os = "macos")]
fn check_metal_translation(module: &naga::Module) {
    use naga::back::msl;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(module)
    .unwrap();
    let mut bindings = msl::EntryPointResources {
        sizes_buffer: Some(30),
        ..Default::default()
    };
    for (_, global) in module.global_variables.iter() {
        if let Some(binding) = &global.binding {
            let slot = bindings.resources.len() as u8;
            bindings.resources.insert(
                *binding,
                msl::BindTarget {
                    buffer: Some(slot),
                    ..Default::default()
                },
            );
        }
    }
    let options = msl::Options {
        lang_version: (2, 4),
        fake_missing_bindings: false,
        per_entry_point_map: module
            .entry_points
            .iter()
            .map(|ep| (ep.name.clone(), bindings.clone()))
            .collect(),
        ..Default::default()
    };
    let (_, translation) = msl::write_string(module, &info, &options, &Default::default()).unwrap();
    for name in translation.entry_point_names {
        name.unwrap();
    }
}

#[test]
fn tpi_vertical_passes_fit_minimum_workgroup_storage() {
    let module = parse_shader("TERRAIN_WGSL", crate::shaders::TERRAIN_WGSL);
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .unwrap();
    let mut layouts = naga::proc::Layouter::default();
    layouts.update(module.to_ctx()).unwrap();
    for name in ["tpi_vert_rgba8", "tpi_vert_f32", "tpi_vert_indexed_u8"] {
        let index = module
            .entry_points
            .iter()
            .position(|ep| ep.name == name)
            .unwrap();
        let uses = info.get_entry_point(index);
        let bytes: u32 = module
            .global_variables
            .iter()
            .filter(|(id, var)| var.space == naga::AddressSpace::WorkGroup && !uses[*id].is_empty())
            .map(|(_, var)| layouts[var.ty].size.next_multiple_of(16))
            .sum();
        assert!(bytes <= 16 * 1024, "{name} uses {bytes} workgroup bytes");
    }
}
