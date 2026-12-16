//! Test-only pinning checks verifying that hand-numbered Rust GPU wire modes
//! match the literal dispatch branches in WGSL compute shaders (`#844`).

use std::collections::BTreeSet;

use cogzilla_raster::{
    CurvatureKind, DemAlgorithm, OpennessKind, PansharpenMethod, SpeckleAlgorithm, TemporalOp,
};

/// Scan `wgsl` for every `{prefix}<digits>` literal and assert the resulting set
/// equals `rust_modes` exactly.
pub(crate) fn assert_wire_modes(wgsl: &str, prefix: &str, rust_modes: &BTreeSet<u32>, what: &str) {
    let mut shader_modes = BTreeSet::new();
    for part in wgsl.split(prefix).skip(1) {
        let digits: String = part.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(m) = digits.parse::<u32>() {
            shader_modes.insert(m);
        }
    }
    assert_eq!(
        shader_modes, *rust_modes,
        "{what}: WGSL `{prefix}N` literals must match Rust wire modes"
    );
}

fn slice_between<'a>(wgsl: &'a str, start_marker: &str, end_marker: &str) -> &'a str {
    let after_start = wgsl
        .split_once(start_marker)
        .unwrap_or_else(|| panic!("missing start marker `{start_marker}` in WGSL"))
        .1;
    after_start
        .split_once(end_marker)
        .unwrap_or_else(|| {
            panic!("missing end marker `{end_marker}` after `{start_marker}` in WGSL")
        })
        .0
}

#[test]
fn temporal_op_gpu_modes_match_temporal_welford_wgsl() {
    let mut rust_modes = BTreeSet::new();
    for op in TemporalOp::ALL {
        assert_eq!(
            op.supports_gpu(),
            op.gpu_mode().is_some(),
            "TemporalOp::{op:?} supports_gpu() must agree with gpu_mode().is_some()"
        );
        if let Some(m) = op.gpu_mode() {
            rust_modes.insert(m);
        }
    }
    assert_wire_modes(
        include_str!("shaders/temporal_welford.wgsl"),
        "params.op == ",
        &rust_modes,
        "temporal_welford.wgsl vs TemporalOp::gpu_mode()",
    );
}

#[test]
fn speckle_algorithm_gpu_modes_match_speckle_wgsl() {
    let all = [
        SpeckleAlgorithm::Lee {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
        SpeckleAlgorithm::GammaMap {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
        SpeckleAlgorithm::RefinedLee {
            window: 7,
            looks: 1.0,
            to_db: false,
        },
    ];
    let rust_modes: BTreeSet<u32> = all
        .into_iter()
        .filter_map(SpeckleAlgorithm::gpu_mode)
        .collect();
    assert_wire_modes(
        include_str!("shaders/speckle.wgsl"),
        "params.alg_mode == ",
        &rust_modes,
        "speckle.wgsl vs SpeckleAlgorithm::gpu_mode()",
    );
}

#[test]
fn pansharpen_method_gpu_modes_match_expr_wgsl() {
    let rust_modes: BTreeSet<u32> = PansharpenMethod::ALL
        .into_iter()
        .filter_map(PansharpenMethod::gpu_mode)
        .collect();
    assert_wire_modes(
        include_str!("shaders/expr.wgsl"),
        "pan_params.method == ",
        &rust_modes,
        "expr.wgsl vs PansharpenMethod::gpu_mode()",
    );
}

#[test]
fn curvature_kind_gpu_submodes_match_terrain_wgsl() {
    let wgsl = include_str!("shaders/terrain.wgsl");
    let section = slice_between(wgsl, "params.alg_mode == 7u", "params.alg_mode == 8u");
    let rust_modes: BTreeSet<u32> = CurvatureKind::ALL
        .into_iter()
        .map(CurvatureKind::gpu_submode)
        .collect();
    assert_wire_modes(
        section,
        "params.alg_submode == ",
        &rust_modes,
        "terrain.wgsl curvature branch vs CurvatureKind::gpu_submode()",
    );
}

#[test]
fn openness_kind_gpu_submodes_match_terrain_wgsl() {
    let wgsl = include_str!("shaders/terrain.wgsl");
    let section = slice_between(wgsl, "params.alg_mode == 12u", "params.alg_mode == 13u");
    let rust_modes: BTreeSet<u32> = OpennessKind::ALL
        .into_iter()
        .map(OpennessKind::gpu_submode)
        .collect();
    assert_wire_modes(
        section,
        "params.alg_submode == ",
        &rust_modes,
        "terrain.wgsl openness branch vs OpennessKind::gpu_submode()",
    );
}

#[test]
fn dem_algorithm_gpu_submodes_match_terrain_wgsl() {
    let wgsl = include_str!("shaders/terrain.wgsl");
    let mut all_submodes = BTreeSet::new();
    for kind in CurvatureKind::ALL {
        all_submodes.insert(
            DemAlgorithm::Curvature {
                kind,
                z_factor: 1.0,
            }
            .gpu_submode(),
        );
    }
    for kind in OpennessKind::ALL {
        all_submodes.insert(
            DemAlgorithm::Openness {
                kind,
                radius: 32,
                directions: 8,
                z_factor: 1.0,
            }
            .gpu_submode(),
        );
    }
    for normalize in [false, true] {
        all_submodes.insert(DemAlgorithm::Tri { normalize }.gpu_submode());
        all_submodes.insert(DemAlgorithm::Roughness { normalize }.gpu_submode());
        all_submodes.insert(
            DemAlgorithm::Tpi {
                radius: 1,
                radius_m: None,
                normalize,
            }
            .gpu_submode(),
        );
        all_submodes.insert(
            DemAlgorithm::Tpi {
                radius: 4,
                radius_m: None,
                normalize,
            }
            .gpu_submode(),
        );
    }
    assert_wire_modes(
        wgsl,
        "params.alg_submode == ",
        &all_submodes,
        "terrain.wgsl alg_submode literals vs DemAlgorithm::gpu_submode()",
    );

    // Pin each normalize-flag branch individually to `normalize: true` (1u) and confirm `false` is 0.
    let tri_norm = BTreeSet::from([DemAlgorithm::Tri { normalize: true }.gpu_submode()]);
    assert_eq!(DemAlgorithm::Tri { normalize: false }.gpu_submode(), 0);
    assert_wire_modes(
        slice_between(wgsl, "params.alg_mode == 8u", "params.alg_mode == 9u"),
        "params.alg_submode == ",
        &tri_norm,
        "terrain.wgsl TRI branch vs DemAlgorithm::Tri.gpu_submode()",
    );

    let rough_norm = BTreeSet::from([DemAlgorithm::Roughness { normalize: true }.gpu_submode()]);
    assert_eq!(
        DemAlgorithm::Roughness { normalize: false }.gpu_submode(),
        0
    );
    assert_wire_modes(
        slice_between(wgsl, "params.alg_mode == 9u", "params.alg_mode == 10u"),
        "params.alg_submode == ",
        &rough_norm,
        "terrain.wgsl Roughness branch vs DemAlgorithm::Roughness.gpu_submode()",
    );

    let tpi1_norm = BTreeSet::from([DemAlgorithm::Tpi {
        radius: 1,
        radius_m: None,
        normalize: true,
    }
    .gpu_submode()]);
    assert_eq!(
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: None,
            normalize: false,
        }
        .gpu_submode(),
        0
    );
    assert_wire_modes(
        slice_between(wgsl, "params.alg_mode == 10u", "fn load_shared_tile"),
        "params.alg_submode == ",
        &tpi1_norm,
        "terrain.wgsl TPI(r=1) branch vs DemAlgorithm::Tpi.gpu_submode()",
    );

    let tpi_wide_norm = BTreeSet::from([DemAlgorithm::Tpi {
        radius: 4,
        radius_m: None,
        normalize: true,
    }
    .gpu_submode()]);
    assert_wire_modes(
        slice_between(wgsl, "params.alg_mode == 15u", "fn tpi_vert_rgba8"),
        "params.alg_submode == ",
        &tpi_wide_norm,
        "terrain.wgsl TPI(r=2..32) branch vs DemAlgorithm::Tpi.gpu_submode()",
    );
}

#[test]
fn dem_algorithm_gpu_modes_match_terrain_wgsl() {
    let all = [
        DemAlgorithm::Hillshade {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
        },
        DemAlgorithm::Slope { z_factor: 1.0 },
        DemAlgorithm::Aspect,
        DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        DemAlgorithm::TerrainRgb {
            nodata_height: None,
        },
        DemAlgorithm::MultidirectionalHillshade {
            altitude_deg: 45.0,
            z_factor: 1.0,
        },
        DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.7,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 16,
            penumbra_deg: 0.0,
        },
        DemAlgorithm::Curvature {
            kind: CurvatureKind::ALL[0],
            z_factor: 1.0,
        },
        DemAlgorithm::Tri { normalize: false },
        DemAlgorithm::Roughness { normalize: false },
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: None,
            normalize: false,
        },
        DemAlgorithm::Svf {
            radius: 16,
            directions: 8,
            z_factor: 1.0,
        },
        DemAlgorithm::Openness {
            kind: OpennessKind::Positive,
            radius: 16,
            directions: 8,
            z_factor: 1.0,
        },
        DemAlgorithm::Shadows {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            radius: 32,
            z_factor: 1.0,
            penumbra_deg: 0.0,
        },
        DemAlgorithm::Contours {
            thickness: 1,
            increment: 10.0,
            minz: 0.0,
            maxz: 100.0,
        },
        DemAlgorithm::Tpi {
            radius: 4,
            radius_m: None,
            normalize: false,
        },
    ];
    let rust_modes: BTreeSet<u32> = all.into_iter().filter_map(DemAlgorithm::gpu_mode).collect();
    assert_wire_modes(
        include_str!("shaders/terrain.wgsl"),
        "params.alg_mode == ",
        &rust_modes,
        "terrain.wgsl vs DemAlgorithm::gpu_mode()",
    );
}

#[test]
fn pixel_selection_gpu_modes_match_mosaic_wgsl_and_kernel() {
    use crate::mosaic::GpuPixelSelection;
    use cogzilla_kernel::pixel_selection::Selection;

    let all = [
        Selection::First,
        Selection::Highest,
        Selection::Lowest,
        Selection::Mean,
        Selection::Median,
        Selection::Stdev,
        Selection::Count,
        Selection::Percentile(50),
        Selection::Iqr,
        Selection::Medoid,
        Selection::LastBandLow,
        Selection::LastBandHigh,
        Selection::QualityHigh,
        Selection::QualityLow,
    ];
    let mut rust_modes = BTreeSet::new();
    for sel in all {
        let gpu = GpuPixelSelection::from_selection(sel);
        assert_eq!(
            gpu.map(GpuPixelSelection::as_u32),
            sel.gpu_mode(),
            "GpuPixelSelection::from_selection({sel:?}) must match Selection::gpu_mode()"
        );
        assert_eq!(
            sel.gpu_capable(),
            gpu.is_some(),
            "Selection::gpu_capable({sel:?}) must agree with GpuPixelSelection::from_selection"
        );
        if let Some(m) = sel.gpu_mode() {
            rust_modes.insert(m);
        }
    }
    assert_wire_modes(
        include_str!("shaders/mosaic.wgsl"),
        "params.method == ",
        &rust_modes,
        "mosaic.wgsl vs GpuPixelSelection::as_u32()",
    );
}

#[test]
fn colormap_mode_coord_mode_and_formula_flags_match_wgsl() {
    use crate::colormap::GpuColormapMode;

    let cm_modes: BTreeSet<u32> = [
        GpuColormapMode::Bilinear,
        GpuColormapMode::Cubic,
        GpuColormapMode::Lanczos3,
        GpuColormapMode::Nearest,
    ]
    .into_iter()
    .map(GpuColormapMode::as_u32)
    .collect();
    // common_math.wgsl dispatches 0/1/2 (bilinear/cubic/lanczos3); common_sample.wgsl dispatches 0/1/3 (nearest).
    let mut observed_cm = BTreeSet::new();
    for wgsl in [
        include_str!("shaders/common_math.wgsl"),
        include_str!("shaders/common_sample.wgsl"),
    ] {
        for part in wgsl.split("mode == ").skip(1) {
            let digits: String = part.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(m) = digits.parse::<u32>() {
                observed_cm.insert(m);
            }
        }
    }
    assert_eq!(
        observed_cm, cm_modes,
        "common_math.wgsl + common_sample.wgsl `mode == N` literals must match GpuColormapMode::as_u32()"
    );
}
