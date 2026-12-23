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
