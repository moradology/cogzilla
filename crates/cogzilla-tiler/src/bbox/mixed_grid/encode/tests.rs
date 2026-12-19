#[cfg(feature = "expr-vm")]
use crate::ExprProgram;
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{
    ColorFormula, ColormapName, CustomColormapLookup, DemAlgorithm, LuptonParams, OutputFormat,
    SpeckleAlgorithm, SpectralExpr, fast_db_from_power,
};
use cogzilla_raster::ComplexMode;

use super::*;

fn empty_ctx() -> TilerContext<MemoryByteStore> {
    TilerContext::new(MemoryByteStore::new(), 1024 * 1024)
}

fn base_ev<'a>(
    planes: &'a [(u16, Vec<f32>)],
    rgb_masks: &'a [Option<Vec<bool>>; 3],
) -> EvaluatedPlanes<'a> {
    EvaluatedPlanes {
        planes,
        dem: &DemOutput::None,
        terrain_math: None,
        speckle_outputs: None,
        custom_expr_halo_outs: None,
        expr_valid_mask: None,
        expr_rgb_masks: rgb_masks,
        expr_multi_masks: &[],
    }
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn evaluated_planes_lookup_and_terrain_override() {
    let planes = vec![(1u16, vec![1.0, 2.0]), (3u16, vec![5.0, 6.0])];
    let rgb_masks = [None, None, None];
    let mut ev = base_ev(&planes, &rgb_masks);
    assert_eq!(ev.get_plane(1), &[1.0, 2.0]);
    assert_eq!(ev.get_plane(3), &[5.0, 6.0]);
    assert!(ev.get_plane(2).is_empty());
    assert_eq!(ev.terrain_plane(1), &[1.0, 2.0]);

    let math_plane = vec![10.0, 20.0];
    ev.terrain_math = Some(&math_plane);
    assert_eq!(ev.terrain_plane(1), &[10.0, 20.0]);
}

#[test]
fn encode_raw_or_npy_single_complex_rgb_multi_dem_and_terrain() {
    let ctx = empty_ctx();
    let planes = vec![
        (1u16, vec![1.0, 2.0, 3.0, f32::NAN]),
        (2u16, vec![10.0, 20.0, 30.0, 40.0]),
        (3u16, vec![100.0, 200.0, 300.0, 400.0]),
    ];
    let rgb_masks = [None, None, None];
    let ev = base_ev(&planes, &rgb_masks);

    // SingleBand RawF32 & Npy (with and without mask)
    let single = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 10.0),
        colormap: ColormapName::Grayscale,
    };
    let raw = encode_raw_or_npy(&ctx, &single, &ev, 2, 2, OutputFormat::RawF32, false).unwrap();
    let vals = bytes_to_f32s(&raw);
    assert_eq!(vals[..3], [1.0, 2.0, 3.0]);
    assert!(vals[3].is_nan());

    let npy_nomask = encode_raw_or_npy(&ctx, &single, &ev, 2, 2, OutputFormat::Npy, false).unwrap();
    let npy_mask = encode_raw_or_npy(&ctx, &single, &ev, 2, 2, OutputFormat::Npy, true).unwrap();
    assert!(npy_nomask.starts_with(b"\x93NUMPY"));
    assert!(npy_mask.starts_with(b"\x93NUMPY"));
    // Mask plane adds an extra band (16 bytes for 2x2 f32)
    assert!(npy_mask.len() > npy_nomask.len());

    // Complex -> 1 plane
    let complex = RenderStyle::Complex {
        band_1based: 2,
        mode: ComplexMode::Amplitude,
        rescale: (0.0, 50.0),
        colormap: ColormapName::Grayscale,
    };
    let c_vals = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &complex, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(c_vals, vec![10.0, 20.0, 30.0, 40.0]);

    // Rgb & MultiBand
    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    let rgb_vals = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &rgb, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(rgb_vals.len(), 12);
    assert_eq!(rgb_vals[4..8], [10.0, 20.0, 30.0, 40.0]);

    let multi = RenderStyle::MultiBand {
        bands_1based: vec![3, 2],
    };
    let m_vals = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &multi, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(
        m_vals,
        vec![100.0, 200.0, 300.0, 400.0, 10.0, 20.0, 30.0, 40.0]
    );

    // DEM: fallback to band, dem_derived, and dem_shaded_rgba (alpha=0 -> NaN)
    let dem = RenderStyle::Dem {
        band_1based: 2,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };
    let dem_fallback = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &dem, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(dem_fallback, vec![10.0, 20.0, 30.0, 40.0]);

    let derived_vals = vec![5.0, 6.0, 7.0, 8.0];
    let derived = DemOutput::Scalar(derived_vals.clone());
    let mut ev_dem = base_ev(&planes, &rgb_masks);
    ev_dem.dem = &derived;
    let dem_der = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &dem, &ev_dem, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(dem_der, derived_vals);

    let shaded = DemOutput::ShadedRgba(vec![
        10, 20, 30, 255, // valid
        40, 50, 60, 0, // transparent -> NaN
        70, 80, 90, 255, // valid
        1, 2, 3, 0, // transparent -> NaN
    ]);
    ev_dem.dem = &shaded;
    let dem_sh = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &dem, &ev_dem, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(dem_sh.len(), 12);
    assert_eq!([dem_sh[0], dem_sh[4], dem_sh[8]], [10.0, 20.0, 30.0]);
    assert!(dem_sh[1].is_nan() && dem_sh[5].is_nan() && dem_sh[9].is_nan());

    // Terrain with terrain_math override and NaN missing planes
    let alg = DemAlgorithm::Terrarium {
        nodata_height: None,
    };
    let terrain = RenderStyle::Terrain {
        band_1based: 1,
        algorithm: alg,
        math: None,
    };
    let t_math = vec![100.0, f32::NAN, 0.0, 50.0];
    let mut ev_t = base_ev(&planes, &rgb_masks);
    ev_t.terrain_math = Some(&t_math);
    let t_vals = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &terrain, &ev_t, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    let [er, eg, eb] = cogzilla_kernel::encode_terrain_pixel(alg, 100.0);
    assert_eq!(
        [t_vals[0], t_vals[4], t_vals[8]],
        [er as f32, eg as f32, eb as f32]
    );
    let [mr, mg, mb] = cogzilla_kernel::terrain_missing_planes(alg);
    assert!(t_vals[1].to_bits() == mr.to_bits() || (t_vals[1].is_nan() && mr.is_nan()));
    assert!(t_vals[5].to_bits() == mg.to_bits() || (t_vals[5].is_nan() && mg.is_nan()));
    assert!(t_vals[9].to_bits() == mb.to_bits() || (t_vals[9].is_nan() && mb.is_nan()));
}

#[test]
fn encode_raw_or_npy_spectral_lupton_sar_speckle_and_coherence() {
    let ctx = empty_ctx();
    let planes = vec![
        (1u16, vec![10.0, f32::NAN, f32::NAN, 20.0]),
        (2u16, vec![30.0, 40.0, f32::NAN, 60.0]),
        (3u16, vec![50.0, 60.0, f32::NAN, 80.0]),
    ];
    let rgb_masks = [None, None, None];
    let mut ev = base_ev(&planes, &rgb_masks);

    // Spectral (NDVI): pixel 0 = (30-10)/(30+10) = 0.5, pixel 1 has NaN -> NaN
    let spec = RenderStyle::Spectral {
        expr: SpectralExpr::NormalizedDiff,
        bands_1based: [2, 1, 0, 0],
        rescale: (-1.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let sp = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &spec, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert!((sp[0] - 0.5).abs() < 1e-5);
    assert!(sp[1].is_nan());

    // LuptonRgb: pixel 1 is partial-finite -> finite, pixel 2 is all-NaN -> NaN
    let lupton = RenderStyle::LuptonRgb {
        bands_1based: [1, 2, 3],
        params: LuptonParams::default(),
    };
    let lup = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &lupton, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(lup.len(), 12);
    assert!(lup[0].is_finite());
    assert!(lup[1].is_finite());
    assert!(lup[2].is_nan() && lup[6].is_nan() && lup[10].is_nan());

    // SarRgb: [vv, vh, vv - vh]
    let sar = RenderStyle::SarRgb {
        bands_1based: [1, 2],
        rescale_min: [-25.0; 3],
        rescale_max: [25.0; 3],
    };
    let sv = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &sar, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    let vv0 = fast_db_from_power(10.0);
    let vh0 = fast_db_from_power(30.0);
    assert!((sv[0] - vv0).abs() < 1e-4);
    assert!((sv[4] - vh0).abs() < 1e-4);
    assert!((sv[8] - (vv0 - vh0)).abs() < 1e-4);

    // Speckle & ComplexCoherence
    let sp_outs = vec![vec![0.25, 0.5, 0.75, 1.0], vec![1.0, 2.0, 3.0, 4.0]];
    ev.speckle_outputs = Some(&sp_outs);
    let speckle = RenderStyle::Speckle {
        bands_1based: vec![1, 2],
        algorithm: SpeckleAlgorithm::Lee {
            window: 3,
            looks: 1.0,
            to_db: false,
        },
        post: None,
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
        colormap: ColormapName::Grayscale,
    };
    let sp_raw = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &speckle, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(sp_raw, vec![0.25, 0.5, 0.75, 1.0, 1.0, 2.0, 3.0, 4.0]);

    let coh = RenderStyle::ComplexCoherence {
        bands_1based: [1, 2],
        window: 3,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let coh_raw = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &coh, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(coh_raw, vec![0.25, 0.5, 0.75, 1.0]);
}

#[cfg(feature = "expr-vm")]
#[test]
fn encode_raw_or_npy_expr_vm_rgb_multi_with_masks_and_halo_outputs() {
    let ctx = empty_ctx();
    let planes = vec![
        (1u16, vec![1.0, 2.0, 3.0, 4.0]),
        (2u16, vec![10.0, 20.0, 30.0, 40.0]),
    ];
    let valid_mask = vec![true, false, true, true];
    let rgb_masks = [
        Some(vec![true, false, true, true]),
        None,
        Some(vec![true, true, false, true]),
    ];
    let multi_masks = vec![Some(vec![false, true, true, true]), None];
    let mut ev = base_ev(&planes, &rgb_masks);
    ev.expr_valid_mask = Some(&valid_mask);
    ev.expr_multi_masks = &multi_masks;

    // ExprVm without halo (respects expr_valid_mask)
    let evm = RenderStyle::ExprVm {
        prog: ExprProgram::compile("b1 + b2").unwrap(),
        rescale: (0.0, 50.0),
        colormap: ColormapName::Grayscale,
    };
    let v = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &evm, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(v[0], 11.0);
    assert!(v[1].is_nan());
    assert_eq!(v[2], 33.0);

    // ExprRgb without halo (respects expr_rgb_masks)
    let ergb = RenderStyle::ExprRgb {
        progs: [
            ExprProgram::compile("b1").unwrap(),
            ExprProgram::compile("b2").unwrap(),
            ExprProgram::compile("b1 * 2").unwrap(),
        ],
        rescale_min: [0.0; 3],
        rescale_max: [50.0; 3],
    };
    let rg = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &ergb, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(rg.len(), 12);
    assert!(rg[1].is_nan()); // masked in channel 0
    assert_eq!(rg[5], 20.0); // unmasked in channel 1
    assert!(rg[10].is_nan()); // masked in channel 2

    // ExprMulti without halo (respects expr_multi_masks)
    let emulti = RenderStyle::ExprMulti {
        progs: vec![
            ExprProgram::compile("b1").unwrap(),
            ExprProgram::compile("b2").unwrap(),
        ],
    };
    let em = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &emulti, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert!(em[0].is_nan());
    assert_eq!(em[1], 2.0);
    assert_eq!(em[4], 10.0);

    // With custom_expr_halo_outs overriding all three expression styles
    let halo_outs = vec![
        vec![7.0, 8.0, 9.0, 10.0],
        vec![17.0, 18.0, 19.0, 20.0],
        vec![27.0, 28.0, 29.0, 30.0],
    ];
    ev.custom_expr_halo_outs = Some(&halo_outs);
    let h_vm = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &evm, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(h_vm, vec![7.0, 8.0, 9.0, 10.0]);
    let h_rgb = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &ergb, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(h_rgb.len(), 12);
    assert_eq!(h_rgb[8..12], [27.0, 28.0, 29.0, 30.0]);
    let h_multi = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &emulti, &ev, 2, 2, OutputFormat::RawF32, false).unwrap(),
    );
    assert_eq!(h_multi.len(), 12);
}

#[test]
fn encode_visual_rgba_single_custom_lut_color_formula_dem_and_terrain() {
    let ctx = empty_ctx();
    let planes = vec![(1u16, vec![0.0, 50.0, 100.0, f32::NAN])];
    let rgb_masks = [None, None, None];
    let mut ev = base_ev(&planes, &rgb_masks);

    let base_params = VisualEncodeParams {
        w: 2,
        h: 2,
        format: OutputFormat::RawRgba,
        custom_lut: None,
        color_formula: None,
        return_mask: true,
    };

    let single = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    };
    let raw = encode_visual_rgba(&ctx, &single, &ev, &base_params).unwrap();
    assert_eq!(&raw[0..4], &[0, 0, 0, 255]);
    assert!(raw[4] >= 127 && raw[4] <= 128 && raw[7] == 255);
    assert_eq!(&raw[8..12], &[255, 255, 255, 255]);
    assert_eq!(&raw[12..16], &[0, 0, 0, 0]);

    // ColorFormula (MapAfterFormula) shifts midtone before colormap
    let cf = "gamma rgb 2".parse::<ColorFormula>().unwrap();
    let cf_params = VisualEncodeParams {
        color_formula: Some(&cf),
        ..base_params
    };
    let cf_raw = encode_visual_rgba(&ctx, &single, &ev, &cf_params).unwrap();
    assert_ne!(cf_raw[4], raw[4]);

    // CustomColormapLookup + ColorFormula (post-render branch)
    let lut = CustomColormapLookup::from_json(
        r#"{"0":[10,20,30,255],"255":[200,100,50,255]}"#,
        cogzilla_kernel::colormap::JsonKind::Discrete,
        cogzilla_kernel::ColormapKeys::Rescaled,
    )
    .unwrap()
    .unwrap();
    let lut_params = VisualEncodeParams {
        custom_lut: Some(&lut),
        color_formula: None,
        ..base_params
    };
    let lut_raw = encode_visual_rgba(&ctx, &single, &ev, &lut_params).unwrap();
    assert_eq!(&lut_raw[0..4], &[10, 20, 30, 255]);
    assert_eq!(&lut_raw[8..12], &[200, 100, 50, 255]);

    // DEM: dem_derived and dem_shaded_rgba
    let dem = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };
    let derived = DemOutput::Scalar(vec![100.0, 0.0, 100.0, f32::NAN]);
    ev.dem = &derived;
    let d_raw = encode_visual_rgba(&ctx, &dem, &ev, &base_params).unwrap();
    assert_eq!(&d_raw[0..4], &[255, 255, 255, 255]);
    assert_eq!(&d_raw[4..8], &[0, 0, 0, 255]);
    assert_eq!(&d_raw[12..16], &[0, 0, 0, 0]);

    let shaded_bytes = vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 0, 0, 0, 0];
    let shaded = DemOutput::ShadedRgba(shaded_bytes.clone());
    ev.dem = &shaded;
    let sh_raw = encode_visual_rgba(&ctx, &dem, &ev, &base_params).unwrap();
    assert_eq!(&sh_raw[..], &shaded_bytes[..]);

    // Terrain with nodata_height fill
    let terrain = RenderStyle::Terrain {
        band_1based: 1,
        algorithm: DemAlgorithm::Terrarium {
            nodata_height: Some(0.0),
        },
        math: None,
    };
    let t_raw = encode_visual_rgba(&ctx, &terrain, &ev, &base_params).unwrap();
    let [fr, fg, fb] = cogzilla_kernel::encode_terrain_pixel(
        DemAlgorithm::Terrarium {
            nodata_height: Some(0.0),
        },
        0.0,
    );
    assert_eq!(&t_raw[12..16], &[fr, fg, fb, 255]);

    // Color formula modifies valid pixels without corrupting packed nodata_height fill.
    let cf = "Gamma RGB 2.0".parse::<ColorFormula>().unwrap();
    let cf_params = VisualEncodeParams {
        color_formula: Some(&cf),
        ..base_params
    };
    let t_cf = encode_visual_rgba(&ctx, &terrain, &ev, &cf_params).unwrap();
    assert_ne!(&t_cf[0..4], &t_raw[0..4]);
    assert_eq!(&t_cf[12..16], &[fr, fg, fb, 255]);
}

#[test]
fn encode_visual_rgba_rgb_spectral_lupton_sar_speckle_and_coherence() {
    let ctx = empty_ctx();
    let planes = vec![
        (1u16, vec![255.0, f32::NAN, f32::NAN, 10.0]),
        (2u16, vec![128.0, 255.0, f32::NAN, 30.0]),
        (3u16, vec![0.0, 0.0, f32::NAN, 50.0]),
    ];
    let rgb_masks = [None, None, None];
    let mut ev = base_ev(&planes, &rgb_masks);
    let params = VisualEncodeParams {
        w: 2,
        h: 2,
        format: OutputFormat::RawRgba,
        custom_lut: None,
        color_formula: None,
        return_mask: true,
    };

    // RGB: partial NaN fills 0.0 & alpha=255; all NaN stays transparent
    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    let r_rgba = encode_visual_rgba(&ctx, &rgb, &ev, &params).unwrap();
    assert_eq!(&r_rgba[0..4], &[255, 128, 0, 255]);
    assert_eq!(&r_rgba[4..8], &[0, 255, 0, 255]);
    assert_eq!(&r_rgba[8..12], &[0, 0, 0, 0]);

    let strict = RenderStyle::Rgb {
        require_all_valid: true,
        bands_1based: [1, 2, 3],
        rescale_min: [0.; 3],
        rescale_max: [255.; 3],
    };
    let rgba = encode_visual_rgba(&ctx, &strict, &ev, &params).unwrap();
    assert_eq!((rgba[3], rgba[7], rgba[11], rgba[15]), (255, 0, 0, 255));
    let raw = bytes_to_f32s(
        &encode_raw_or_npy(&ctx, &strict, &ev, 2, 2, OutputFormat::RawF32, true).unwrap(),
    );
    assert!(raw[1].is_nan() && raw[5].is_nan() && raw[9].is_nan());

    // RGB with post-render ColorFormula (cf_single_lut is None)
    let cf = "gamma rgb 2".parse::<ColorFormula>().unwrap();
    let r_cf = encode_visual_rgba(
        &ctx,
        &rgb,
        &ev,
        &VisualEncodeParams {
            color_formula: Some(&cf),
            ..params
        },
    )
    .unwrap();
    assert_ne!(r_cf[1], r_rgba[1]);

    // Spectral
    let spec = RenderStyle::Spectral {
        expr: SpectralExpr::NormalizedDiff,
        bands_1based: [2, 1, 0, 0],
        rescale: (-1.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let s_rgba = encode_visual_rgba(&ctx, &spec, &ev, &params).unwrap();
    assert_eq!(s_rgba[3], 255);
    assert_eq!(s_rgba[7], 0); // band 1 is NaN

    // LuptonRgb
    let lup = RenderStyle::LuptonRgb {
        bands_1based: [1, 2, 3],
        params: LuptonParams::default(),
    };
    let l_rgba = encode_visual_rgba(&ctx, &lup, &ev, &params).unwrap();
    assert_eq!(l_rgba[3], 255);
    assert_eq!(l_rgba[7], 255); // partial finite
    assert_eq!(l_rgba[11], 0); // all NaN

    // SarRgb
    let sar = RenderStyle::SarRgb {
        bands_1based: [1, 2],
        rescale_min: [-25.0; 3],
        rescale_max: [30.0; 3],
    };
    let sar_rgba = encode_visual_rgba(&ctx, &sar, &ev, &params).unwrap();
    assert_eq!(sar_rgba[3], 255);
    assert_eq!(sar_rgba[7], 0);

    // ComplexCoherence & Speckle (1-band, 3-band, and invalid 2-band error)
    let sp1 = vec![vec![0.0, 0.5, 1.0, f32::NAN]];
    ev.speckle_outputs = Some(&sp1);
    let coh = RenderStyle::ComplexCoherence {
        bands_1based: [1, 2],
        window: 3,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let coh_rgba = encode_visual_rgba(&ctx, &coh, &ev, &params).unwrap();
    assert_eq!(&coh_rgba[8..12], &[255, 255, 255, 255]);
    assert_eq!(&coh_rgba[12..16], &[0, 0, 0, 0]);

    let speckle_style = RenderStyle::Speckle {
        bands_1based: vec![1],
        algorithm: SpeckleAlgorithm::Lee {
            window: 3,
            looks: 1.0,
            to_db: false,
        },
        post: None,
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
        colormap: ColormapName::Grayscale,
    };
    let sp1_rgba = encode_visual_rgba(&ctx, &speckle_style, &ev, &params).unwrap();
    assert_eq!(&sp1_rgba[8..12], &[255, 255, 255, 255]);

    let sp3 = vec![
        vec![1.0, f32::NAN, f32::NAN, 0.0],
        vec![0.5, 1.0, f32::NAN, 0.0],
        vec![0.0, 0.0, f32::NAN, 1.0],
    ];
    ev.speckle_outputs = Some(&sp3);
    let sp3_rgba = encode_visual_rgba(&ctx, &speckle_style, &ev, &params).unwrap();
    assert_eq!(&sp3_rgba[0..4], &[255, 127, 0, 255]);
    assert_eq!(&sp3_rgba[4..8], &[0, 255, 0, 255]);
    assert_eq!(&sp3_rgba[8..12], &[0, 0, 0, 0]);

    let sp2 = vec![vec![0.0; 4], vec![1.0; 4]];
    ev.speckle_outputs = Some(&sp2);
    let err = encode_visual_rgba(&ctx, &speckle_style, &ev, &params).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[cfg(feature = "expr-vm")]
#[test]
fn encode_visual_rgba_expr_vm_rgb_halo_and_unsupported_band_count_errors() {
    let ctx = empty_ctx();
    let planes = vec![
        (1u16, vec![50.0, 100.0, 150.0, 200.0]),
        (2u16, vec![10.0, 20.0, 30.0, 40.0]),
    ];
    let valid_mask = vec![true, false, true, true];
    let rgb_masks = [
        Some(vec![true, false, true, true]),
        None,
        Some(vec![true, true, false, true]),
    ];
    let mut ev = base_ev(&planes, &rgb_masks);
    ev.expr_valid_mask = Some(&valid_mask);

    let params = VisualEncodeParams {
        w: 2,
        h: 2,
        format: OutputFormat::RawRgba,
        custom_lut: None,
        color_formula: None,
        return_mask: true,
    };

    // ExprVm without halo (masked pixel stays transparent)
    let evm = RenderStyle::ExprVm {
        prog: ExprProgram::compile("b1").unwrap(),
        rescale: (0.0, 200.0),
        colormap: ColormapName::Grayscale,
    };
    let evm_rgba = encode_visual_rgba(&ctx, &evm, &ev, &params).unwrap();
    assert_eq!(evm_rgba[3], 255);
    assert_eq!(evm_rgba[7], 0); // masked out
    assert_eq!(&evm_rgba[12..16], &[255, 255, 255, 255]);

    // ExprRgb without halo (any channel masked -> transparent)
    let ergb = RenderStyle::ExprRgb {
        progs: [
            ExprProgram::compile("b1").unwrap(),
            ExprProgram::compile("b2").unwrap(),
            ExprProgram::compile("b1").unwrap(),
        ],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    let er_rgba = encode_visual_rgba(&ctx, &ergb, &ev, &params).unwrap();
    assert_eq!(&er_rgba[0..4], &[50, 10, 50, 255]);
    assert_eq!(&er_rgba[4..8], &[0, 0, 0, 0]); // ch0 masked
    assert_eq!(&er_rgba[8..12], &[0, 0, 0, 0]); // ch2 masked
    assert_eq!(&er_rgba[12..16], &[200, 40, 200, 255]);

    // With halo outputs: ExprVm paints halo_outs[0]; ExprRgb uses require_all_valid=true
    let halo_outs = vec![
        vec![255.0, f32::NAN, 100.0, 0.0],
        vec![128.0, 128.0, 100.0, 0.0],
        vec![64.0, 64.0, 100.0, 0.0],
    ];
    ev.custom_expr_halo_outs = Some(&halo_outs);
    let h_vm = encode_visual_rgba(&ctx, &evm, &ev, &params).unwrap();
    assert_eq!(&h_vm[0..4], &[255, 255, 255, 255]);
    assert_eq!(&h_vm[4..8], &[0, 0, 0, 0]);
    let h_rgb = encode_visual_rgba(&ctx, &ergb, &ev, &params).unwrap();
    assert_eq!(&h_rgb[0..4], &[255, 128, 64, 255]);
    assert_eq!(&h_rgb[4..8], &[0, 0, 0, 0]); // partial NaN transparent because require_all_valid=true

    // Unsupported visual styles: ExprMulti and MultiBand return BadRequest
    let emulti = RenderStyle::ExprMulti {
        progs: vec![
            ExprProgram::compile("b1").unwrap(),
            ExprProgram::compile("b2").unwrap(),
        ],
    };
    assert!(matches!(
        encode_visual_rgba(&ctx, &emulti, &ev, &params),
        Err(TilerError::BadRequest(_))
    ));
    let multi = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };
    assert!(matches!(
        encode_visual_rgba(&ctx, &multi, &ev, &params),
        Err(TilerError::BadRequest(_))
    ));
}
