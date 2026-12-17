use super::*;
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{
    DemAlgorithm, LuptonParams, PansharpenMethod, PansharpenParams, SpeckleAlgorithm, SpectralExpr,
};
use cogzilla_raster::{ComplexMode, SampleType};
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
};

use crate::plan::{ContourExtractSpec, VectorExtractMode};

fn make_const_cog_bytes(w: u32, h: u32, bbox: [f64; 4], val: f32) -> Vec<u8> {
    let mut raw = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        raw.extend_from_slice(&val.to_le_bytes());
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        GeoTiffGridSpec {
            width: w,
            height: h,
            bbox,
            epsg: 4326,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec()
}

async fn setup_mixed_cogs() -> (
    TilerContext<MemoryByteStore>,
    Arc<OpenedCog>,
    Arc<OpenedCog>,
    Arc<OpenedCog>,
    Arc<OpenedCog>,
) {
    let store = MemoryByteStore::new();
    // Deliberately differing native resolutions over the same geographic extent [0, 0, 8, 8]
    store.insert(
        "mem://mg_b1.tif",
        make_const_cog_bytes(8, 8, [0.0, 0.0, 8.0, 8.0], 10.0),
    );
    store.insert(
        "mem://mg_b2.tif",
        make_const_cog_bytes(4, 4, [0.0, 0.0, 8.0, 8.0], 30.0),
    );
    store.insert(
        "mem://mg_b3.tif",
        make_const_cog_bytes(4, 4, [0.0, 0.0, 8.0, 8.0], 50.0),
    );
    store.insert(
        "mem://mg_pan.tif",
        make_const_cog_bytes(8, 8, [0.0, 0.0, 8.0, 8.0], 40.0),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let c1 = ctx.open_cog("mem://mg_b1.tif").await.unwrap();
    let c2 = ctx.open_cog("mem://mg_b2.tif").await.unwrap();
    let c3 = ctx.open_cog("mem://mg_b3.tif").await.unwrap();
    let c4 = ctx.open_cog("mem://mg_pan.tif").await.unwrap();
    (ctx, c1, c2, c3, c4)
}

#[tokio::test]
async fn tpi_radius_uses_ground_metres_in_web_mercator() {
    let crs = CrsModel::WEB_MERCATOR;
    let (_, y) = crs.from_lonlat_deg(0., 60.);
    let store = MemoryByteStore::new();
    store.insert(
        "mem://tpi",
        cogzilla_tiff::fixture::GeoTiffBuilder::new(5, 5)
            .bounds([-250., y - 250., 250., y + 250.])
            .epsg(3857)
            .build_f32_fn(1, |_, x, y| {
                if x == 0 || y == 0 || x == 4 || y == 4 {
                    9.
                } else {
                    0.
                }
            }),
    );
    let ctx = TilerContext::new(store, 1024 * 1024);
    let cogs = [ctx.open_cog("mem://tpi").await.unwrap()];
    let style = RenderStyle::Dem {
        band_1based: 1,
        rescale: (-10., 10.),
        colormap: cogzilla_kernel::ColormapName::Grayscale,
        algorithm: cogzilla_kernel::DemAlgorithm::Tpi {
            radius: 1,
            radius_m: Some(100.),
            normalize: false,
        },
        math: None,
    };
    let req = BboxRenderRequest {
        bbox: [-50., y - 50., 50., y + 50.],
        dst_crs: &crs,
        native_preview: false,
        width: 1,
        height: 1,
        poly_mask: None,
        style: &style,
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawF32,
        nodata_override: None,
        custom_lut: None,
        color_formula: None,
        return_mask: false,
        unscale: false,
        ortho: &Default::default(),
    };
    let raw = render_mixed_grid_bbox_with_ortho(&ctx, &cogs, &req, None)
        .await
        .unwrap();
    assert_eq!(le_bytes_to_f32_vec(&raw, 1), [-6.]);
}

#[test]
fn target_grid_asset_index_selects_pan_band_or_zero() {
    let single = RenderStyle::SingleBand {
        band_1based: 2,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    assert_eq!(target_grid_asset_index(4, &single), 0);

    let pan4 = RenderStyle::Pansharpen {
        bands_1based: [1, 2, 3, 4, 0],
        band_count: 4,
        params: PansharpenParams::default(),
        ms_resample: ResampleMode::Bilinear,
        rescale_min: [0.0; 3],
        rescale_max: [100.0; 3],
    };
    assert_eq!(target_grid_asset_index(1, &pan4), 0);
    assert_eq!(target_grid_asset_index(4, &pan4), 3);
    // Clamped to asset_count - 1 when pan index exceeds asset count
    assert_eq!(target_grid_asset_index(2, &pan4), 1);

    let pan5 = RenderStyle::Pansharpen {
        bands_1based: [1, 2, 3, 4, 5],
        band_count: 5,
        params: PansharpenParams {
            method: PansharpenMethod::Brovey,
            weights: [0.25; 4],
            has_nir: true,
            hpm_ratio: 2.0,
        },
        ms_resample: ResampleMode::Bilinear,
        rescale_min: [0.0; 3],
        rescale_max: [100.0; 3],
    };
    assert_eq!(target_grid_asset_index(5, &pan5), 4);
}

#[test]
fn pure_array_bbox_mask_crop_and_wrap_helpers() {
    // le_bytes_to_f32_vec: exact, short (NaN-padded), long (truncated), trailing bytes
    let mut raw = Vec::new();
    raw.extend_from_slice(&1.5f32.to_le_bytes());
    raw.extend_from_slice(&(-2.25f32).to_le_bytes());
    raw.push(0xAA); // trailing incomplete byte ignored
    let v_short = le_bytes_to_f32_vec(&raw, 3);
    assert_eq!(v_short.len(), 3);
    assert_eq!(v_short[0], 1.5);
    assert_eq!(v_short[1], -2.25);
    assert!(v_short[2].is_nan());
    let v_trunc = le_bytes_to_f32_vec(&raw, 1);
    assert_eq!(v_trunc, vec![1.5]);

    // slot_band_at
    assert_eq!(slot_band_at(None, 1), 1);
    assert_eq!(slot_band_at(Some(&[3, 5]), 1), 3);
    assert_eq!(slot_band_at(Some(&[3, 5]), 2), 5);
    assert_eq!(slot_band_at(Some(&[3, 5]), 4), 1);

    // pad_bbox_for_halo
    let (pb, pw, ph) = pad_bbox_for_halo([10.0, 20.0, 18.0, 24.0], 4, 2, 1);
    assert_eq!((pw, ph), (6, 4));
    assert_eq!(pb, [8.0, 18.0, 20.0, 26.0]);
    let (pb0, pw0, ph0) = pad_bbox_for_halo([0.0, 0.0, 4.0, 4.0], 4, 4, 0);
    assert_eq!((pb0, pw0, ph0), ([0.0, 0.0, 4.0, 4.0], 4, 4));

    // apply_bool_mask_nan
    let mut plane = vec![1.0, 2.0, 3.0, 4.0];
    apply_bool_mask_nan(&mut plane, &[true, false, true, false]);
    assert_eq!(plane[0], 1.0);
    assert!(plane[1].is_nan());
    assert_eq!(plane[2], 3.0);
    assert!(plane[3].is_nan());

    // crop_2d_f32: 4x4 grid with margin=1 -> 2x2 center [5, 6, 9, 10]
    let grid: Vec<f32> = (0..16).map(|i| i as f32).collect();
    assert_eq!(crop_2d_f32(&grid, 4, 1, 2, 2), vec![5.0, 6.0, 9.0, 10.0]);
    assert_eq!(crop_2d_f32(&grid, 4, 0, 2, 2), vec![0.0, 1.0, 4.0, 5.0]);

    // Channel ramps: normal and degenerate zero-span
    let ramps = cogzilla_raster::RescaleSpec::rgb([0.0, 10.0, 5.0], [255.0, 110.0, 5.0]);
    assert!((ramps[0].scale() - 1.0).abs() < 1e-6);
    assert!((ramps[1].scale() - 2.55).abs() < 1e-5);
    assert!(ramps[2].scale().is_finite());

    // wrap_raw_or_npy
    let raw_f32 = Bytes::from_iter(
        [1.0f32, 2.5, -3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes),
    );
    assert_eq!(
        wrap_raw_or_npy(raw_f32.clone(), 1, 2, 2, OutputFormat::RawF32, false).unwrap(),
        raw_f32
    );
    let raw_f64 = wrap_raw_or_npy(raw_f32.clone(), 1, 2, 2, OutputFormat::RawF64, false).unwrap();
    assert_eq!(raw_f64.len(), 32);
    let f64_vals: Vec<f64> = raw_f64
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    assert_eq!(f64_vals, vec![1.0, 2.5, -3.0, 4.0]);

    let npy = wrap_raw_or_npy(raw_f32.clone(), 1, 2, 2, OutputFormat::Npy, false).unwrap();
    assert!(npy.starts_with(b"\x93NUMPY"));
    let npy_f64 = wrap_raw_or_npy(raw_f32.clone(), 1, 2, 2, OutputFormat::NpyF64, false).unwrap();
    assert!(npy_f64.starts_with(b"\x93NUMPY"));
    assert!(
        wrap_raw_or_npy(raw_f32.slice(..8), 1, 2, 2, OutputFormat::RawF64, false).is_err(),
        "mismatched CHW byte length must return an error"
    );
}

#[cfg(feature = "expr-vm")]
#[test]
fn collect_needed_bands_covers_all_styles_dedup_and_bounds() {
    let p_b2_b1 = ExprProgram::compile("b2 + b1").unwrap();
    let p_b3 = ExprProgram::compile("b3 * 2").unwrap();

    assert_eq!(
        collect_needed_bands(
            &RenderStyle::SingleBand {
                band_1based: 2,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            3
        )
        .unwrap(),
        vec![2]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::Rgb {
                require_all_valid: false,
                bands_1based: [3, 1, 3],
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
            },
            3
        )
        .unwrap(),
        vec![3, 1]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::LuptonRgb {
                bands_1based: [2, 3, 1],
                params: LuptonParams::default(),
            },
            3
        )
        .unwrap(),
        vec![2, 3, 1]
    );
    // Spectral NormalizedDiff requires 2 bands -> ignores slots 2 and 3 even if out of range
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::Spectral {
                expr: SpectralExpr::NormalizedDiff,
                bands_1based: [2, 1, 99, 99],
                rescale: (-1.0, 1.0),
                colormap: ColormapName::Viridis,
            },
            2
        )
        .unwrap(),
        vec![2, 1]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::SarRgb {
                bands_1based: [1, 2],
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
            },
            2
        )
        .unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::Complex {
                band_1based: 2,
                mode: ComplexMode::Amplitude,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            2
        )
        .unwrap(),
        vec![2]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::ComplexCoherence {
                bands_1based: [1, 2],
                window: 3,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            2
        )
        .unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::ExprVm {
                prog: p_b2_b1.clone(),
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            3
        )
        .unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::ExprRgb {
                progs: [p_b2_b1.clone(), p_b3.clone(), p_b2_b1.clone()],
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
            },
            3
        )
        .unwrap(),
        vec![1, 2, 3]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::ExprMulti {
                progs: vec![p_b3.clone(), p_b2_b1.clone()],
            },
            3
        )
        .unwrap(),
        vec![3, 1, 2]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::MultiBand {
                bands_1based: vec![2, 1, 2],
            },
            3
        )
        .unwrap(),
        vec![2, 1]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::Speckle {
                bands_1based: vec![1, 3],
                algorithm: SpeckleAlgorithm::Lee {
                    window: 3,
                    looks: 1.0,
                    to_db: false,
                },
                post: None,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                colormap: ColormapName::Grayscale,
            },
            3
        )
        .unwrap(),
        vec![1, 3]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::Dem {
                band_1based: 1,
                algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
                rescale: (0.0, 90.0),
                colormap: ColormapName::Terrain,
                math: Some(p_b2_b1.clone()),
            },
            3
        )
        .unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::Terrain {
                band_1based: 2,
                algorithm: DemAlgorithm::TerrainRgb {
                    nodata_height: None
                },
                math: None,
            },
            3
        )
        .unwrap(),
        vec![2]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::Pansharpen {
                bands_1based: [1, 2, 3, 4, 99],
                band_count: 4,
                params: PansharpenParams::default(),
                ms_resample: ResampleMode::Bilinear,
                rescale_min: [0.0; 3],
                rescale_max: [100.0; 3],
            },
            4
        )
        .unwrap(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        collect_needed_bands(
            &RenderStyle::Vector {
                band_1based: 1,
                math: Some(p_b3),
                mode: VectorExtractMode::Contours,
                spec: ContourExtractSpec::default(),
                mvt_extent: 4096,
                mvt_buffer: 0,
                corner_lattice: false,
            },
            3
        )
        .unwrap(),
        vec![3]
    );

    // Out-of-range (0 and > max_b) -> BadRequest
    for bad in [0u16, 4u16] {
        let err = collect_needed_bands(
            &RenderStyle::SingleBand {
                band_1based: bad,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            3,
        )
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
    }
}

#[tokio::test]
async fn cog_native_crs_and_bbox_and_exact_f64_multi_cog_guards_and_roundtrip() {
    let (ctx, c1, c2, _, _) = setup_mixed_cogs().await;
    let (crs, native_bbox) = cog_native_crs_and_bbox(&c1).unwrap();
    assert_eq!(crs, CrsModel::WGS84);
    assert_eq!(native_bbox, [0.0, 0.0, 8.0, 8.0]);

    let ortho = OrthoOptions::default();
    let multi_style = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };
    fn make_req<'a>(
        style: &'a RenderStyle,
        format: OutputFormat,
        resample: ResampleMode,
        ortho: &'a OrthoOptions,
    ) -> BboxRenderRequest<'a> {
        BboxRenderRequest {
            bbox: [0.0, 0.0, 8.0, 8.0],
            dst_crs: wgs84_ref(),
            native_preview: false,
            width: 4,
            height: 4,
            poly_mask: None,
            style,
            resample,
            format,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: false,
            unscale: false,
            ortho,
        }
    }

    // Guard: empty cogs -> Ok(None)
    assert!(
        try_render_exact_f64_multi_cog_bbox(
            &ctx,
            &[],
            &make_req(
                &multi_style,
                OutputFormat::RawF64,
                ResampleMode::Nearest,
                &ortho
            ),
            None,
        )
        .await
        .unwrap()
        .is_none()
    );

    // Guard: non-f64 format -> Ok(None)
    assert!(
        try_render_exact_f64_multi_cog_bbox(
            &ctx,
            &[c1.clone(), c2.clone()],
            &make_req(
                &multi_style,
                OutputFormat::RawF32,
                ResampleMode::Nearest,
                &ortho
            ),
            None,
        )
        .await
        .unwrap()
        .is_none()
    );

    // Cubic and footprint modes (Rms) are natively supported in exact f64 (#1680)
    assert!(
        try_render_exact_f64_multi_cog_bbox(
            &ctx,
            &[c1.clone(), c2.clone()],
            &make_req(
                &multi_style,
                OutputFormat::RawF64,
                ResampleMode::Cubic,
                &ortho
            ),
            None,
        )
        .await
        .unwrap()
        .is_some()
    );
    assert!(
        try_render_exact_f64_multi_cog_bbox(
            &ctx,
            &[c1.clone(), c2.clone()],
            &make_req(
                &multi_style,
                OutputFormat::RawF64,
                ResampleMode::Rms,
                &ortho
            ),
            None,
        )
        .await
        .unwrap()
        .is_some()
    );

    // Guard: out-of-range band -> Err(BadRequest)
    let bad_style = RenderStyle::MultiBand {
        bands_1based: vec![1, 3],
    };
    let err = try_render_exact_f64_multi_cog_bbox(
        &ctx,
        &[c1.clone(), c2.clone()],
        &make_req(
            &bad_style,
            OutputFormat::RawF64,
            ResampleMode::Nearest,
            &ortho,
        ),
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Valid RawF64 mixed-grid 2-band render: 16 pixels of 10.0 followed by 16 pixels of 30.0
    let raw_f64 = try_render_exact_f64_multi_cog_bbox(
        &ctx,
        &[c1.clone(), c2.clone()],
        &make_req(
            &multi_style,
            OutputFormat::RawF64,
            ResampleMode::Nearest,
            &ortho,
        ),
        None,
    )
    .await
    .unwrap()
    .expect("raw f64 bytes");
    assert_eq!(raw_f64.len(), 2 * 16 * 8);
    let vals: Vec<f64> = raw_f64
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    assert!(vals[..16].iter().all(|&v| (v - 10.0).abs() < 1e-9));
    assert!(vals[16..].iter().all(|&v| (v - 30.0).abs() < 1e-9));

    // Valid NpyF64 mixed-grid render starts with NPY magic
    let npy_f64 = try_render_exact_f64_multi_cog_bbox(
        &ctx,
        &[c1, c2],
        &make_req(
            &multi_style,
            OutputFormat::NpyF64,
            ResampleMode::Nearest,
            &ortho,
        ),
        None,
    )
    .await
    .unwrap()
    .expect("npy f64 bytes");
    assert!(npy_f64.starts_with(b"\x93NUMPY"));
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn render_mixed_grid_bbox_with_ortho_evaluates_spectral_expr_terrain_pansharpen_and_png() {
    let (ctx, c1, c2, c3, c4) = setup_mixed_cogs().await;
    let ortho = OrthoOptions::default();
    fn make_req<'a>(
        style: &'a RenderStyle,
        format: OutputFormat,
        native_preview: bool,
        ortho: &'a OrthoOptions,
    ) -> BboxRenderRequest<'a> {
        BboxRenderRequest {
            bbox: [0.0, 0.0, 8.0, 8.0],
            dst_crs: wgs84_ref(),
            native_preview,
            width: 4,
            height: 4,
            poly_mask: None,
            style,
            resample: ResampleMode::Nearest,
            format,
            nodata_override: None,
            custom_lut: None,
            color_formula: None,
            return_mask: false,
            unscale: false,
            ortho,
        }
    }

    // 1. Spectral NormalizedDiff over mixed-grid c1 (8x8 = 10) and c2 (4x4 = 30):
    //    (30 - 10) / (30 + 10) = 0.5
    let ndvi = RenderStyle::Spectral {
        expr: SpectralExpr::NormalizedDiff,
        bands_1based: [2, 1, 1, 1],
        rescale: (-1.0, 1.0),
        colormap: ColormapName::Viridis,
    };
    let raw_ndvi = render_mixed_grid_bbox_with_ortho(
        &ctx,
        &[c1.clone(), c2.clone()],
        &make_req(&ndvi, OutputFormat::RawF32, false, &ortho),
        None,
    )
    .await
    .unwrap();
    let ndvi_vals = le_bytes_to_f32_vec(&raw_ndvi, 16);
    assert!(
        ndvi_vals.iter().all(|&v| (v - 0.5).abs() < 1e-5),
        "expected all 0.5, got {ndvi_vals:?}"
    );

    // 2. ExprVm with `where(...)` (triggers resolve_cog_expr_footprint_mask)
    let where_style = RenderStyle::ExprVm {
        prog: ExprProgram::compile("where(b1 > 5, b2, 0)").unwrap(),
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    };
    let raw_where = render_mixed_grid_bbox_with_ortho(
        &ctx,
        &[c1.clone(), c2.clone()],
        &make_req(&where_style, OutputFormat::RawF32, false, &ortho),
        None,
    )
    .await
    .unwrap();
    let where_vals = le_bytes_to_f32_vec(&raw_where, 16);
    assert!(where_vals.iter().all(|&v| (v - 30.0).abs() < 1e-5));

    // 3. Constant ExprVm (`used_bands.is_empty()` -> default slot 0 footprint mask)
    let const_style = RenderStyle::ExprVm {
        prog: ExprProgram::compile("42").unwrap(),
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    };
    let raw_const = render_mixed_grid_bbox_with_ortho(
        &ctx,
        &[c1.clone(), c2.clone()],
        &make_req(&const_style, OutputFormat::RawF32, true, &ortho),
        None,
    )
    .await
    .unwrap();
    let const_vals = le_bytes_to_f32_vec(&raw_const, 16);
    assert!(const_vals.iter().all(|&v| (v - 42.0).abs() < 1e-5));

    // 4. Terrain with math = Some(b1 + b2) encoded to PNG
    let terrain_style = RenderStyle::Terrain {
        band_1based: 1,
        algorithm: DemAlgorithm::TerrainRgb {
            nodata_height: None,
        },
        math: Some(ExprProgram::compile("b1 + b2").unwrap()),
    };
    let png_terrain = render_mixed_grid_bbox_with_ortho(
        &ctx,
        &[c1.clone(), c2.clone()],
        &make_req(&terrain_style, OutputFormat::Png, false, &ortho),
        None,
    )
    .await
    .unwrap();
    assert!(png_terrain.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 5. Pansharpen (3 MS + 1 Pan on mixed grids) encoded to PNG
    let pan_style = RenderStyle::Pansharpen {
        bands_1based: [1, 2, 3, 4, 0],
        band_count: 4,
        params: PansharpenParams::default(),
        ms_resample: ResampleMode::Nearest,
        rescale_min: [0.0; 3],
        rescale_max: [100.0; 3],
    };
    let png_pan = render_mixed_grid_bbox_with_ortho(
        &ctx,
        &[c1, c2, c3, c4],
        &make_req(&pan_style, OutputFormat::Png, true, &ortho),
        None,
    )
    .await
    .unwrap();
    assert!(png_pan.starts_with(b"\x89PNG\r\n\x1a\n"));
}

#[tokio::test]
async fn multi_asset_over_budget_returns_too_large_not_busy_1759() {
    let (ctx, c1, c2, c3, c4) = setup_mixed_cogs().await;
    let budget = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(64 * 1024 * 1024));
    let ctx = ctx.with_working_mem(Arc::clone(&budget));
    let ortho = OrthoOptions::default();
    // 4 assets × 2048×2048 × 4 B × 2 = 128 MiB > 64 MiB budget.
    // Must fail fast at the request level with TooLarge (413), never Busy (503).
    let multi = RenderStyle::MultiBand {
        bands_1based: vec![1, 2, 3, 4],
    };
    let req = BboxRenderRequest {
        bbox: [0.0, 0.0, 8.0, 8.0],
        dst_crs: wgs84_ref(),
        native_preview: false,
        width: 2048,
        height: 2048,
        poly_mask: None,
        style: &multi,
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawF32,
        nodata_override: None,
        custom_lut: None,
        color_formula: None,
        return_mask: false,
        unscale: false,
        ortho: &ortho,
    };
    let err = render_mixed_grid_bbox_with_ortho(&ctx, &[c1, c2, c3, c4], &req, None)
        .await
        .expect_err("128 MiB multi-asset render must be rejected against 64 MiB budget");
    assert!(
        matches!(
            err,
            TilerError::Work(cogzilla_rt::WorkError::TooLarge {
                needed: 134_217_728,
                limit: 67_108_864,
            })
        ),
        "expected WorkError::TooLarge (413), got {err:?}"
    );
    assert_eq!(budget.live_bytes(), 0);
    assert_eq!(budget.snapshot().rejected_too_large, 1);
    assert_eq!(budget.snapshot().rejected_busy, 0);
}

#[tokio::test]
async fn rendered_bbox_bytes_do_not_pin_working_memory_lease_1759() {
    let (ctx, c1, _, _, _) = setup_mixed_cogs().await;
    let budget = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(64 * 1024 * 1024));
    let ctx = ctx.with_working_mem(Arc::clone(&budget));
    let ortho = OrthoOptions::default();
    let style = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };
    // 1536×1536 × 1 band × 4 B × 2 = 18 MiB > 8 MiB threshold -> acquires a real lease.
    let req = BboxRenderRequest {
        bbox: [0.0, 0.0, 8.0, 8.0],
        dst_crs: wgs84_ref(),
        native_preview: false,
        width: 1536,
        height: 1536,
        poly_mask: None,
        style: &style,
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawF32,
        nodata_override: None,
        custom_lut: None,
        color_formula: None,
        return_mask: false,
        unscale: false,
        ortho: &ortho,
    };
    let bytes = crate::bbox::core::render_same_grid_bbox_with_ortho(&ctx, &[c1], &req)
        .await
        .expect("18 MiB render must succeed against 64 MiB budget");
    assert!(!bytes.is_empty());
    assert!(
        budget.peak_bytes() >= 18 * 1024 * 1024,
        "render must have acquired a working-memory lease (peak={})",
        budget.peak_bytes()
    );
    // While `bytes` is still alive (e.g. stored in TileCache), live_bytes must be 0.
    assert_eq!(
        budget.live_bytes(),
        0,
        "cached/returned render bytes must not hold a WorkingMemoryLease"
    );
    drop(bytes);
}

fn wgs84_ref() -> &'static CrsModel {
    static W: std::sync::OnceLock<CrsModel> = std::sync::OnceLock::new();
    W.get_or_init(|| CrsModel::WGS84)
}

#[tokio::test]
async fn bbox_partial_and_total_miss_issue_3155() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://a.tif",
        make_const_cog_bytes(16, 16, [0., 0., 1., 1.], 10.),
    );
    store.insert(
        "mem://c.tif",
        make_const_cog_bytes(16, 16, [5., 0., 6., 1.], 30.),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cogs = [
        ctx.open_cog("mem://a.tif").await.unwrap(),
        ctx.open_cog("mem://c.tif").await.unwrap(),
    ];
    let style = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };
    for (x, hit, value) in [(0., 0, 10.), (5., 1, 30.)] {
        let req = BboxRenderRequest::new(
            [x + 0.1, 0.1, x + 0.9, 0.9],
            8,
            8,
            &style,
            OutputFormat::RawF32,
        )
        .return_mask(true);
        let raw = crate::bbox::render_bbox_with_request(&ctx, &cogs, &req)
            .await
            .unwrap();
        assert_eq!(raw.len(), 128 * 4);
        for (i, &bytes) in raw.as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(bytes);
            if i / 64 == hit {
                assert!((v - value).abs() < 1e-5, "{v}");
            } else {
                assert!(v.is_nan());
            }
        }
    }
    let req = BboxRenderRequest::new([2., 0., 3., 1.], 8, 8, &style, OutputFormat::RawF32);
    assert!(matches!(
        crate::bbox::render_bbox_with_request(&ctx, &cogs, &req).await,
        Err(TilerError::OutOfBounds(_))
    ));
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn mixed_grid_statistics_issue_3155() {
    use cogzilla_zonal::{PolygonMask, StatsOptions};
    let (ctx, a, b, _, _) = setup_mixed_cogs().await;
    let cogs = [a, b];
    let (mask, _) = PolygonMask::from_geojson(
        &serde_json::json!({"type":"Polygon","coordinates":[[[0,0],[8,0],[8,8],[0,8],[0,0]]]}),
    )
    .unwrap();
    for poly in [None, Some(&mask)] {
        for (opts, key, mean) in [
            (
                StatsOptions {
                    bidx: Some(vec![2]),
                    ..Default::default()
                },
                "b2",
                30.,
            ),
            (
                StatsOptions {
                    expressions: Some(vec![(
                        "b1+b2".into(),
                        ExprProgram::compile("b1+b2").unwrap().into_program(),
                    )]),
                    ..Default::default()
                },
                "b1",
                40.,
            ),
        ] {
            let stats = crate::statistics::compute_cog_stack_statistics(
                &ctx,
                &cogs,
                1024,
                poly,
                false,
                None,
                &opts,
                &Default::default(),
            )
            .await
            .unwrap();
            assert_eq!(stats[key]["mean"].as_f64(), Some(mean), "{stats}");
        }
    }
}

#[tokio::test]
async fn pansharpen_hpm_4096_width_halo_does_not_clamp_child_stride_3396() {
    // Regression for #3396: at width=4096 (and 4096-2r+1), HPM pads PAN to width+2r (>4096).
    // Previously `render_same_grid_bbox_preleased` clamped the child to 4096 and the caller
    // decoded the shorter buffer with stride `width+2r`, corrupting horizontal spacing and rows.
    let store = MemoryByteStore::new();
    let bounds = [0.0, 0.0, 4.0, 4.0];
    // Constant MS bands (R=100, G=150, B=200) on 16x16 grid; PAN=50 on 32x32 grid (different grid!).
    store.insert("mem://ms_r.tif", make_const_cog_bytes(16, 16, bounds, 100.0));
    store.insert("mem://ms_g.tif", make_const_cog_bytes(16, 16, bounds, 150.0));
    store.insert("mem://ms_b.tif", make_const_cog_bytes(16, 16, bounds, 200.0));
    store.insert("mem://pan.tif", make_const_cog_bytes(32, 32, bounds, 50.0));

    let ctx = TilerContext::new(store, 16 * 1024 * 1024);
    let cogs = [
        ctx.open_cog("mem://ms_r.tif").await.unwrap(),
        ctx.open_cog("mem://ms_g.tif").await.unwrap(),
        ctx.open_cog("mem://ms_b.tif").await.unwrap(),
        ctx.open_cog("mem://pan.tif").await.unwrap(),
    ];

    // Constant MS + constant PAN => HPM output equals constant MS everywhere, including the
    // final pixel of every row (which previously read zeros/wrong rows when clamped!).
    for radius_ratio in [2.0_f32, 32.0_f32] {
        let params = cogzilla_kernel::PansharpenParams::from_weights(
            cogzilla_kernel::PansharpenMethod::Hpm,
            None,
            false,
        )
        .unwrap()
        .with_hpm_ratio(radius_ratio);
        let halo = params.hpm_halo();
        let style = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params,
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
            ms_resample: ResampleMode::Nearest,
        };
        for width in [4096 - 2 * halo as u32, 4096 - 2 * halo as u32 + 1, 4096] {
            let height = 2;
            let req = BboxRenderRequest::new(bounds, width, height, &style, OutputFormat::RawF32)
                .resample(ResampleMode::Nearest);
            let raw = crate::bbox::mixed_grid::render_mixed_grid_bbox_with_ortho(
                &ctx, &cogs, &req, None,
            )
            .await
            .unwrap();
            let npix = (width as usize) * (height as usize);
            assert_eq!(raw.len(), 3 * npix * 4, "width={width} halo={halo}");
            let r_last = f32::from_le_bytes(raw[(npix - 1) * 4..npix * 4].try_into().unwrap());
            let g_last =
                f32::from_le_bytes(raw[(2 * npix - 1) * 4..2 * npix * 4].try_into().unwrap());
            let b_last =
                f32::from_le_bytes(raw[(3 * npix - 1) * 4..3 * npix * 4].try_into().unwrap());
            assert!(
                (r_last - 100.0).abs() < 1e-3
                    && (g_last - 150.0).abs() < 1e-3
                    && (b_last - 200.0).abs() < 1e-3,
                "width={width} halo={halo}: corrupted tail pixel ({r_last}, {g_last}, {b_last})"
            );
        }
    }
}
