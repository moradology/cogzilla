use super::*;

#[test]
fn expr_cache_returns_identical_program_and_respects_budget() {
    let expr = "(b1 - b2) / (b1 + b2)";
    let first = compile_expr_cached(expr, ExprProgram::MAX_OPS).unwrap();
    let second = compile_expr_cached(expr, ExprProgram::MAX_OPS).unwrap();
    assert_eq!(first.ops, second.ops);
    assert_eq!(first.used_bands, second.used_bands);
    assert_eq!(first.max_depth, second.max_depth);

    let high_budget = compile_expr_cached(expr, ExprProgram::MAX_OPS * 2).unwrap();
    assert_eq!(first.ops, high_budget.ops);

    assert!(compile_expr_cached("((b1 +", ExprProgram::MAX_OPS).is_err());
}

fn base_query() -> StyleInputs<'static> {
    StyleInputs {
        bidx: &[],
        expr_raw: None,
        expr_op_budget: ExprProgram::MAX_OPS,
        algorithm: None,
        algorithm_params: None,
        cast_dtype: None,
        threshold: 0.0,
        unscale: false,
        band_math_type: None,
        complex_mode: None,
        complex_mode_error: None,
        colormap: ColormapName::Grayscale,
        colormap_explicit: false,
        colormap_name_set: false,
        has_custom_colormap: false,
        rescale_vals: Ok(RescalePairs::empty()),
        has_any_rescale: false,
        dem_params: DemParams {
            azimuth: 315.0,
            azimuth_param: None,
            altitude: None,
            z_factor: 1.0,
            blend_intensity: 0.6,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 32,
            penumbra_deg: 0.53,
            curvature_kind: cogzilla_kernel::CurvatureKind::Mean,
            dem_normalize: false,
            radius: None,
            tpi_radius_m: None,
            directions: 8,
            openness_kind: cogzilla_kernel::OpennessKind::Positive,
            minz_opt: None,
            maxz_opt: None,
            contour_increment: 10.0,
            contour_thickness: 1,
            contour_minz: 0.0,
            contour_maxz: 1000.0,
            nodata_height: None,
        },
        speckle_window: 5,
        speckle_looks: 1.0,
        speckle_to_db: false,
        resample: ResampleMode::Nearest,
        has_explicit_resampling: false,
    }
}

#[test]
fn parse_trivial_band_ref_accepts_and_rejects_strictly() {
    assert_eq!(parse_trivial_band_ref("b1"), Some(1));
    assert_eq!(parse_trivial_band_ref(" b3 "), Some(3));
    assert_eq!(parse_trivial_band_ref("\tb12\n"), Some(12));
    assert_eq!(parse_trivial_band_ref("b65535"), Some(65535));

    for rejected in [
        "",
        "   ",
        "b",
        "b0",
        "b01",
        "b00",
        "b1+1",
        "b1*2",
        "b1;b2",
        "b 1",
        "sin(b1)",
        "B1",
        "B12",
        "(b1)",
        "-b1",
        "b65536",
        "1",
    ] {
        assert_eq!(
            parse_trivial_band_ref(rejected),
            None,
            "expected None for {rejected:?}"
        );
    }
}

#[test]
fn build_render_style_routes_trivial_exprs_and_preserves_semantics() {
    // 1. Single trivial `b1` on Float32 -> SingleBand with ExprVm default rescale (-1, 1).
    let mut q = base_query();
    q.expr_raw = Some(" b2 ");
    match build_render_style(&q, 4, SampleType::Float32).unwrap() {
        RenderStyle::SingleBand {
            band_1based,
            rescale,
            colormap,
        } => {
            assert_eq!(band_1based, 2);
            assert_eq!(rescale, (-1.0, 1.0));
            assert_eq!(colormap, ColormapName::Grayscale);
        }
        other => panic!("expected SingleBand, got {other:?}"),
    }

    // 2. Single trivial `b1` on Uint8 with explicit rescale -> SingleBand.
    let mut q_u8_rescaled = base_query();
    q_u8_rescaled.expr_raw = Some("b1");
    q_u8_rescaled.rescale_vals = Ok(RescalePairs::one((0.0, 255.0)));
    q_u8_rescaled.has_any_rescale = true;
    q_u8_rescaled.colormap = ColormapName::Viridis;
    q_u8_rescaled.colormap_explicit = true;
    match build_render_style(&q_u8_rescaled, 3, SampleType::Uint8).unwrap() {
        RenderStyle::SingleBand {
            band_1based,
            rescale,
            colormap,
        } => {
            assert_eq!(band_1based, 1);
            assert_eq!(rescale, (0.0, 255.0));
            assert_eq!(colormap, ColormapName::Viridis);
        }
        other => panic!("expected SingleBand, got {other:?}"),
    }

    // 3. Unrescaled, unstyled, unscaled Uint8 `b1` stays ExprVm so GeoTIFF dtype & embedded
    //    palette semantics remain 100% exact.
    let mut q_u8_raw = base_query();
    q_u8_raw.expr_raw = Some("b1");
    assert!(matches!(
        build_render_style(&q_u8_raw, 3, SampleType::Uint8).unwrap(),
        RenderStyle::ExprVm { .. }
    ));

    // 4. Trivial RGB `b4;b3;b2` on Uint16 -> Rgb.
    let mut q_rgb = base_query();
    q_rgb.expr_raw = Some("b4; b3 ;b2");
    match build_render_style(&q_rgb, 4, SampleType::Uint16).unwrap() {
        RenderStyle::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            assert_eq!(bands_1based, [4, 3, 2]);
            assert_eq!(rescale_min, [0.0; 3]);
            assert_eq!(rescale_max, [65535.0; 3]);
        }
        other => panic!("expected Rgb, got {other:?}"),
    }

    // 5. Trivial RGB `b3;b2;b1` on Uint8 with rescale -> Rgb.
    let mut q_rgb_u8 = base_query();
    q_rgb_u8.expr_raw = Some("b3;b2;b1");
    let mut rgb_rescales = RescalePairs::empty();
    rgb_rescales.push((0.0, 100.0));
    rgb_rescales.push((10.0, 200.0));
    rgb_rescales.push((20.0, 255.0));
    q_rgb_u8.rescale_vals = Ok(rgb_rescales);
    q_rgb_u8.has_any_rescale = true;
    match build_render_style(&q_rgb_u8, 3, SampleType::Uint8).unwrap() {
        RenderStyle::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            assert_eq!(bands_1based, [3, 2, 1]);
            assert_eq!(rescale_min, [0.0, 10.0, 20.0]);
            assert_eq!(rescale_max, [100.0, 200.0, 255.0]);
        }
        other => panic!("expected Rgb, got {other:?}"),
    }

    // 6. Out-of-range band ref falls back to ExprVm / ExprRgb.
    let mut q_oob = base_query();
    q_oob.expr_raw = Some("b5");
    assert!(matches!(
        build_render_style(&q_oob, 3, SampleType::Float32).unwrap(),
        RenderStyle::ExprVm { .. }
    ));

    // 7. Real math expressions stay on ExprVm / ExprRgb.
    let mut q_ndvi = base_query();
    q_ndvi.expr_raw = Some("(b2-b1)/(b2+b1)");
    assert!(matches!(
        build_render_style(&q_ndvi, 4, SampleType::Uint16).unwrap(),
        RenderStyle::ExprVm { .. }
    ));

    let mut q_rgb_math = base_query();
    q_rgb_math.expr_raw = Some("b4*1.0;b3;b2");
    assert!(matches!(
        build_render_style(&q_rgb_math, 4, SampleType::Uint16).unwrap(),
        RenderStyle::ExprRgb { .. }
    ));

    // 8. Integer-op algorithms: 1-channel default range and 3-channel 2-pair RGB override (pair 2 fills from pair 0).
    let mut q_cast1 = base_query();
    q_cast1.algorithm = Some("cast");
    q_cast1.cast_dtype = Some("int16");
    assert!(matches!(
        build_render_style(&q_cast1, 1, SampleType::Float32).unwrap(),
        RenderStyle::ExprVm { rescale: (-32768.0, 32767.0), .. }
    ));

    let mut q_ceil3 = base_query();
    q_ceil3.algorithm = Some("ceil");
    q_ceil3.rescale_vals =
        Ok(RescalePairs::try_from_iter([(1.0, 10.0), (2.0, 20.0)].into_iter().map(Ok::<_, ()>)).unwrap());
    assert!(matches!(
        build_render_style(&q_ceil3, 3, SampleType::Float32).unwrap(),
        RenderStyle::ExprRgb {
            rescale_min: [1.0, 2.0, 1.0],
            rescale_max: [10.0, 20.0, 10.0],
            ..
        }
    ));
}

#[tokio::test]
async fn direct_band_fast_path_is_bit_identical_to_expr_vm() {
    use std::sync::Arc;

    use cogzilla_io::{MemoryByteStore, OpenedCog};
    use cogzilla_kernel::OutputFormat;
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::Affine2D;

    use crate::bbox::render_crs_bbox_style_with_ortho;
    use crate::cog::TilerContext;
    use crate::ortho::OrthoOptions;

    // Build a tiny 8x8 4-band Uint16 COG with non-trivial per-band values & scale/offset.
    let (w, h, spp) = (8u32, 8u32, 4u16);
    let mut raw_bytes = Vec::with_capacity((w * h * u32::from(spp) * 2) as usize);
    for y in 0..h {
        for x in 0..w {
            for b in 0..spp {
                let v: u16 = 100 + (x as u16) * 130 + (y as u16) * 210 + b * 700;
                raw_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(w, h)
        .sample_type(SampleType::Uint16)
        .bands(spp)
        .photometric(1)
        .pixel_to_crs(Affine2D { a: 10.0, b: 0.0, c: 0.0, d: 0.0, e: -10.0, f: 80.0 })
        .offsets_and_counts(vec![0u64], vec![raw_bytes.len() as u32])
        .build();
    let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
        .scales_offsets(vec![0.5, 0.25, 1.0, 2.0], vec![10.0, -5.0, 0.0, 3.0])
        .build();
    let store = MemoryByteStore::new();
    store.insert("mem://trivial_expr.tif", raw_bytes);
    let cog = Arc::new(OpenedCog::from_index(1, "mem://trivial_expr.tif", index));
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let bbox = [0.0, 0.0, 80.0, 80.0];
    let crs = CrsModel::Epsg3857;

    let ortho = OrthoOptions::default();

    // Compare SingleBand vs ExprVm("b1") across RawRgba and RawF32, unscale=false and true.
    let single_direct = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 4000.0),
        colormap: ColormapName::Viridis,
    };
    let single_vm = RenderStyle::ExprVm {
        prog: ExprProgram::compile("b1").unwrap(),
        rescale: (0.0, 4000.0),
        colormap: ColormapName::Viridis,
    };
    for fmt in [OutputFormat::RawRgba, OutputFormat::RawF32] {
        for unscale in [false, true] {
            let mut direct = single_direct.clone();
            if unscale && fmt == OutputFormat::RawRgba {
                crate::plan::dims::apply_unscale_cogs(
                    &mut direct,
                    std::slice::from_ref(&cog),
                    None,
                );
            }
            let a = render_crs_bbox_style_with_ortho(
                &ctx,
                std::slice::from_ref(&cog),
                bbox,
                &crs,
                8,
                8,
                None,
                &direct,
                ResampleMode::Nearest,
                fmt,
                None,
                None,
                None,
                true,
                unscale,
                &ortho,
            )
            .await
            .unwrap();
            let b = render_crs_bbox_style_with_ortho(
                &ctx,
                std::slice::from_ref(&cog),
                bbox,
                &crs,
                8,
                8,
                None,
                &single_vm,
                ResampleMode::Nearest,
                fmt,
                None,
                None,
                None,
                true,
                unscale,
                &ortho,
            )
            .await
            .unwrap();
            assert_eq!(a, b, "SingleBand vs ExprVm mismatch for {fmt:?} unscale={unscale}");
        }
    }

    // Compare Rgb([4, 3, 2]) vs ExprRgb(["b4", "b3", "b2"]) across RawRgba and RawF32.
    let rgb_direct = RenderStyle::Rgb {
        bands_1based: [4, 3, 2],
        rescale_min: [0.0, 0.0, 0.0],
        rescale_max: [6000.0, 4000.0, 4000.0],
    };
    let rgb_vm = RenderStyle::ExprRgb {
        progs: [
            ExprProgram::compile("b4").unwrap(),
            ExprProgram::compile("b3").unwrap(),
            ExprProgram::compile("b2").unwrap(),
        ],
        rescale_min: [0.0, 0.0, 0.0],
        rescale_max: [6000.0, 4000.0, 4000.0],
    };
    for fmt in [OutputFormat::RawRgba, OutputFormat::RawF32] {
        for unscale in [false, true] {
            let mut direct = rgb_direct.clone();
            if unscale && fmt == OutputFormat::RawRgba {
                crate::plan::dims::apply_unscale_cogs(
                    &mut direct,
                    std::slice::from_ref(&cog),
                    None,
                );
            }
            let a = render_crs_bbox_style_with_ortho(
                &ctx,
                std::slice::from_ref(&cog),
                bbox,
                &crs,
                8,
                8,
                None,
                &direct,
                ResampleMode::Nearest,
                fmt,
                None,
                None,
                None,
                true,
                unscale,
                &ortho,
            )
            .await
            .unwrap();
            let b = render_crs_bbox_style_with_ortho(
                &ctx,
                std::slice::from_ref(&cog),
                bbox,
                &crs,
                8,
                8,
                None,
                &rgb_vm,
                ResampleMode::Nearest,
                fmt,
                None,
                None,
                None,
                true,
                unscale,
                &ortho,
            )
            .await
            .unwrap();
            assert_eq!(a, b, "Rgb vs ExprRgb mismatch for {fmt:?} unscale={unscale}");
        }
    }
}

#[test]
fn split_expression_outputs_and_resolve_preset() {
    assert_eq!(
        split_expression_outputs("b1;b2;b3", 15).unwrap(),
        vec!["b1", "b2", "b3"]
    );
    assert_eq!(
        split_expression_outputs(" (b2-b1)/(b2+b1) ; ; b3*2 ; ", 15).unwrap(),
        vec!["(b2-b1)/(b2+b1)", "b3*2"]
    );
    assert!(split_expression_outputs("  ; ; ", 15).is_err());
    assert!(split_expression_outputs("b1;b2;b3;b4", 3).is_err());

    assert_eq!(
        resolve_expression_preset("  NDVI  "),
        Some(SpectralExpr::NormalizedDiff)
    );
    assert_eq!(resolve_expression_preset("sar_rgb"), Some(SpectralExpr::SarRgb));
    assert_eq!(resolve_expression_preset("b1 + b2"), None);
}

#[test]
fn expr_cache_evicts_lru_without_clear_all_storm() {
    let cache: ExprCache<String> = ExprCache::new(MAX_EXPR_CACHE_ENTRIES);
    for i in 0..MAX_EXPR_CACHE_ENTRIES {
        let expr = format!("b1 + {i}");
        let prog = ExprProgram::compile(&expr).unwrap();
        cache.insert(expr, prog);
    }
    assert_eq!(cache.len(), MAX_EXPR_CACHE_ENTRIES);

    // Touch the oldest entry (`b1 + 0`) so `b1 + 1` becomes the least-recently-used entry.
    assert!(cache.get("b1 + 0").is_some());

    // Inserting the 513th distinct expression must evict only `b1 + 1`, keeping 512 entries warm.
    let expr_512 = format!("b1 + {MAX_EXPR_CACHE_ENTRIES}");
    let prog_512 = ExprProgram::compile(&expr_512).unwrap();
    cache.insert(expr_512.clone(), prog_512);

    assert_eq!(cache.len(), MAX_EXPR_CACHE_ENTRIES);
    assert!(cache.contains_key("b1 + 0"), "recently touched entry must stay warm");
    assert!(!cache.contains_key("b1 + 1"), "least-recently-used entry must be evicted");
    assert!(cache.contains_key(&expr_512), "newly inserted entry must be cached");
    for i in 2..MAX_EXPR_CACHE_ENTRIES {
        assert!(
            cache.contains_key(&format!("b1 + {i}")),
            "warm entry b1 + {i} must not be cleared"
        );
    }

    // Also exercise compile_expr_cached end-to-end across 513 distinct expressions.
    for i in 0..=MAX_EXPR_CACHE_ENTRIES {
        compile_expr_cached(&format!("b1 * 1 + {i}"), ExprProgram::MAX_OPS).unwrap();
    }
    let default_cache = EXPR_DEFAULT_CACHE.get().expect("default cache initialized");
    assert_eq!(default_cache.len(), MAX_EXPR_CACHE_ENTRIES);
}

#[test]
fn rescale_pairs_inline_to_heap_spill_and_equality() {
    let mut pairs = RescalePairs::new();
    assert!(pairs.is_empty());
    assert_eq!(pairs.len(), 0);
    assert_eq!(pairs, RescalePairs::default());
    assert_eq!(pairs, RescalePairs::empty());
    assert_eq!(pairs.as_slice(), &[]);
    assert!(matches!(pairs.0, RescalePairsInner::Inline { len: 0, .. }));

    let sample = [
        (0.0, 1.0),
        (10.0, 20.0),
        (-1.0, 1.0),
        (100.0, 255.0),
        (2.0, 4.0),
        (5.0, 10.0),
    ];

    for (idx, &pair) in sample.iter().enumerate() {
        pairs.push(pair);
        let expected_len = idx + 1;
        assert_eq!(pairs.len(), expected_len);
        assert!(!pairs.is_empty());
        assert_eq!(pairs.as_slice(), &sample[..expected_len]);
        assert_eq!(&*pairs, &sample[..expected_len]);
        if expected_len <= 4 {
            assert!(matches!(
                pairs.0,
                RescalePairsInner::Inline { len, .. } if len as usize == expected_len
            ));
        } else {
            assert!(matches!(pairs.0, RescalePairsInner::Heap(_)));
        }
    }

    let one = RescalePairs::one((0.0, 1.0));
    assert_eq!(one.len(), 1);
    assert_eq!(one.as_slice(), &[(0.0, 1.0)]);

    let from_iter =
        RescalePairs::try_from_iter(sample.iter().copied().map(Ok::<_, ()>)).unwrap();
    assert_eq!(from_iter, pairs);
    assert_eq!(from_iter.as_slice(), &sample[..]);
    assert!(from_iter == sample[..]);
}
