use super::*;
use crate::ExprProgram;
use cogzilla_io::MemoryByteStore;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_zonal::PolygonMaskCrsExt;
use cogzilla_zonal::zone_types::{ZoneFeature, ZoneGeometry, ZoneValue};
use std::collections::BTreeMap;

fn make_cog(vals: &[f32], w: u32, h: u32, bbox: [f64; 4]) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .build_f32_planes(&[vals.to_vec()])
}

fn square_poly(x0: f64, y0: f64, x1: f64, y1: f64) -> ZoneGeometry {
    ZoneGeometry::Polygon(vec![vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]])
}

#[test]
fn burn_zones_to_geobox_rasterizes_polygon_labels() {
    let geobox = GeoBox::from_bbox([-10.0, 40.0, -9.0, 41.0], CrsModel::WGS84, 8, 8).unwrap();
    let feat = ZoneFeature {
        id: Some(ZoneValue::Int(1)),
        properties: BTreeMap::new(),
        geometry: square_poly(-10.0, 40.0, -9.5, 41.0),
        srid: None,
    };
    let burned = burn_zones_to_geobox(
        &geobox,
        &[feat],
        &CrsModel::WGS84,
        BurnMode::Constant {
            fill_value: 1,
            background: 0,
            all_touched: false,
        },
    )
    .unwrap();
    match burned {
        BurnedLabels::I32 {
            data,
            width,
            height,
        } => {
            assert_eq!((width, height), (8, 8));
            assert_eq!(data.len(), 64);
            let non_zero = data.iter().filter(|&&l| l != 0).count();
            assert_eq!(non_zero, 32);
        }
        other => panic!("expected BurnedLabels::I32, got {other:?}"),
    }
}

#[tokio::test]
async fn compute_native_exact_multi_cog_expr_stats_covers_ndvi_nodata_empty_and_errors() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let mut nir = vec![0.8f32; 64];
    let red = vec![0.2f32; 64];
    // Mark first 8 pixels as NaN (nodata)
    for v in &mut nir[..8] {
        *v = f32::NAN;
    }
    let store = MemoryByteStore::new();
    store.insert("mem://nir.tif", make_cog(&nir, 8, 8, bbox));
    store.insert("mem://red.tif", make_cog(&red, 8, 8, bbox));
    store.insert("mem://other.tif", make_cog(&[1.0; 16], 4, 4, bbox));
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let c_nir = ctx.open_cog("mem://nir.tif").await.unwrap();
    let c_red = ctx.open_cog("mem://red.tif").await.unwrap();
    let c_other = ctx.open_cog("mem://other.tif").await.unwrap();

    let (pm, _) =
        PolygonMask::from_zone_geometry_in_crs(&square_poly(-10.0, 40.0, -9.0, 41.0), None)
            .unwrap();
    let prog = ExprProgram::compile("(b1-b2)/(b1+b2)").unwrap();
    let exprs = vec![("ndvi".to_string(), prog)];
    let stats_opts = StatsOptions::default();

    // Empty cogs -> BadRequest
    let err_empty = compute_native_exact_multi_cog_expr_stats(
        &ctx,
        &[],
        &MultiCogExprStatsParams {
            slot_bands: None,
            pm: &pm,
            max_size: 64,
            unscale: false,
            nodata_override: None,
            exprs: &exprs,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap_err();
    assert!(matches!(err_empty, TilerError::BadRequest(_)));

    // 2-COG NDVI expression with nodata exclusion -> mean == 0.6
    let res = compute_native_exact_multi_cog_expr_stats(
        &ctx,
        &[c_nir.clone(), c_red.clone()],
        &MultiCogExprStatsParams {
            slot_bands: None,
            pm: &pm,
            max_size: 64,
            unscale: false,
            nodata_override: None,
            exprs: &exprs,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert!((res["b1"]["mean"].as_f64().unwrap() - 0.6).abs() < 1e-4);
    assert!(res["b1"]["valid_percent"].as_f64().unwrap() < 95.0);

    // Disjoint polygon -> empty stats (valid_pixels == 0)
    let (pm_out, _) =
        PolygonMask::from_zone_geometry_in_crs(&square_poly(5.0, 5.0, 6.0, 6.0), None).unwrap();
    let empty = compute_native_exact_multi_cog_expr_stats(
        &ctx,
        &[c_nir.clone(), c_red],
        &MultiCogExprStatsParams {
            slot_bands: None,
            pm: &pm_out,
            max_size: 64,
            unscale: false,
            nodata_override: None,
            exprs: &exprs,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(empty["b1"]["valid_pixels"].as_f64().unwrap_or(0.0), 0.0);

    // Heterogeneous grids -> Ok(None) fallback
    let hetero = compute_native_exact_multi_cog_expr_stats(
        &ctx,
        &[c_nir, c_other],
        &MultiCogExprStatsParams {
            slot_bands: None,
            pm: &pm,
            max_size: 64,
            unscale: false,
            nodata_override: None,
            exprs: &exprs,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap();
    assert!(hetero.is_none());
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn compute_native_exact_mosaic_fold_stats_covers_mean_count_errors_and_hetero() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert("mem://s1.tif", make_cog(&[10.0; 64], 8, 8, bbox));
    store.insert("mem://s2.tif", make_cog(&[30.0; 64], 8, 8, bbox));
    store.insert("mem://other.tif", make_cog(&[5.0; 16], 4, 4, bbox));
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let s1 = ctx.open_cog("mem://s1.tif").await.unwrap();
    let s2 = ctx.open_cog("mem://s2.tif").await.unwrap();
    let other = ctx.open_cog("mem://other.tif").await.unwrap();

    let (pm, _) =
        PolygonMask::from_zone_geometry_in_crs(&square_poly(-10.0, 40.0, -9.0, 41.0), None)
            .unwrap();
    let stats_opts = StatsOptions::default();

    // Empty assets -> Ok(None)
    assert!(
        compute_native_exact_mosaic_fold_stats(
            &ctx,
            &[],
            &MosaicFoldStatsParams {
                pm: &pm,
                max_size: 64,
                unscale: false,
                nodata_override: None,
                method: Selection::Mean,
                quality_expr: None,
                max_fold_bytes: 16 * 1024 * 1024,
                opts: &stats_opts,
            },
        )
        .await
        .unwrap()
        .is_none()
    );

    // Two co-registered scenes with Mean -> 20.0
    let (mean_val, used) = compute_native_exact_mosaic_fold_stats(
        &ctx,
        &[
            ("mem://s1.tif".into(), s1.clone()),
            ("mem://s2.tif".into(), s2.clone()),
        ],
        &MosaicFoldStatsParams {
            pm: &pm,
            max_size: 64,
            unscale: false,
            nodata_override: None,
            method: Selection::Mean,
            quality_expr: None,
            max_fold_bytes: 16 * 1024 * 1024,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert!((mean_val["b1"]["mean"].as_f64().unwrap() - 20.0).abs() < 1e-4);
    assert_eq!(used.len(), 2);

    // Selection::Count -> 2.0
    let (cnt_val, _) = compute_native_exact_mosaic_fold_stats(
        &ctx,
        &[
            ("mem://s1.tif".into(), s1.clone()),
            ("mem://s2.tif".into(), s2.clone()),
        ],
        &MosaicFoldStatsParams {
            pm: &pm,
            max_size: 64,
            unscale: false,
            nodata_override: None,
            method: Selection::Count,
            quality_expr: None,
            max_fold_bytes: 16 * 1024 * 1024,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert!((cnt_val["b1"]["mean"].as_f64().unwrap() - 2.0).abs() < 1e-4);

    // LastBandLow on 1-band scenes -> BadRequest
    let err = compute_native_exact_mosaic_fold_stats(
        &ctx,
        &[
            ("mem://s1.tif".into(), s1.clone()),
            ("mem://s2.tif".into(), s2),
        ],
        &MosaicFoldStatsParams {
            pm: &pm,
            max_size: 64,
            unscale: false,
            nodata_override: None,
            method: Selection::LastBandLow,
            quality_expr: None,
            max_fold_bytes: 16 * 1024 * 1024,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Heterogeneous grids -> Ok(None)
    assert!(
        compute_native_exact_mosaic_fold_stats(
            &ctx,
            &[
                ("mem://s1.tif".into(), s1),
                ("mem://other.tif".into(), other)
            ],
            &MosaicFoldStatsParams {
                pm: &pm,
                max_size: 64,
                unscale: false,
                nodata_override: None,
                method: Selection::Mean,
                quality_expr: None,
                max_fold_bytes: 16 * 1024 * 1024,
                opts: &stats_opts,
            },
        )
        .await
        .unwrap()
        .is_none()
    );
}

#[tokio::test]
async fn multi_cog_and_mosaic_fold_enforce_working_mem_and_preserve_400_caps_1904() {
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};

    // 1024x1024 1-band f32 COGs so pre-fetch / fold estimates exceed the 8 MiB reserve threshold.
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let vals = vec![10.0f32; 1024 * 1024];
    let tif = make_cog(&vals, 1024, 1024, bbox);
    let (pm, _) =
        PolygonMask::from_zone_geometry_in_crs(&square_poly(-10.0, 40.0, -9.0, 41.0), None)
            .unwrap();
    let prog = ExprProgram::compile("b1+b2").unwrap();
    let exprs = vec![("sum".to_string(), prog)];
    let stats_opts = StatsOptions::default();

    // 1. Multi-COG expr: oversized (16 MiB budget) -> WorkError::TooLarge before fetching tiles.
    let store1 = MemoryByteStore::new();
    store1.insert("mem://a.tif", tif.clone());
    store1.insert("mem://b.tif", tif.clone());
    let tight = Arc::new(WorkingMemoryBudget::new(16 * 1024 * 1024));
    let ctx1 = TilerContext::new(store1, 4 * 1024 * 1024).with_working_mem(Arc::clone(&tight));
    let a1 = ctx1.open_cog("mem://a.tif").await.unwrap();
    let b1 = ctx1.open_cog("mem://b.tif").await.unwrap();
    let err_mc = compute_native_exact_multi_cog_expr_stats(
        &ctx1,
        &[a1.clone(), b1.clone()],
        &MultiCogExprStatsParams {
            slot_bands: None,
            pm: &pm,
            max_size: 2048,
            unscale: false,
            nodata_override: None,
            exprs: &exprs,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_mc, TilerError::Work(WorkError::TooLarge { .. })),
        "expected WorkError::TooLarge for multi-COG expr, got {err_mc:?}"
    );
    assert_eq!(tight.snapshot().live_bytes, 0);

    // 2. Multi-COG expr: contended (96 MiB budget with 64 MiB held -> 32 MiB free < 68 MiB) -> WorkError::Busy.
    let store2 = MemoryByteStore::new();
    store2.insert("mem://a.tif", tif.clone());
    store2.insert("mem://b.tif", tif);
    let shared = Arc::new(WorkingMemoryBudget::new(96 * 1024 * 1024));
    let ctx2 = TilerContext::new(store2, 4 * 1024 * 1024).with_working_mem(Arc::clone(&shared));
    let a2 = ctx2.open_cog("mem://a.tif").await.unwrap();
    let b2 = ctx2.open_cog("mem://b.tif").await.unwrap();
    let held = shared.try_acquire(64 * 1024 * 1024).unwrap();
    let err_mc_busy = compute_native_exact_multi_cog_expr_stats(
        &ctx2,
        &[a2.clone(), b2.clone()],
        &MultiCogExprStatsParams {
            slot_bands: None,
            pm: &pm,
            max_size: 2048,
            unscale: false,
            nodata_override: None,
            exprs: &exprs,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_mc_busy, TilerError::Work(WorkError::Busy { .. })),
        "expected WorkError::Busy for multi-COG expr, got {err_mc_busy:?}"
    );

    #[cfg(feature = "mosaic")]
    {
        // 3. Mosaic fold: route-specific 400 cap (`max_fold_bytes`) MUST stay BadRequest even on tight budget.
        let err_400 = compute_native_exact_mosaic_fold_stats(
            &ctx1,
            &[
                ("mem://a.tif".into(), a1.clone()),
                ("mem://b.tif".into(), b1.clone()),
            ],
            &MosaicFoldStatsParams {
                pm: &pm,
                max_size: 2048,
                unscale: false,
                nodata_override: None,
                method: Selection::Mean,
                quality_expr: None,
                max_fold_bytes: 1024,
                opts: &stats_opts,
            },
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_400, TilerError::BadRequest(_)),
            "route-specific max_fold_bytes cap must remain BadRequest (400), got {err_400:?}"
        );

        // 4. Mosaic fold: oversized working_mem (16 MiB budget, generous 256 MiB max_fold_bytes) -> TooLarge.
        let err_mf = compute_native_exact_mosaic_fold_stats(
            &ctx1,
            &[("mem://a.tif".into(), a1), ("mem://b.tif".into(), b1)],
            &MosaicFoldStatsParams {
                pm: &pm,
                max_size: 2048,
                unscale: false,
                nodata_override: None,
                method: Selection::Mean,
                quality_expr: None,
                max_fold_bytes: 256 * 1024 * 1024,
                opts: &stats_opts,
            },
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_mf, TilerError::Work(WorkError::TooLarge { .. })),
            "expected WorkError::TooLarge for mosaic fold, got {err_mf:?}"
        );
        assert_eq!(tight.snapshot().live_bytes, 0);

        // 5. Mosaic fold: contended (64 MiB budget with 56 MiB held) -> Busy.
        let err_mf_busy = compute_native_exact_mosaic_fold_stats(
            &ctx2,
            &[("mem://a.tif".into(), a2), ("mem://b.tif".into(), b2)],
            &MosaicFoldStatsParams {
                pm: &pm,
                max_size: 2048,
                unscale: false,
                nodata_override: None,
                method: Selection::Mean,
                quality_expr: None,
                max_fold_bytes: 256 * 1024 * 1024,
                opts: &stats_opts,
            },
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_mf_busy, TilerError::Work(WorkError::Busy { .. })),
            "expected WorkError::Busy for mosaic fold, got {err_mf_busy:?}"
        );
    }
    drop(held);
    assert_eq!(shared.snapshot().live_bytes, 0);
}

#[tokio::test]
async fn cross_pipeline_exact_coverage_parity_with_varying_values_fractional_edges_and_nodata_1904()
{
    use crate::cog_reader::CogReader;
    use crate::plan::ReadOpts;
    use crate::statistics::compute_statistics_with_options;
    use crate::zonal_ext::dataset::compute_dataset_polygon_stats;

    // 16x16 WGS84 Float32 raster on [-10, 40, -9, 41] (cell size = 0.0625 deg):
    // varying pixel values + NaN nodata on both an interior cell and a fractional-edge cell.
    let (w, h) = (16usize, 16usize);
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let v = if (x == 5 && y == 6) || (x == 2 && y == 6) {
                f32::NAN
            } else {
                10.0 + (x as f32) * 3.0 + (y as f32) * 7.0
            };
            pixels.push(v);
        }
    }
    // Fractional-edge polygon splitting boundary columns (2 and 11) and rows (3 and 13) in half.
    let poly = square_poly(-9.84375, 40.15625, -9.28125, 40.78125);
    let (pm, _) = PolygonMask::from_zone_geometry_in_crs(&poly, None).unwrap();

    let store = MemoryByteStore::new();
    // A second TIFF has the same 16x16 values in a real overview. Replicate
    // each source cell 2x2 so overview averaging preserves the nodata pattern.
    let mut fine = Vec::with_capacity(4 * w * h);
    for y in 0..2 * h {
        for x in 0..2 * w {
            fine.push(pixels[(y / 2) * w + x / 2]);
        }
    }
    let pyramid = GeoTiffBuilder::new((2 * w) as u32, (2 * h) as u32)
        .bounds(bbox)
        .options(cogzilla_tiff::geotiff::GeoTiffWriteOptions {
            tile_size: Some(16),
            overviews: true,
            ..Default::default()
        })
        .build_f32_planes(&[fine]);
    store.insert("mem://pyramid.tif", pyramid);
    store.insert(
        "mem://parity.tif",
        make_cog(&pixels, w as u32, h as u32, bbox),
    );
    store.insert(
        "mem://dummy.tif",
        make_cog(&vec![1.0f32; w * h], w as u32, h as u32, bbox),
    );
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let cog = ctx.open_cog("mem://parity.tif").await.unwrap();
    let dummy = ctx.open_cog("mem://dummy.tif").await.unwrap();
    let crs = ctx.get_or_build_crs(&cog).unwrap();
    let stats_opts = StatsOptions::default();

    // Route 1: zonal_native::compute_native_exact_polygon_stats (ExactAreaFraction)
    let r_native =
        compute_native_exact_polygon_stats(&ctx, &cog, &crs, &pm, 64, false, None, &stats_opts)
            .await
            .unwrap()
            .unwrap();

    // Route 2: statistics::compute_statistics_with_options (ExactAreaFraction, no explicit dims)
    let r_stats =
        compute_statistics_with_options(&ctx, &cog, 64, Some(&pm), false, None, &stats_opts)
            .await
            .unwrap();

    // Route 3: zonal_ext::native::compute_native_exact_multi_cog_expr_stats (`b1`, ExactAreaFraction)
    let exprs = vec![("b1".to_string(), ExprProgram::compile("b1").unwrap())];
    let r_multi = compute_native_exact_multi_cog_expr_stats(
        &ctx,
        &[cog.clone(), dummy.clone()],
        &MultiCogExprStatsParams {
            slot_bands: None,
            pm: &pm,
            max_size: 64,
            unscale: false,
            nodata_override: None,
            exprs: &exprs,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap()
    .unwrap();

    // Route 4: zonal_ext::dataset::compute_dataset_polygon_stats (ExactAreaFraction on full 16x16 grid)
    let reader = CogReader::open(Arc::clone(&ctx), "mem://parity.tif")
        .await
        .unwrap();
    let r_dataset =
        compute_dataset_polygon_stats(&reader, &pm, bbox, 16, &ReadOpts::default(), &stats_opts)
            .await
            .unwrap();

    let assert_same_stats =
        |name: &str, actual: &serde_json::Value, expected: &serde_json::Value| {
            for metric in [
                "count",
                "min",
                "max",
                "mean",
                "std",
                "sum",
                "percentile_2",
                "percentile_98",
            ] {
                let expected = expected["b1"][metric].as_f64().unwrap();
                assert_eq!(
                    actual["b1"][metric].as_f64(),
                    Some(expected),
                    "{name}: {metric}"
                );
            }
        };
    let reference = &r_native["b1"];
    let ref_count = reference["count"].as_f64().unwrap();
    let ref_sum = reference["sum"].as_f64().unwrap();
    // Fractional polygon (9.0 x 10.0 = 90.0 cells minus 1.0 interior NaN and 0.5 edge NaN = 88.5)
    // with exact coverage-weighted sum 7599.0.
    assert!(
        (ref_count - 88.5).abs() < 1e-4,
        "expected fractional count 88.5, got {ref_count}"
    );
    assert!(
        (ref_sum - 7599.0).abs() < 1e-3,
        "expected exact coverage-weighted sum 7599.0, got {ref_sum}"
    );

    let mut routes: Vec<(&str, serde_json::Value)> = vec![
        ("statistics", r_stats),
        ("multi_cog_expr", r_multi),
        ("dataset_stream", r_dataset),
    ];

    let pyramid = ctx.open_cog("mem://pyramid.tif").await.unwrap();
    assert_eq!(
        (pyramid.index.ifds[1].width, pyramid.index.ifds[1].height),
        (16, 16)
    );
    let overview_opts = StatsOptions {
        max_size_explicit: true,
        ..stats_opts.clone()
    };
    // The native single-COG path declines downsampling. Give the polygon a
    // full-extent shell so its fallback grid aligns with the reader grid.
    let ZoneGeometry::Polygon(mut shell) = square_poly(bbox[0], bbox[1], bbox[2], bbox[3]) else {
        unreachable!();
    };
    let ZoneGeometry::Polygon(hole) = poly.clone() else {
        unreachable!()
    };
    shell.extend(hole);
    let (cutout, _) =
        PolygonMask::from_zone_geometry_in_crs(&ZoneGeometry::Polygon(shell), None).unwrap();
    let overview_stats = compute_statistics_with_options(
        &ctx,
        &pyramid,
        16,
        Some(&cutout),
        false,
        None,
        &overview_opts,
    )
    .await
    .unwrap();
    let overview_native = compute_native_exact_polygon_stats(
        &ctx,
        &cog,
        &crs,
        &cutout,
        16,
        false,
        None,
        &overview_opts,
    )
    .await
    .unwrap()
    .unwrap();
    let pyramid_reader = CogReader::open(Arc::clone(&ctx), "mem://pyramid.tif")
        .await
        .unwrap();
    let overview_stream = compute_dataset_polygon_stats(
        &pyramid_reader,
        &cutout,
        bbox,
        16,
        &ReadOpts::default(),
        &overview_opts,
    )
    .await
    .unwrap();
    assert_eq!(overview_native["b1"]["count"].as_f64(), Some(165.5));
    assert_same_stats("overview", &overview_stats, &overview_native);
    assert_same_stats("stream pyramid", &overview_stream, &overview_native);

    #[cfg(feature = "mosaic")]
    {
        // Route 5: zonal_ext::native::compute_native_exact_mosaic_fold_stats (Selection::Mean
        // over two co-registered copies of the same raster so nodata pixels stay nodata).
        let (r_mosaic, _) = compute_native_exact_mosaic_fold_stats(
            &ctx,
            &[
                ("mem://parity.tif".into(), cog.clone()),
                ("mem://parity_copy.tif".into(), cog.clone()),
            ],
            &MosaicFoldStatsParams {
                pm: &pm,
                max_size: 64,
                unscale: false,
                nodata_override: None,
                method: Selection::Mean,
                quality_expr: None,
                max_fold_bytes: 16 * 1024 * 1024,
                opts: &stats_opts,
            },
        )
        .await
        .unwrap()
        .unwrap();
        routes.push(("mosaic_fold", r_mosaic));
    }

    #[cfg(feature = "zarr")]
    {
        // Route 6: zarr::zonal::compute_zarr_mask_stats_bands_with_ctx on identical 16x16 WGS84 grid & pixel values.
        use crate::zarr::cache::ZarrCaches;
        use crate::zarr::ctx::ZarrVarCtx;
        use crate::zarr::render::ZarrBandSelection;
        use crate::zarr::zonal::{ZarrMaskStatsRequest, compute_zarr_mask_stats_bands_with_ctx};
        use cogzilla_raster::Affine2D;
        use cogzilla_zarr::{
            ArrangedDims, ArrayMeta, MemoryStore, SelectedVariable, ZarrCrs, ZarrGeo, ZarrGrid,
        };

        let mut zstore = MemoryStore::new();
        let raw_bytes: Vec<u8> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
        zstore.insert("var/0.0", raw_bytes);
        let meta = ArrayMeta::from_v2_value(
            &serde_json::json!({
                "zarr_format": 2,
                "shape": [h, w],
                "chunks": [h, w],
                "dtype": "<f4",
                "compressor": null,
                "fill_value": "NaN",
                "order": "C",
                "filters": null
            }),
            Some(&serde_json::json!({ "_ARRAY_DIMENSIONS": ["y", "x"] })),
        )
        .unwrap();
        let dims = ArrangedDims {
            rank: 2,
            x_axis: 1,
            y_axis: 0,
            x_name: Some("x".to_string()),
            y_name: Some("y".to_string()),
            non_spatial: Vec::new(),
        };
        let geo = ZarrGeo {
            crs: ZarrCrs {
                model: CrsModel::WGS84,
                epsg: Some(4326),
                description: "EPSG:4326".to_string(),
            },
            grid: ZarrGrid::Regular(Affine2D {
                a: 1.0 / (w as f64),
                b: 0.0,
                c: bbox[0],
                d: 0.0,
                e: -1.0 / (h as f64),
                f: bbox[3],
            }),
            width: w as u32,
            height: h as u32,
            bounds: bbox,
            x_dim: "x".to_string(),
            y_dim: "y".to_string(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        };
        let sel_var = SelectedVariable {
            name: "var".to_string(),
            store_prefix: "var".to_string(),
            meta: &meta,
            dims,
            valid_min: None,
            valid_max: None,
        };
        let caches = ZarrCaches::new();
        let selection = ZarrBandSelection::Single(Vec::new());
        let single = [("b1".to_string(), selection)];
        let caps = cogzilla_zarr::ZarrCaps::from_env();
        let r_zarr = compute_zarr_mask_stats_bands_with_ctx(
            ZarrVarCtx::new(&zstore, &caches, &sel_var),
            &ZarrMaskStatsRequest {
                gpu_backend: None,
                stats: None,
                geo: &geo,
                mask: &pm,
                area_weighted: stats_opts.area_weighted,
                unscale: false,
                nodata: None,
                opts: &stats_opts,
                empty_if_outside: false,
                temporal_gpu: None,
            },
            &caps,
            &single,
            None,
        )
        .await
        .unwrap();
        routes.push(("zarr_zonal", r_zarr));
    }

    for (name, val) in &routes {
        assert_same_stats(name, val, &r_native);
    }

    // Contrast with CoverageModel::AllTouchedBinary (explicit width/height):
    // binary all-touched counts half-covered edge pixels at weight 1.0 instead of 0.5.
    let explicit_opts = StatsOptions {
        width: Some(16),
        height: Some(16),
        ..StatsOptions::default()
    };
    let r_binary =
        compute_statistics_with_options(&ctx, &cog, 64, Some(&pm), false, None, &explicit_opts)
            .await
            .unwrap();
    assert_eq!(
        crate::CoverageModel::for_statistics(&stats_opts),
        crate::CoverageModel::ExactAreaFraction
    );
    assert_eq!(
        crate::CoverageModel::for_statistics(&explicit_opts),
        crate::CoverageModel::AllTouchedBinary
    );
    let binary_count = r_binary["b1"]["count"].as_f64().unwrap();
    assert!(
        binary_count > ref_count + 5.0,
        "AllTouchedBinary count ({binary_count}) must exceed ExactAreaFraction count ({ref_count}) on fractional edges"
    );

    // On the source grid the polygon spans 9 x 10 pixels. At scale three, each
    // half-pixel edge hits two sub-cells, giving 28 x 31 touched sub-cells.
    #[cfg(feature = "mosaic")]
    {
        assert_eq!(
            crate::CoverageModel::for_pgstac(3),
            Ok(crate::CoverageModel::SubCellGrid(3))
        );
        let shape = crate::pgstac_ops::rings_on_grid(&pm, bbox, (w, h), false);
        let subcell = crate::pgstac_ops::compute_band_statistics_from_planes(
            vec![pixels.iter().copied().map(f64::from).collect()],
            &["b1".into()],
            &shape,
            w,
            h,
            &crate::zonal_grid::StatsOptions::default(),
            3,
            false,
        )
        .unwrap();
        // Exclude the interior nodata pixel (9 cells) and the edge nodata pixel (6).
        let count = subcell["b1"]["count"].as_f64().unwrap();
        assert!(ref_count < count && count < binary_count);
        assert!((count - (28.0 * 31.0 - 15.0) / 9.0).abs() < 1e-4, "{count}");
    }
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn mosaic_median_fold_grows_working_mem_lease_across_scenes_1904() {
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};

    // 512x512 1-band f32 COGs (1 MiB per scene):
    // - 1-scene Median estimate: 14 MiB (single-scene native exact fast path)
    // - 14-scene Median estimate: max(fold 16 MiB, eval 13 MiB) = 16 MiB
    let (w, h) = (512u32, 512u32);
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let (pm, _) =
        PolygonMask::from_zone_geometry_in_crs(&square_poly(-10.0, 40.0, -9.0, 41.0), None)
            .unwrap();
    let stats_opts = StatsOptions {
        area_weighted: false,
        ..StatsOptions::default()
    };

    let store = MemoryByteStore::new();
    for i in 0..14usize {
        let val = (i + 1) as f32;
        store.insert(
            format!("mem://s{i}.tif"),
            make_cog(&vec![val; (w * h) as usize], w, h, bbox),
        );
    }

    // The 14 MiB budget fits one scene. Fourteen scenes require 16 MiB.
    let mid_budget = Arc::new(WorkingMemoryBudget::new(14 * 1024 * 1024));
    let ctx_mid =
        TilerContext::new(store.clone(), 4 * 1024 * 1024).with_working_mem(Arc::clone(&mid_budget));
    let mut cogs_mid = Vec::with_capacity(14);
    for i in 0..14usize {
        let url = format!("mem://s{i}.tif");
        let cog = ctx_mid.open_cog(&url).await.unwrap();
        cogs_mid.push((url, cog));
    }

    // 1. Single scene succeeds within the 14 MiB budget.
    let (one_res, _) = compute_native_exact_mosaic_fold_stats(
        &ctx_mid,
        &cogs_mid[..1],
        &MosaicFoldStatsParams {
            pm: &pm,
            max_size: 2048,
            unscale: false,
            nodata_override: None,
            method: Selection::Median,
            quality_expr: None,
            max_fold_bytes: 256 * 1024 * 1024,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert!((one_res["b1"]["mean"].as_f64().unwrap() - 1.0).abs() < 1e-4);
    assert_eq!(mid_budget.snapshot().live_bytes, 0);

    // 2. 14 scenes exceed the 14 MiB budget as the median fold lease grows -> WorkError::TooLarge.
    let err_multi = compute_native_exact_mosaic_fold_stats(
        &ctx_mid,
        &cogs_mid,
        &MosaicFoldStatsParams {
            pm: &pm,
            max_size: 2048,
            unscale: false,
            nodata_override: None,
            method: Selection::Median,
            quality_expr: None,
            max_fold_bytes: 256 * 1024 * 1024,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_multi, TilerError::Work(WorkError::TooLarge { .. })),
        "expected WorkError::TooLarge as multi-scene median fold grows lease, got {err_multi:?}"
    );
    assert_eq!(mid_budget.snapshot().live_bytes, 0);

    // 3. Generous 32 MiB budget succeeds for all 14 scenes (median of 1..=14 is 7.5).
    let big_budget = Arc::new(WorkingMemoryBudget::new(32 * 1024 * 1024));
    let ctx_big =
        TilerContext::new(store, 4 * 1024 * 1024).with_working_mem(Arc::clone(&big_budget));
    let mut cogs_big = Vec::with_capacity(14);
    for i in 0..14usize {
        let url = format!("mem://s{i}.tif");
        let cog = ctx_big.open_cog(&url).await.unwrap();
        cogs_big.push((url, cog));
    }
    let (all_res, used) = compute_native_exact_mosaic_fold_stats(
        &ctx_big,
        &cogs_big,
        &MosaicFoldStatsParams {
            pm: &pm,
            max_size: 2048,
            unscale: false,
            nodata_override: None,
            method: Selection::Median,
            quality_expr: None,
            max_fold_bytes: 256 * 1024 * 1024,
            opts: &stats_opts,
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(used.len(), 14);
    assert!((all_res["b1"]["mean"].as_f64().unwrap() - 7.5).abs() < 1e-4);
    assert_eq!(big_budget.snapshot().live_bytes, 0);
}
