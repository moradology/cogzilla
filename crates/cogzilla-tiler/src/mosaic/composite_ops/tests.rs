use super::*;
use crate::ExprProgram;
use cogzilla_catalog::InMemoryCatalog;
use cogzilla_io::MemoryByteStore;

use crate::mosaic::catalog_ops::{CatalogFilterParams, ResolvedMosaic};
use crate::test_support::{
    band_style, bytes_to_f32s as decode_f32_le, bytes_to_f64s as decode_f64_le, rect_polygon,
    scene_entry,
};

#[test]
fn preflight_mosaic_scene_budget_rejects_oversized_first_f64_and_folds_1689() {
    // 4096x4096 x 3 bands x f64 First = 768 MiB + 16 MiB mask > 512 MiB cap.
    let err = preflight_mosaic_scene_working_budget(
        Selection::First,
        3,
        4096 * 4096,
        true,
        true,
        MAX_FIRST_F64_WORKING_BYTES,
        "width",
    )
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // 2048x2048 x 3 band f64 First (192 MiB + 4 MiB mask) fits 512 MiB cap.
    preflight_mosaic_scene_working_budget(
        Selection::First,
        3,
        2048 * 2048,
        true,
        true,
        MAX_FIRST_F64_WORKING_BYTES,
        "width",
    )
    .expect("2048x2048x3 First f64 fits cap");

    // Mean working set (4 bands * 4096x4096 * f32 acc) exceeding 64 MiB cap is rejected before rendering.
    let err_mean = preflight_mosaic_scene_working_budget(
        Selection::Mean,
        4,
        4096 * 4096,
        false,
        false,
        MAX_MEDIAN_BUFFER_BYTES,
        "width",
    )
    .unwrap_err();
    assert!(matches!(err_mean, TilerError::BadRequest(_)));
}

fn make_f32_cog(
    planes: &[Vec<f32>],
    w: u32,
    h: u32,
    bbox: [f64; 4],
    nodata: Option<f32>,
) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .nodata(nodata.map(f64::from))
        .build_f32_planes(planes)
}

fn make_f64_cog(
    planes: &[Vec<f64>],
    w: u32,
    h: u32,
    bbox: [f64; 4],
    nodata: Option<f64>,
) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .nodata(nodata)
        .build_f64_planes(planes)
}

fn make_u8_cog(planes: &[Vec<u8>], w: u32, h: u32, bbox: [f64; 4], nodata: Option<u8>) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .nodata(nodata.map(f64::from))
        .build_u8_planes(planes)
}

fn default_bbox_opts(selection: Selection) -> MosaicBboxCompositeOpts<'static> {
    MosaicBboxCompositeOpts {
        common_nodata: None,
        output_dtype: None,
        pixel_selection: selection,
        nodata: None,
        unscale: false,
        return_mask: true,
        bidx_empty: true,
        has_expr: false,
        has_algorithm: false,
        has_custom_colormap: false,
        colormap: ColormapName::Grayscale,
        color_formula: None,
        quality_expr: None,
        count_algorithm: None,
    }
}

fn default_stats_opts(selection: Selection) -> MosaicStatsOpts<'static> {
    MosaicStatsOpts {
        pixel_selection: selection,
        nodata: None,
        unscale: false,
        resample: ResampleMode::Nearest,
        max_size: 256,
        width: None,
        height: None,
        bidx: &[],
        assets: &[],
        expr_raw: None,
        orig_expr_raw: None,
        quality_expr: None,
    }
}

fn simple_paint_fn(
    sel: Selected,
    total_px: usize,
    _bands: &RenderStyle,
    _lut: Option<&CustomColormapLookup>,
) -> Result<Vec<u8>, TilerError> {
    let mut rgba = vec![0u8; total_px * 4];
    for i in 0..total_px {
        let v = sel.values[i];
        if v.is_finite() {
            let c = v.round().clamp(0.0, 255.0) as u8;
            rgba[i * 4] = c;
            rgba[i * 4 + 1] = c;
            rgba[i * 4 + 2] = c;
            rgba[i * 4 + 3] = 255;
        }
    }
    Ok(rgba)
}

fn rect_polygon_mask(bbox: [f64; 4]) -> PolygonMask {
    rect_polygon(bbox[0], bbox[1], bbox[2], bbox[3]).0
}

#[allow(clippy::too_many_arguments)]
async fn run_composite_styled(
    tiler: &TilerContext<MemoryByteStore>,
    scenes: &[Vec<String>],
    bbox: [f64; 4],
    w: u32,
    h: u32,
    poly_mask: Option<&PolygonMask>,
    opts: &MosaicBboxCompositeOpts<'_>,
    fmt: OutputFormat,
    style: &RenderStyle,
) -> Result<(Bytes, Vec<String>, Vec<String>), TilerError> {
    render_mosaic_scenes_bbox_composite(
        tiler,
        scenes,
        bbox,
        &CrsModel::WGS84,
        w,
        h,
        poly_mask,
        opts,
        fmt,
        "application/octet-stream",
        |_, _| Ok(style.clone()),
        |_, _, _| fmt,
        |_, _| Ok(None),
        |_| ResampleMode::Nearest,
        simple_paint_fn,
        |b, _, _| Ok(b),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_composite(
    tiler: &TilerContext<MemoryByteStore>,
    scenes: &[Vec<String>],
    bbox: [f64; 4],
    w: u32,
    h: u32,
    poly_mask: Option<&PolygonMask>,
    opts: &MosaicBboxCompositeOpts<'_>,
    fmt: OutputFormat,
) -> Result<(Bytes, Vec<String>, Vec<String>), TilerError> {
    let style = single_band_style();
    run_composite_styled(tiler, scenes, bbox, w, h, poly_mask, opts, fmt, &style).await
}

async fn run_stats(
    tiler: &TilerContext<MemoryByteStore>,
    scenes: &[Vec<String>],
    bbox: [f64; 4],
    poly_mask: Option<&PolygonMask>,
    opts: &MosaicStatsOpts<'_>,
    stats_opts: &StatsOptions,
    dims: (u32, u32),
) -> Result<(serde_json::Value, Vec<String>, Vec<String>), TilerError> {
    compute_mosaic_scenes_statistics_with_fold(
        tiler,
        scenes,
        bbox,
        poly_mask,
        opts,
        stats_opts,
        |_, _| unreachable!(),
        |_, _, _| dims,
    )
    .await
}

fn single_band_style() -> RenderStyle {
    band_style(1, (0.0, 255.0), ColormapName::Grayscale)
}

#[tokio::test]
async fn bbox_composite_empty_scenes_and_all_unreadable_return_errors() {
    let tiler = TilerContext::new(MemoryByteStore::new(), 4 * 1024 * 1024);
    let opts = default_bbox_opts(Selection::First);

    let err = run_composite(
        &tiler,
        &[],
        [0.0, 0.0, 1.0, 1.0],
        4,
        4,
        None,
        &opts,
        OutputFormat::RawF32,
    )
    .await
    .expect_err("empty scenes must return OutOfBounds");
    assert!(matches!(err, TilerError::OutOfBounds(_)), "got {err:?}");

    let missing = vec![vec!["mem://composite_ops_missing_scene.tif".to_string()]];
    let err = run_composite(
        &tiler,
        &missing,
        [0.0, 0.0, 1.0, 1.0],
        4,
        4,
        None,
        &opts,
        OutputFormat::RawF32,
    )
    .await
    .expect_err("unreadable scenes must return error");
    assert!(
        matches!(err, TilerError::Upstream(_)),
        "expected BadGateway for missing asset, got: {err:?}"
    );

    // Opened scene rendering OutOfBounds succeeds cleanly across all 4 composite arms.
    let store_oob = MemoryByteStore::new();
    let oob_uri = "mem://composite_ops_oob_scene.tif";
    store_oob.insert(
        oob_uri,
        make_f32_cog(&[vec![5.0; 16]], 4, 4, [0.0, 0.0, 2.0, 2.0], None),
    );
    let tiler_oob = TilerContext::new(store_oob, 4 * 1024 * 1024);
    let oob_scenes = vec![vec![oob_uri.to_string()], vec![oob_uri.to_string()]];
    for (sel, fmt) in [
        (Selection::First, OutputFormat::RawF64),
        (Selection::Mean, OutputFormat::RawF64),
        (Selection::Mean, OutputFormat::RawF32),
        (Selection::First, OutputFormat::RawRgba),
    ] {
        let (out, used, failed) = run_composite(
            &tiler_oob,
            &oob_scenes,
            [50.0, 50.0, 52.0, 52.0],
            2,
            2,
            None,
            &default_bbox_opts(sel),
            fmt,
        )
        .await
        .unwrap();
        assert!(!out.is_empty() && used.is_empty() && failed.is_empty());

        // A fetch failure is not hidden by another scene missing the bbox.
        let with_missing = vec![
            vec![oob_uri.to_string()],
            vec!["mem://gone.tif".to_string()],
        ];
        let err = run_composite(
            &tiler_oob,
            &with_missing,
            [50.0, 50.0, 52.0, 52.0],
            2,
            2,
            None,
            &default_bbox_opts(sel),
            fmt,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::Upstream(_)), "{err:?}");
    }
}

#[tokio::test]
async fn bbox_composite_rejects_multiband_and_exprmulti_for_visual_output() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 2.0, 2.0];
    let uri = "mem://composite_ops_visual_guard.tif";
    store.insert(
        uri,
        make_f32_cog(
            &[vec![1.0; 16], vec![2.0; 16], vec![3.0; 16], vec![4.0; 16]],
            4,
            4,
            bbox,
            None,
        ),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![uri.to_string()]];
    let opts = default_bbox_opts(Selection::First);

    // MultiBand with 4 bands on visual RawRgba + Selection::First -> BadRequest.
    let err = render_mosaic_scenes_bbox_composite(
        &tiler,
        &scenes,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        &opts,
        OutputFormat::RawRgba,
        "application/octet-stream",
        |_, _| {
            Ok(RenderStyle::MultiBand {
                bands_1based: vec![1, 2, 3, 4],
            })
        },
        |_, _, _| OutputFormat::RawRgba,
        |_, _| Ok(None),
        |_| ResampleMode::Nearest,
        simple_paint_fn,
        |b, _, _| Ok(b),
    )
    .await
    .expect_err("MultiBand on visual output should be rejected");
    match err {
        TilerError::BadRequest(msg) => assert!(msg.contains("multi-band bidx"), "{msg}"),
        other => panic!("expected BadRequest, got {other:?}"),
    }

    // ExprMulti with 2 expressions on visual RawRgba + Selection::First -> BadRequest.
    let err = render_mosaic_scenes_bbox_composite(
        &tiler,
        &scenes,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        &opts,
        OutputFormat::RawRgba,
        "application/octet-stream",
        |_, _| {
            Ok(RenderStyle::ExprMulti {
                progs: vec![
                    ExprProgram::compile("b1").unwrap(),
                    ExprProgram::compile("b2").unwrap(),
                ],
            })
        },
        |_, _, _| OutputFormat::RawRgba,
        |_, _| Ok(None),
        |_| ResampleMode::Nearest,
        simple_paint_fn,
        |b, _, _| Ok(b),
    )
    .await
    .expect_err("ExprMulti on visual output should be rejected");
    match err {
        TilerError::BadRequest(msg) => {
            assert!(msg.contains("unsupported expression count 2"), "{msg}");
        }
        other => panic!("expected BadRequest, got {other:?}"),
    }
}

#[tokio::test]
async fn bbox_composite_single_scene_first_fast_path_and_wrap_output() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 2.0, 2.0];
    let uri = "mem://composite_ops_single_fast.tif";
    // Spatially varying 4x4 grid (distinct per (row, col)) so any flip or mirror fails.
    let plane: Vec<f32> = (0..4)
        .flat_map(|y| (0..4).map(move |x| (y * 10 + x) as f32 + 0.5))
        .collect();
    store.insert(uri, make_f32_cog(&[plane], 4, 4, bbox, None));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![uri.to_string()]];
    let opts = default_bbox_opts(Selection::First);

    let wrapped_flag = std::sync::atomic::AtomicBool::new(false);
    let (bytes, used, failed) = render_mosaic_scenes_bbox_composite(
        &tiler,
        &scenes,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        &opts,
        OutputFormat::RawF32,
        "application/octet-stream",
        |_, _| Ok(single_band_style()),
        |_, _, _| OutputFormat::RawF32,
        |_, _| Ok(None),
        |_| ResampleMode::Nearest,
        simple_paint_fn,
        |b, f, is_raw| {
            assert_eq!(f, OutputFormat::RawF32);
            assert!(is_raw);
            wrapped_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(b)
        },
    )
    .await
    .expect("single-scene fast path should succeed");

    assert!(wrapped_flag.load(std::sync::atomic::Ordering::SeqCst));
    assert_eq!(used, vec![uri.to_string()]);
    assert!(failed.is_empty());
    let vals = decode_f32_le(&bytes);
    assert_eq!(vals.len(), 16);
    for y in 0..4 {
        for x in 0..4 {
            let expected = (y * 10 + x) as f32 + 0.5;
            assert!(
                (vals[y * 4 + x] - expected).abs() < 1e-5,
                "pixel ({x},{y}): got {}, expected {expected}",
                vals[y * 4 + x]
            );
        }
    }
}

#[tokio::test]
async fn bbox_composite_multi_scene_rgba_first_fills_holes_skips_failed_and_early_exits() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 2.0, 2.0];
    // Spatially varying 4x2 grids: distinct values per (row, col) so vertical flip or horizontal mirror fails.
    // Scene 1: left 2 cols valid (row 0: 10, 11; row 1: 20, 21), right 2 cols nodata (0).
    let s1_plane = vec![10u8, 11, 0, 0, 20, 21, 0, 0];
    // Scene 2: all valid (row 0: 50, 51, 102, 103; row 1: 60, 61, 112, 113) -> only right cols fill holes.
    let s2_plane = vec![50u8, 51, 102, 103, 60, 61, 112, 113];
    // Scene 3: all valid (250) -> should never be reached due to early exit.
    let s3_plane = vec![250u8; 8];

    let u_missing = "mem://composite_ops_rgba_missing.tif";
    let u1 = "mem://composite_ops_rgba_s1.tif";
    let u2 = "mem://composite_ops_rgba_s2.tif";
    let u3 = "mem://composite_ops_rgba_s3.tif";
    store.insert(u1, make_u8_cog(&[s1_plane], 4, 2, bbox, Some(0)));
    store.insert(u2, make_u8_cog(&[s2_plane], 4, 2, bbox, Some(0)));
    store.insert(u3, make_u8_cog(&[s3_plane], 4, 2, bbox, Some(0)));

    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![
        vec![u_missing.to_string()],
        vec![u1.to_string()],
        vec![u2.to_string()],
        vec![u3.to_string()],
    ];
    let opts = default_bbox_opts(Selection::First);

    let (rgba, used, failed) = run_composite(
        &tiler,
        &scenes,
        bbox,
        4,
        2,
        None,
        &opts,
        OutputFormat::RawRgba,
    )
    .await
    .expect("multi-scene RGBA first should succeed");

    assert_eq!(failed, vec![u_missing.to_string()]);
    assert_eq!(used, vec![u1.to_string(), u2.to_string()]);
    assert_eq!(rgba.len(), 4 * 2 * 4);
    let expected_grid: [[u8; 4]; 2] = [[10, 11, 102, 103], [20, 21, 112, 113]];
    for (y, row) in expected_grid.iter().enumerate() {
        for (x, &expected) in row.iter().enumerate() {
            let idx = (y * 4 + x) * 4;
            assert_eq!(rgba[idx], expected, "pixel ({x},{y}) R mismatch");
            assert_eq!(rgba[idx + 3], 255, "pixel ({x},{y}) A mismatch");
        }
    }
}

#[tokio::test]
async fn bbox_composite_multi_scene_f64_first_and_npy_f64() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 2.0, 2.0];
    let base = 1_000_000_000.0_f64;
    // Spatially varying 4x2 grids with exact dyadic fractions above 1e9 (lost in f32):
    // Scene 1: left half valid, right half NaN.
    let p1 = vec![
        base + 0.125,
        base + 0.25,
        f64::NAN,
        f64::NAN,
        base + 10.125,
        base + 10.25,
        f64::NAN,
        f64::NAN,
    ];
    // Scene 2: all valid with distinct per-(row, col) values; fills right half only.
    let p2 = vec![
        base + 100.5,
        base + 100.625,
        base + 0.75,
        base + 0.875,
        base + 110.5,
        base + 110.625,
        base + 10.75,
        base + 10.875,
    ];
    let u1 = "mem://composite_ops_f64_first_1.tif";
    let u2 = "mem://composite_ops_f64_first_2.tif";
    store.insert(u1, make_f64_cog(&[p1], 4, 2, bbox, Some(-9999.0)));
    store.insert(u2, make_f64_cog(&[p2], 4, 2, bbox, Some(-9999.0)));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];
    let opts = default_bbox_opts(Selection::First);

    // RawF64 preserves exact f64 precision and per-(row, col) orientation.
    let (raw, used, failed) = run_composite(
        &tiler,
        &scenes,
        bbox,
        4,
        2,
        None,
        &opts,
        OutputFormat::RawF64,
    )
    .await
    .expect("RawF64 first should succeed");
    assert_eq!(used, vec![u1.to_string(), u2.to_string()]);
    assert!(failed.is_empty());
    let vals = decode_f64_le(&raw);
    assert_eq!(vals.len(), 8);
    let expected_grid: [[f64; 4]; 2] = [
        [base + 0.125, base + 0.25, base + 0.75, base + 0.875],
        [base + 10.125, base + 10.25, base + 10.75, base + 10.875],
    ];
    for (y, row) in expected_grid.iter().enumerate() {
        for (x, &expected) in row.iter().enumerate() {
            assert_eq!(vals[y * 4 + x], expected, "pixel ({x},{y})");
        }
    }

    // NpyF64 encodes a valid NumPy header with float64 dtype.
    let (npy, _, _) = run_composite(
        &tiler,
        &scenes,
        bbox,
        4,
        2,
        None,
        &opts,
        OutputFormat::NpyF64,
    )
    .await
    .expect("NpyF64 first should succeed");
    assert!(npy.starts_with(b"\x93NUMPY"));
    let header = String::from_utf8_lossy(&npy[..npy.len().min(128)]);
    assert!(header.contains("<f8"), "expected <f8 in header: {header}");
}

/// Scene counts of the 4x4 fold tests under a mask of the bottom half `[0, 0, 2, 1]`.
fn assert_counts_inside_bottom_half(counts: &[f64]) {
    assert_eq!(counts.len(), 16);
    // Rows 0..2 (y in [1.0, 2.0]) are strictly outside [0, 0, 2, 1] -> NaN.
    for y in 0..2 {
        for x in 0..4 {
            assert!(counts[y * 4 + x].is_nan(), "row {y} col {x} should be NaN");
        }
    }
    // Rows 2..4 (y in [0.0, 1.0]) are inside -> left=1.0, right=2.0.
    for y in 2..4 {
        for x in 0..4 {
            let expected = if x < 2 { 1.0 } else { 2.0 };
            assert_eq!(counts[y * 4 + x], expected, "row {y} col {x}");
        }
    }
}

#[tokio::test]
async fn bbox_composite_multi_scene_f64_mean_and_count_with_poly_mask() {
    let store = MemoryByteStore::new();
    let full_bbox = [0.0, 0.0, 2.0, 2.0];
    let right_bbox = [1.0, 0.0, 2.0, 2.0];
    let u1 = "mem://composite_ops_f64_fold_1.tif";
    let u2 = "mem://composite_ops_f64_fold_2.tif";
    // Spatially varying grids (distinct per (row, col)) so any flip or mirror fails.
    let s1_plane: Vec<f64> = (0..4)
        .flat_map(|y| (0..4).map(move |x| (y * 10 + x) as f64))
        .collect();
    let s2_plane: Vec<f64> = (0..4)
        .flat_map(|y| (0..2).map(move |rx| (100 + y * 20 + rx * 2) as f64))
        .collect();
    store.insert(u1, make_f64_cog(&[s1_plane], 4, 4, full_bbox, None));
    store.insert(u2, make_f64_cog(&[s2_plane], 2, 4, right_bbox, None));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];
    let run = |mask, opts, fmt| run_composite(&tiler, &scenes, full_bbox, 4, 4, mask, opts, fmt);

    // Mean in RawF64: left half = s1(y, x), right half = (s1(y, x) + s2(y, x - 2)) / 2
    let mean_opts = default_bbox_opts(Selection::Mean);
    let (raw_mean, _, _) = run(None, &mean_opts, OutputFormat::RawF64)
        .await
        .expect("RawF64 mean should succeed");
    let vals = decode_f64_le(&raw_mean);
    assert_eq!(vals.len(), 16);
    for y in 0..4 {
        for x in 0..4 {
            let s1 = (y * 10 + x) as f64;
            let expected = if x < 2 {
                s1
            } else {
                let s2 = (100 + y * 20 + (x - 2) * 2) as f64;
                (s1 + s2) / 2.0
            };
            assert!(
                (vals[y * 4 + x] - expected).abs() < 1e-9,
                "({x},{y}): got {}, expected {expected}",
                vals[y * 4 + x]
            );
        }
    }

    // Count in RawF64 with poly_mask covering only the bottom half [0, 0, 2, 1].
    let bottom_mask = rect_polygon_mask([0.0, 0.0, 2.0, 1.0]);
    let count_opts = default_bbox_opts(Selection::Count);
    let (raw_count, _, _) = run(Some(&bottom_mask), &count_opts, OutputFormat::RawF64)
        .await
        .expect("RawF64 count with poly_mask should succeed");
    assert_counts_inside_bottom_half(&decode_f64_le(&raw_count));

    // Count in NpyF64 uses Uint8 dtype when scenes.len() <= 255.
    let (npy_count, _, _) = run(Some(&bottom_mask), &count_opts, OutputFormat::NpyF64)
        .await
        .expect("NpyF64 count should succeed");
    assert!(npy_count.starts_with(b"\x93NUMPY"));
    let header = String::from_utf8_lossy(&npy_count[..npy_count.len().min(128)]);
    assert!(header.contains("|u1"), "expected |u1 in header: {header}");
}

#[tokio::test]
async fn bbox_composite_f32_fold_mean_count_poly_mask_npy_and_visual_paint() {
    let store = MemoryByteStore::new();
    let full_bbox = [0.0, 0.0, 2.0, 2.0];
    let right_bbox = [1.0, 0.0, 2.0, 2.0];
    let u1 = "mem://composite_ops_f32_fold_1.tif";
    let u2 = "mem://composite_ops_f32_fold_2.tif";
    // Spatially varying even integers (distinct per (row, col)) so means are exact integers for RGBA too.
    let s1_plane: Vec<f32> = (0..4)
        .flat_map(|y| (0..4).map(move |x| (10 + y * 20 + x * 2) as f32))
        .collect();
    let s2_plane: Vec<f32> = (0..4)
        .flat_map(|y| (0..2).map(move |rx| (110 + y * 30 + rx * 4) as f32))
        .collect();
    store.insert(u1, make_f32_cog(&[s1_plane], 4, 4, full_bbox, None));
    store.insert(u2, make_f32_cog(&[s2_plane], 2, 4, right_bbox, None));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];
    let run = |mask, opts, fmt| run_composite(&tiler, &scenes, full_bbox, 4, 4, mask, opts, fmt);

    // Mean in RawF32
    let mean_opts = default_bbox_opts(Selection::Mean);
    let (raw_mean, _, _) = run(None, &mean_opts, OutputFormat::RawF32)
        .await
        .expect("RawF32 mean should succeed");
    let vals = decode_f32_le(&raw_mean);
    for y in 0..4 {
        for x in 0..4 {
            let s1 = (10 + y * 20 + x * 2) as f32;
            let expected = if x < 2 {
                s1
            } else {
                let s2 = (110 + y * 30 + (x - 2) * 4) as f32;
                (s1 + s2) / 2.0
            };
            assert!(
                (vals[y * 4 + x] - expected).abs() < 1e-4,
                "({x},{y}): got {}, expected {expected}",
                vals[y * 4 + x]
            );
        }
    }

    // Mean in Npy
    let (npy_mean, _, _) = run(None, &mean_opts, OutputFormat::Npy)
        .await
        .expect("Npy mean should succeed");
    assert!(npy_mean.starts_with(b"\x93NUMPY"));

    // Count in RawF32 with poly_mask
    let bottom_mask = rect_polygon_mask([0.0, 0.0, 2.0, 1.0]);
    let count_opts = default_bbox_opts(Selection::Count);
    let (raw_count, _, _) = run(Some(&bottom_mask), &count_opts, OutputFormat::RawF32)
        .await
        .expect("RawF32 count with poly_mask should succeed");
    let counts: Vec<f64> = decode_f32_le(&raw_count)
        .into_iter()
        .map(f64::from)
        .collect();
    assert_counts_inside_bottom_half(&counts);

    // Mean in visual RawRgba goes through paint_fn + encode_mosaic_rgba_output
    let (rgba, _, _) = run(None, &mean_opts, OutputFormat::RawRgba)
        .await
        .expect("RawRgba mean should succeed");
    assert_eq!(rgba.len(), 16 * 4);
    for y in 0..4 {
        for x in 0..4 {
            let idx = (y * 4 + x) * 4;
            let s1 = 10 + y * 20 + x * 2;
            let expected = if x < 2 {
                s1 as u8
            } else {
                let s2 = 110 + y * 30 + (x - 2) * 4;
                ((s1 + s2) / 2) as u8
            };
            assert_eq!(rgba[idx], expected, "pixel ({x},{y}) R mismatch");
            assert_eq!(rgba[idx + 3], 255, "pixel ({x},{y}) A mismatch");
        }
    }
}

#[tokio::test]
async fn bbox_composite_by_last_band_auto_promotes_and_selects_highest() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 2.0, 2.0];
    // 4x2, 2 bands: band 1 = spatially varying data, band 2 = asymmetric quality score
    let s1_data = vec![10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0];
    let s1_qual = vec![0.3, 0.9, 0.3, 0.9, 0.9, 0.9, 0.2, 0.1];
    let s2_data = vec![100.0, 101.0, 102.0, 103.0, 110.0, 111.0, 112.0, 113.0];
    let s2_qual = vec![0.8, 0.2, 0.8, 0.2, 0.2, 0.1, 0.8, 0.7];
    let u1 = "mem://composite_ops_highest_1.tif";
    let u2 = "mem://composite_ops_highest_2.tif";
    store.insert(u1, make_f32_cog(&[s1_data, s1_qual], 4, 2, bbox, None));
    store.insert(u2, make_f32_cog(&[s2_data, s2_qual], 4, 2, bbox, None));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];

    // bidx_empty=true + SingleBand -> auto-promoted to MultiBand([1, 2]) for Selection::LastBandHigh
    let opts = default_bbox_opts(Selection::LastBandHigh);
    let (raw, _, _) = run_composite(
        &tiler,
        &scenes,
        bbox,
        4,
        2,
        None,
        &opts,
        OutputFormat::RawF32,
    )
    .await
    .expect("Selection::LastBandHigh should succeed");

    let vals = decode_f32_le(&raw);
    assert_eq!(vals.len(), 8, "quality band must be dropped from output");
    let expected_grid: [[f32; 4]; 2] = [[100.0, 11.0, 102.0, 13.0], [20.0, 21.0, 112.0, 113.0]];
    for (y, row) in expected_grid.iter().enumerate() {
        for (x, &expected) in row.iter().enumerate() {
            assert!(
                (vals[y * 4 + x] - expected).abs() < 1e-4,
                "({x},{y}): got {}, expected {expected}",
                vals[y * 4 + x]
            );
        }
    }
}

#[tokio::test]
async fn resolve_mosaic_stats_bands_expr_bidx_bounds_and_descriptions() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let u1 = "mem://composite_ops_resolve_bands_1.tif";
    let u2 = "mem://composite_ops_resolve_bands_2.tif";
    store.insert(
        u1,
        make_f32_cog(
            &[vec![1.0; 4], vec![2.0; 4], vec![3.0; 4]],
            2,
            2,
            bbox,
            None,
        ),
    );
    store.insert(u2, make_f32_cog(&[vec![4.0; 4]], 2, 2, bbox, None));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let c1 = tiler.open_cog(u1).await.unwrap();
    let c2 = tiler.open_cog(u2).await.unwrap();

    let no_expr = |_, _| -> Result<RenderStyle, TilerError> { unreachable!() };

    // Empty bidx -> all 3 bands
    let opts_all = default_stats_opts(Selection::First);
    let (bidx, descs, tmpl) = resolve_mosaic_stats_bands(
        std::slice::from_ref(&c1),
        3.into(),
        SampleType::Float32,
        &opts_all,
        &no_expr,
    )
    .unwrap();
    assert_eq!(bidx, vec![1, 2, 3]);
    assert_eq!(descs, vec!["b1", "b2", "b3"]);
    assert!(tmpl.is_none());

    // Explicit bidx subset
    let mut opts_sub = default_stats_opts(Selection::First);
    opts_sub.bidx = &[3, 1];
    let (bidx, descs, _) = resolve_mosaic_stats_bands(
        std::slice::from_ref(&c1),
        3.into(),
        SampleType::Float32,
        &opts_sub,
        &no_expr,
    )
    .unwrap();
    assert_eq!(bidx, vec![3, 1]);
    assert_eq!(descs, vec!["b3", "b1"]);

    // Out-of-range bidx (0 and > data_bands)
    let mut opts_zero = default_stats_opts(Selection::First);
    opts_zero.bidx = &[0];
    assert!(matches!(
        resolve_mosaic_stats_bands(
            std::slice::from_ref(&c1),
            3.into(),
            SampleType::Float32,
            &opts_zero,
            &no_expr
        ),
        Err(TilerError::BadRequest(_))
    ));
    let mut opts_high = default_stats_opts(Selection::First);
    opts_high.bidx = &[4];
    assert!(matches!(
        resolve_mosaic_stats_bands(
            std::slice::from_ref(&c1),
            3.into(),
            SampleType::Float32,
            &opts_high,
            &no_expr
        ),
        Err(TilerError::BadRequest(_))
    ));

    // Multi-COG uses opts.assets for band descriptions with b{b} fallback
    let assets = vec!["red".to_string()];
    let mut opts_multi = default_stats_opts(Selection::First);
    opts_multi.assets = &assets;
    let (bidx, descs, _) = resolve_mosaic_stats_bands(
        &[c1.clone(), c2.clone()],
        2.into(),
        SampleType::Float32,
        &opts_multi,
        &no_expr,
    )
    .unwrap();
    assert_eq!(bidx, vec![1, 2]);
    assert_eq!(descs, vec!["red", "b2"]);

    // Expression path splits orig_expr_raw on `;`, trims, skips empty, falls back to b{i+1}
    let mut opts_expr = default_stats_opts(Selection::First);
    opts_expr.expr_raw = Some("b1+b2;b2-b1;b3");
    opts_expr.orig_expr_raw = Some(" sum ; ; diff ");
    let (bidx, descs, tmpl) =
        resolve_mosaic_stats_bands(&[c1], 3.into(), SampleType::Float32, &opts_expr, &|_, _| {
            Ok(RenderStyle::ExprMulti {
                progs: vec![
                    ExprProgram::compile("b1+b2").unwrap(),
                    ExprProgram::compile("b2-b1").unwrap(),
                    ExprProgram::compile("b3").unwrap(),
                ],
            })
        })
        .unwrap();
    assert_eq!(bidx, vec![1, 2, 3]);
    assert_eq!(descs, vec!["sum", "diff", "b3"]);
    assert!(tmpl.is_some());
}

#[test]
fn build_empty_mosaic_stats_json_count_by_last_band_and_standard() {
    let stats_opts = StatsOptions::default();

    // Selection::Count -> single "b1" key with description "count"
    let opts_count = default_stats_opts(Selection::Count);
    let j_count = build_empty_mosaic_stats_json(
        &[1, 2, 3],
        &["r".into(), "g".into(), "b".into()],
        Some(SampleType::Uint8),
        Selection::Count,
        &opts_count,
        &stats_opts,
        None,
    );
    let obj = j_count.as_object().unwrap();
    assert_eq!(obj.len(), 1);
    assert_eq!(obj["b1"]["description"], "count");
    assert_eq!(obj["b1"]["count"], 0.0);

    // Selection::LastBandHigh (by_last_band) drops the last quality band
    let opts_hi = default_stats_opts(Selection::LastBandHigh);
    let j_hi = build_empty_mosaic_stats_json(
        &[1, 2, 3],
        &["r".into(), "g".into(), "qa".into()],
        Some(SampleType::Float32),
        Selection::LastBandHigh,
        &opts_hi,
        &stats_opts,
        None,
    );
    let obj = j_hi.as_object().unwrap();
    assert_eq!(obj.len(), 2);
    assert_eq!(obj["b1"]["description"], "r");
    assert_eq!(obj["b2"]["description"], "g");
    assert!(!obj.contains_key("b3"));

    // Standard selection keeps all bands and respects expr_raw + geom_kind
    let mut opts_mean = default_stats_opts(Selection::Mean);
    opts_mean.expr_raw = Some("b1+b2");
    let mask = rect_polygon_mask([0.0, 0.0, 1.0, 1.0]);
    let gk = Some(cogzilla_zonal::geom_kind_for_mask(&mask));
    let j_mean = build_empty_mosaic_stats_json(
        &[1, 2],
        &["red".into(), "nir".into()],
        Some(SampleType::Uint16),
        Selection::Mean,
        &opts_mean,
        &stats_opts,
        gk,
    );
    let obj = j_mean.as_object().unwrap();
    assert_eq!(obj.len(), 2);
    assert_eq!(obj["b1"]["description"], "red");
    assert_eq!(obj["b2"]["description"], "nir");
    assert_eq!(obj["b1"]["count"], 0.0);
}

#[tokio::test]
async fn compute_stats_with_fold_empty_and_multiscene_first_mean_max_count() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 2.0, 2.0];
    let u1 = "mem://composite_ops_stats_s1.tif";
    let u2 = "mem://composite_ops_stats_s2.tif";
    store.insert(u1, make_f32_cog(&[vec![10.0; 16]], 4, 4, bbox, None));
    store.insert(u2, make_f32_cog(&[vec![30.0; 16]], 4, 4, bbox, None));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];
    let stats_opts = StatsOptions::default();

    // Empty scenes -> NotFound
    let err = run_stats(
        &tiler,
        &[],
        bbox,
        None,
        &default_stats_opts(Selection::First),
        &stats_opts,
        (4, 4),
    )
    .await
    .expect_err("empty scenes must fail");
    assert!(matches!(err, TilerError::NotFound(_)));

    // Selection::First early-exits after scene 1 fills all pixels
    let (v_first, used_first, _) = run_stats(
        &tiler,
        &scenes,
        bbox,
        None,
        &default_stats_opts(Selection::First),
        &stats_opts,
        (4, 4),
    )
    .await
    .unwrap();
    assert_eq!(used_first, vec![u1.to_string()]);
    assert_eq!(v_first["b1"]["mean"], 10.0);

    // Selection::Mean averages 10 and 30 -> 20
    let (v_mean, used_mean, _) = run_stats(
        &tiler,
        &scenes,
        bbox,
        None,
        &default_stats_opts(Selection::Mean),
        &stats_opts,
        (4, 4),
    )
    .await
    .unwrap();
    assert_eq!(used_mean, vec![u1.to_string(), u2.to_string()]);
    assert_eq!(v_mean["b1"]["mean"], 20.0);
    assert_eq!(v_mean["b1"]["min"], 20.0);
    assert_eq!(v_mean["b1"]["max"], 20.0);

    // Selection::Highest picks 30
    let (v_max, _, _) = run_stats(
        &tiler,
        &scenes,
        bbox,
        None,
        &default_stats_opts(Selection::Highest),
        &stats_opts,
        (4, 4),
    )
    .await
    .unwrap();
    assert_eq!(v_max["b1"]["max"], 30.0);
    assert_eq!(v_max["b1"]["min"], 30.0);

    // Selection::Count reports 2.0 per pixel with description "count"
    let (v_count, _, _) = run_stats(
        &tiler,
        &scenes,
        bbox,
        None,
        &default_stats_opts(Selection::Count),
        &stats_opts,
        (4, 4),
    )
    .await
    .unwrap();
    assert_eq!(v_count["b1"]["description"], "count");
    assert_eq!(v_count["b1"]["mean"], 2.0);
}

#[tokio::test]
async fn compute_stats_with_fold_f64_precision_and_grid_polygon_mask() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 2.0, 2.0];
    let base = 1_000_000_000.0_f64;
    // Spatially varying 4x4 grids so bottom-left polygon mask distinguishes orientation
    // while preserving sub-integer f64 precision above 1e9 (lost in f32).
    let p1: Vec<f64> = (0..4)
        .flat_map(|y| (0..4).map(move |x| base + (y * 10 + x) as f64 + 0.125))
        .collect();
    let p2: Vec<f64> = (0..4)
        .flat_map(|y| (0..4).map(move |x| base + (y * 10 + x) as f64 + 0.375))
        .collect();
    let u1 = "mem://composite_ops_stats_f64_1.tif";
    let u2 = "mem://composite_ops_stats_f64_2.tif";
    store.insert(u1, make_f64_cog(&[p1], 4, 4, bbox, None));
    store.insert(u2, make_f64_cog(&[p2], 4, 4, bbox, None));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];
    let stats_opts = StatsOptions::default();

    // Global f64 fold stats: mean over all (y in 0..4, x in 0..4) of base + 10*y + x + 0.25
    // = base + 15.0 + 1.5 + 0.25 = 1_000_000_016.75.
    let (v_global, _, _) = run_stats(
        &tiler,
        &scenes,
        bbox,
        None,
        &default_stats_opts(Selection::Mean),
        &stats_opts,
        (4, 4),
    )
    .await
    .unwrap();
    let mean_global = v_global["b1"]["mean"].as_f64().unwrap();
    assert!(
        (mean_global - 1_000_000_016.75).abs() < 1e-6,
        "expected exact f64 global mean 1_000_000_016.75, got {mean_global}"
    );

    // Grid polygon-masked f64 fold stats for bottom-left [0, 0, 1, 1] (rows 2..4, cols 0..2):
    // Row 2 covers lat [0.5, 1.0] (mean base + 20.75) and row 3 covers lat [0.0, 0.5]
    // (mean base + 30.75); vertical flip would yield ~base + 5.75.
    // With default area_weighted=true on a geographic grid, row 3 has slightly larger WGS84
    // cell area than row 2, shifting the mean by +0.0001854 above the unweighted 25.75.
    let poly = rect_polygon_mask([0.0, 0.0, 1.0, 1.0]);
    let mut opts_poly = default_stats_opts(Selection::Mean);
    opts_poly.width = Some(4);
    opts_poly.height = Some(4);
    let (v_poly, _, _) = run_stats(
        &tiler,
        &scenes,
        bbox,
        Some(&poly),
        &opts_poly,
        &stats_opts,
        (4, 4),
    )
    .await
    .unwrap();
    let mean_poly = v_poly["b1"]["mean"].as_f64().unwrap();
    let a_row2 = cogzilla_zonal::wgs84::geographic_cell_area_m2([0.0, 0.5], [0.5, 1.0]);
    let a_row3 = cogzilla_zonal::wgs84::geographic_cell_area_m2([0.0, 0.0], [0.5, 0.5]);
    let expected_weighted = base + (a_row2 * 20.75 + a_row3 * 30.75) / (a_row2 + a_row3);
    assert!(
        (mean_poly - expected_weighted).abs() < 1e-6,
        "expected exact f64 area-weighted polygon mean {expected_weighted}, got {mean_poly}"
    );

    // With area_weighted=false, rows 2 and 3 have equal weight -> exact 1_000_000_025.75.
    let mut unweighted_stats_opts = stats_opts.clone();
    unweighted_stats_opts.area_weighted = false;
    let (v_poly_unweighted, _, _) = run_stats(
        &tiler,
        &scenes,
        bbox,
        Some(&poly),
        &opts_poly,
        &unweighted_stats_opts,
        (4, 4),
    )
    .await
    .unwrap();
    let mean_poly_unweighted = v_poly_unweighted["b1"]["mean"].as_f64().unwrap();
    assert!(
        (mean_poly_unweighted - 1_000_000_025.75).abs() < 1e-6,
        "expected exact f64 unweighted polygon mean 1_000_000_025.75, got {mean_poly_unweighted}"
    );
}

#[tokio::test]
async fn compute_stats_with_fold_native_exact_polygon_degenerate_bbox_and_oob() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 2.0, 2.0];
    let u1 = "mem://composite_ops_stats_native_1.tif";
    let u2 = "mem://composite_ops_stats_native_2.tif";
    store.insert(u1, make_f32_cog(&[vec![12.0; 16]], 4, 4, bbox, None));
    store.insert(u2, make_f32_cog(&[vec![28.0; 16]], 4, 4, bbox, None));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![u1.to_string()], vec![u2.to_string()]];
    let stats_opts = StatsOptions::default();

    // Native exact mosaic fold fast path (poly_mask=Some, width/height=None, single-asset scenes)
    let poly = rect_polygon_mask([0.25, 0.25, 1.75, 1.75]);
    let (v_exact, used_exact, _) = run_stats(
        &tiler,
        &scenes,
        [0.25, 0.25, 1.75, 1.75],
        Some(&poly),
        &default_stats_opts(Selection::Mean),
        &stats_opts,
        (4, 4),
    )
    .await
    .unwrap();
    assert_eq!(used_exact.len(), 2);
    let mean_exact = v_exact["b1"]["mean"].as_f64().unwrap();
    assert!(
        (mean_exact - 20.0).abs() < 1e-12,
        "expected ~20.0, got {mean_exact}"
    );

    // Degenerate point bbox expands by 0.5 pixel and still computes valid stats
    let (v_pt, _, _) = run_stats(
        &tiler,
        &scenes,
        [1.0, 1.0, 1.0, 1.0],
        None,
        &default_stats_opts(Selection::First),
        &stats_opts,
        (1, 1),
    )
    .await
    .unwrap();
    assert!(v_pt["b1"]["count"].as_f64().unwrap() >= 1.0);
    assert_eq!(v_pt["b1"]["mean"], 12.0);

    // Out-of-bounds bbox with poly_mask + explicit dims -> empty stats JSON (count == 0)
    let oob_bbox = [50.0, 50.0, 52.0, 52.0];
    let oob_mask = rect_polygon_mask(oob_bbox);
    let mut oob_opts = default_stats_opts(Selection::Mean);
    oob_opts.width = Some(4);
    oob_opts.height = Some(4);
    let (v_oob, used_oob, _) = run_stats(
        &tiler,
        &scenes,
        oob_bbox,
        Some(&oob_mask),
        &oob_opts,
        &stats_opts,
        (4, 4),
    )
    .await
    .unwrap();
    assert!(used_oob.is_empty());
    assert_eq!(v_oob["b1"]["count"], 0.0);

    // Out-of-bounds bbox without poly_mask -> NotFound
    let err = run_stats(
        &tiler,
        &scenes,
        oob_bbox,
        None,
        &default_stats_opts(Selection::Mean),
        &stats_opts,
        (4, 4),
    )
    .await
    .expect_err("OOB without poly_mask must return NotFound");
    assert!(matches!(err, TilerError::NotFound(_)), "got {err:?}");
}

#[tokio::test]
async fn compute_stats_with_fold_expression_and_max_size_clamping() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 4.0, 2.0];
    let u1 = "mem://composite_ops_stats_expr.tif";
    store.insert(
        u1,
        make_f32_cog(&[vec![10.0; 128], vec![30.0; 128]], 16, 8, bbox, None),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![u1.to_string()]];
    let stats_opts = StatsOptions::default();

    let mut opts = default_stats_opts(Selection::First);
    opts.max_size = 4;
    opts.expr_raw = Some("b1+b2");
    opts.orig_expr_raw = Some("b1 + b2");

    let (v, used, _) = compute_mosaic_scenes_statistics_with_fold(
        &tiler,
        &scenes,
        bbox,
        None,
        &opts,
        &stats_opts,
        |_, _| {
            Ok(RenderStyle::ExprVm {
                prog: ExprProgram::compile("b1 + b2").unwrap(),
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            })
        },
        |_, _, _| (4, 2),
    )
    .await
    .unwrap();
    assert_eq!(used, vec![u1.to_string()]);
    assert_eq!(v["b1"]["description"], "b1 + b2");
    assert_eq!(v["b1"]["mean"], 40.0);
    // 16x8 clamped to max_size=4 -> 4x2 = 8 pixels
    assert_eq!(v["b1"]["count"], 8.0);
}

#[tokio::test]
async fn compute_mosaic_empty_polygon_stats_probed_and_fallbacks() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 2.0, 2.0];
    let u1 = "mem://composite_ops_empty_poly_probed.tif";
    store.insert(
        u1,
        make_f32_cog(&[vec![1.0; 4], vec![2.0; 4]], 2, 2, bbox, None),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let mask = rect_polygon_mask([10.0, 10.0, 11.0, 11.0]);
    let filter = CatalogFilterParams::default();
    let stats_opts = StatsOptions::default();

    // Probed path: catalog has a readable 2-band COG
    let probed_cat =
        InMemoryCatalog::new(vec![scene_entry(u1, [0.0, 0.0, 100_000.0, 100_000.0], 1)]);
    let mosaic_probed = ResolvedMosaic::Catalog {
        catalog: Arc::new(probed_cat),
    };
    let (v_probed, used, _) = compute_mosaic_empty_polygon_stats_with_failures(
        &tiler,
        &mosaic_probed,
        &filter,
        &mask,
        &default_stats_opts(Selection::First),
        &stats_opts,
        |_, _| unreachable!(),
    )
    .await
    .unwrap();
    assert!(used.is_empty());
    let obj = v_probed.as_object().unwrap();
    assert_eq!(obj.len(), 2);
    assert_eq!(obj["b1"]["count"], 0.0);
    assert_eq!(obj["b2"]["count"], 0.0);

    // Fallback paths: empty catalog (no readable scenes)
    let empty_cat = InMemoryCatalog::new(vec![]);
    let mosaic_empty = ResolvedMosaic::Catalog {
        catalog: Arc::new(empty_cat),
    };

    // 1) orig_expr_raw fallback
    let mut opts_expr = default_stats_opts(Selection::First);
    opts_expr.orig_expr_raw = Some("ndvi ; ndwi");
    let (v_expr, _, _) = compute_mosaic_empty_polygon_stats_with_failures(
        &tiler,
        &mosaic_empty,
        &filter,
        &mask,
        &opts_expr,
        &stats_opts,
        |_, _| unreachable!(),
    )
    .await
    .unwrap();
    assert_eq!(v_expr["b1"]["description"], "ndvi");
    assert_eq!(v_expr["b2"]["description"], "ndwi");

    // 2) bidx fallback
    let mut opts_bidx = default_stats_opts(Selection::First);
    opts_bidx.bidx = &[2, 4];
    let (v_bidx, _, _) = compute_mosaic_empty_polygon_stats_with_failures(
        &tiler,
        &mosaic_empty,
        &filter,
        &mask,
        &opts_bidx,
        &stats_opts,
        |_, _| unreachable!(),
    )
    .await
    .unwrap();
    let obj = v_bidx.as_object().unwrap();
    assert_eq!(obj.len(), 2);
    assert!(obj.contains_key("b2"));
    assert!(obj.contains_key("b4"));

    // 3) assets fallback
    let assets = vec!["red".to_string(), "nir".to_string()];
    let mut opts_assets = default_stats_opts(Selection::First);
    opts_assets.assets = &assets;
    let (v_assets, _, _) = compute_mosaic_empty_polygon_stats_with_failures(
        &tiler,
        &mosaic_empty,
        &filter,
        &mask,
        &opts_assets,
        &stats_opts,
        |_, _| unreachable!(),
    )
    .await
    .unwrap();
    assert_eq!(v_assets["b1"]["description"], "red");
    assert_eq!(v_assets["b2"]["description"], "nir");

    // 4) default single-band fallback
    let (v_def, _, _) = compute_mosaic_empty_polygon_stats_with_failures(
        &tiler,
        &mosaic_empty,
        &filter,
        &mask,
        &default_stats_opts(Selection::First),
        &stats_opts,
        |_, _| unreachable!(),
    )
    .await
    .unwrap();
    let obj = v_def.as_object().unwrap();
    assert_eq!(obj.len(), 1);
    assert_eq!(obj["b1"]["description"], "b1");
}

#[tokio::test]
async fn composite_bbox_and_stats_parity_quality_expr_mixed_dtype_and_last_asset_absent_1902() {
    use cogzilla_tiff::fixture::GeoTiffBuilder;

    async fn run_bbox_4x4(
        tiler: &TilerContext<MemoryByteStore>,
        scenes: &[Vec<String>],
        bbox: [f64; 4],
        opts: &MosaicBboxCompositeOpts<'_>,
        fmt: OutputFormat,
        style: RenderStyle,
    ) -> bytes::Bytes {
        run_composite_styled(tiler, scenes, bbox, 4, 4, None, opts, fmt, &style)
            .await
            .unwrap()
            .0
    }

    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let oob_bbox = [20.0, 20.0, 21.0, 21.0];
    let put_const = |uri: &str, b: [f64; 4], st: SampleType, nd: Option<f64>, v: f64| {
        store.insert(
            uri.to_string(),
            GeoTiffBuilder::new(4, 4)
                .bounds(b)
                .nodata(nd)
                .build_typed_f64_fn(st, 1, |_, _, _| v),
        );
    };
    let tiler = TilerContext::new(store.clone(), 0);

    // 1. Raw quality_expr + expression parity (narrowing b1/b2 + equal-band-count 100-b1 + plain bidx).
    store.insert(
        "mem://q_a.tif".to_string(),
        GeoTiffBuilder::new(4, 4)
            .bounds(bbox)
            .build_f32_const(&[20.0, 90.0]),
    );
    store.insert(
        "mem://q_b.tif".to_string(),
        GeoTiffBuilder::new(4, 4)
            .bounds(bbox)
            .build_f32_const(&[80.0, 10.0]),
    );
    let q_scenes = vec![
        vec!["mem://q_a.tif".to_string()],
        vec!["mem://q_b.tif".to_string()],
    ];
    let expr_style = RenderStyle::ExprVm {
        prog: ExprProgram::compile("100 - b1").unwrap(),
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };
    let b2_style = band_style(2, (0.0, 255.0), ColormapName::Grayscale);

    for (label, has_expr, style, qexpr, want) in [
        ("narrowing", true, single_band_style(), "b2", 20.0f32),
        ("equal-count", true, expr_style.clone(), "b1", 20.0f32),
        ("plain-bidx", false, b2_style, "b1", 90.0f32),
    ] {
        let mut opts = default_bbox_opts(Selection::QualityHigh);
        opts.has_expr = has_expr;
        opts.quality_expr = Some(qexpr);
        let vals = decode_f32_le(
            &run_bbox_4x4(&tiler, &q_scenes, bbox, &opts, OutputFormat::RawF32, style).await,
        );
        assert!(
            vals.iter().all(|&v| (v - want).abs() < 1e-4),
            "bbox {label}: got {:?}",
            &vals[..4]
        );
    }

    // Check both native and explicitly resized statistics against the same score planes.
    let stats_opts = StatsOptions::default();
    let mask = rect_polygon_mask(bbox);
    for (label, expr_raw, style, qexpr, want) in [
        ("stats-narrowing", "b1", single_band_style(), "b2", 20.0f64),
        ("stats-equal-count", "100 - b1", expr_style, "b1", 20.0f64),
    ] {
        let mut sopts = default_stats_opts(Selection::QualityHigh);
        sopts.expr_raw = Some(expr_raw);
        sopts.orig_expr_raw = Some(expr_raw);
        sopts.quality_expr = Some(qexpr);
        for width in [None, Some(4)] {
            sopts.width = width;
            let (json, _, _) = compute_mosaic_scenes_statistics_with_fold(
                &tiler,
                &q_scenes,
                bbox,
                Some(&mask),
                &sopts,
                &stats_opts,
                |_, _| Ok(style.clone()),
                |_, _, _| (4, 4),
            )
            .await
            .unwrap();
            let mean = json["b1"]["mean"].as_f64().unwrap();
            assert!(
                (mean - want).abs() < 1e-4,
                "{label} {width:?}: expected {want}, got {mean}"
            );
        }
    }

    // 2. Mixed-dtype [Uint16, Float32] same-scene Mean preserves fractional mean (2.5),
    //    and an OOB Float64 scene does not pollute accepted-scene Uint32 NPY dtype.
    put_const("mem://m_u16.tif", bbox, SampleType::Uint16, None, 1.0);
    put_const("mem://m_f32.tif", bbox, SampleType::Float32, None, 2.5);
    let mixed_scenes = vec![
        vec!["mem://m_u16.tif".to_string(), "mem://m_f32.tif".to_string()],
        vec!["mem://m_u16.tif".to_string(), "mem://m_f32.tif".to_string()],
    ];
    let mb12 = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };
    let mvals = decode_f32_le(
        &run_bbox_4x4(
            &tiler,
            &mixed_scenes,
            bbox,
            &default_bbox_opts(Selection::Mean),
            OutputFormat::RawF32,
            mb12.clone(),
        )
        .await,
    );
    assert!(
        mvals[16..].iter().all(|&v| (v - 2.5).abs() < 1e-4),
        "mixed f32 band: {:?}",
        &mvals[16..20]
    );

    put_const("mem://m_u32.tif", bbox, SampleType::Uint32, None, 7.0);
    put_const(
        "mem://oob_f64.tif",
        oob_bbox,
        SampleType::Float64,
        None,
        9.5,
    );
    let oob_scenes = vec![
        vec!["mem://oob_f64.tif".to_string()],
        vec!["mem://m_u32.tif".to_string()],
    ];
    let npy_out = run_bbox_4x4(
        &tiler,
        &oob_scenes,
        bbox,
        &default_bbox_opts(Selection::Highest),
        OutputFormat::NpyF64,
        single_band_style(),
    )
    .await;
    let hdr = std::str::from_utf8(&npy_out[10..80]).unwrap_or("");
    assert!(
        hdr.contains("<u4"),
        "OOB Float64 must not promote Uint32 NPY dtype: {hdr}"
    );

    // 3. Last-asset absent_as: data nodata=0, quality nodata=-9999; missing quality loses to -5.
    put_const(
        "mem://a_data.tif",
        bbox,
        SampleType::Float32,
        Some(0.0),
        100.0,
    );
    put_const(
        "mem://a_qual_missing.tif",
        bbox,
        SampleType::Float32,
        Some(-9999.0),
        -9999.0,
    );
    put_const(
        "mem://b_data.tif",
        bbox,
        SampleType::Float32,
        Some(0.0),
        42.0,
    );
    put_const(
        "mem://b_qual_neg.tif",
        bbox,
        SampleType::Float32,
        Some(-9999.0),
        -5.0,
    );
    let abs_scenes = vec![
        vec![
            "mem://a_data.tif".to_string(),
            "mem://a_qual_missing.tif".to_string(),
        ],
        vec![
            "mem://b_data.tif".to_string(),
            "mem://b_qual_neg.tif".to_string(),
        ],
    ];
    let avals = decode_f32_le(
        &run_bbox_4x4(
            &tiler,
            &abs_scenes,
            bbox,
            &default_bbox_opts(Selection::LastBandHigh),
            OutputFormat::RawF32,
            mb12,
        )
        .await,
    );
    assert!(
        avals.iter().all(|&v| (v - 42.0).abs() < 1e-4),
        "last-asset absent_as: {:?}",
        &avals[..4]
    );
}

#[tokio::test]
async fn configured_first_mosaic_admits_scene_and_aborts_on_budget_denial() {
    let store = MemoryByteStore::new();
    let uri = "mem://mosaic-admission.tif";
    let bbox = [0.0, 0.0, 2.0, 2.0];
    store.insert(uri, make_f64_cog(&[vec![1.0; 4]], 2, 2, bbox, None));
    let scenes = vec![vec![uri.to_owned()]; 2];
    for (side, limit) in [(2, 84), (2048, 1024)] {
        let budget = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(limit));
        let tiler = TilerContext::new(store.clone(), 1024).with_working_mem(budget.clone());
        let result = run_composite(
            &tiler,
            &scenes,
            bbox,
            side,
            side,
            None,
            &default_bbox_opts(Selection::First),
            OutputFormat::NpyF64,
        )
        .await;
        // One f64 accumulator, one raw scene, fill mask and carried f32 alpha.
        let needed = u64::from(side).pow(2) * 21;
        if limit >= needed {
            result.unwrap();
            assert_eq!(budget.peak_bytes(), needed);
        } else {
            assert!(
                matches!(result, Err(TilerError::Work(cogzilla_rt::WorkError::TooLarge { needed: n, .. })) if n == needed)
            );
        }
        assert_eq!(budget.live_bytes(), 0);
    }
}

#[test]
fn mosaic_scene_tracker_propagates_work_when_skipping_failed_assets() {
    let err = TilerError::Work(cogzilla_rt::WorkError::Busy {
        needed: 10,
        available: 0,
        limit: 10,
    });
    let mut tracker = SceneErrorTracker::default();
    assert!(matches!(
        tracker.observe_render::<()>(Err(err), &[] as &[&str], true),
        Err(TilerError::Work(_))
    ));
}

#[tokio::test]
async fn npy_f64_first_2048_budget_reuses_bbox_credit() {
    use cogzilla_rt::{WorkingMemoryBudget, WorkingMemorySite};
    let px = 2048 * 2048;
    let scratch = 3 * px * 8;
    let peak = first_f64_accumulator_bytes(3, px, true) + scratch;
    assert_eq!(peak, 212 * 1024 * 1024);
    let budget = Arc::new(WorkingMemoryBudget::new(peak as u64));
    let parent = budget.try_acquire(peak as u64).unwrap();
    crate::bbox::core::with_scene_scratch(scratch as u64, async {
        let child =
            crate::bbox::core::reserve_multi_asset_planes_working_mem(&budget, 2048, 2048, 3)
                .unwrap();
        assert_eq!(child.bytes(), 0);
        assert_eq!(
            budget.denial_snapshot().sites[WorkingMemorySite::MultiAssetPlanes.index()].busy,
            0
        );
    })
    .await;
    drop(parent);
    assert_eq!(budget.live_bytes(), 0);
    assert_eq!(budget.peak_bytes(), peak as u64);
}

#[cfg(feature = "native-io")]
#[tokio::test]
async fn cancelled_mosaic_fold_releases_admitted_scene() {
    use cogzilla_rt::work::{CancelTrigger, WorkError, WorkingMemoryBudget};

    let store = MemoryByteStore::new();
    let uri = "mem://cancelled-mosaic.tif";
    let bbox = [0.0, 0.0, 2.0, 2.0];
    store.insert(uri, make_f64_cog(&[vec![1.0; 4]], 2, 2, bbox, None));
    let scenes = vec![vec![uri.to_owned()]; 2];
    let budget = Arc::new(WorkingMemoryBudget::new(84));
    let tiler = TilerContext::new(store, 1024).with_working_mem(budget.clone());
    let trigger = CancelTrigger::default();
    let probe = trigger.probe();
    let owner = std::cell::Cell::new(Some(trigger));
    let result = crate::work::cancellation::worker(
        probe,
        render_mosaic_scenes_bbox_composite(
            &tiler,
            &scenes,
            bbox,
            &CrsModel::WGS84,
            2,
            2,
            None,
            &default_bbox_opts(Selection::First),
            OutputFormat::NpyF64,
            "application/x-npy",
            |_, _| {
                drop(owner.take().expect("only the first scene should run"));
                Ok(single_band_style())
            },
            |_, _, _| OutputFormat::NpyF64,
            |_, _| Ok(None),
            |_| ResampleMode::Nearest,
            simple_paint_fn,
            |b, _, _| Ok(b),
        ),
    )
    .await;
    assert!(matches!(
        result,
        Err(TilerError::Work(WorkError::Cancelled))
    ));
    assert_eq!(budget.peak_bytes(), 84);
    assert_eq!(budget.live_bytes(), 0);
}

#[tokio::test]
async fn single_terrain_scene_fills_missing_heights_on_direct_render() {
    let store = MemoryByteStore::new();
    let bbox = [0., 0., 2., 2.];
    let uri = "mem://terrain.tif";
    store.insert(uri, make_u8_cog(&[vec![10, 0, 10, 0]], 2, 2, bbox, Some(0)));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let (rgba, _, _) = render_mosaic_scenes_bbox_composite(
        &tiler,
        &[vec![uri.to_string()]],
        bbox,
        &CrsModel::WGS84,
        2,
        2,
        None,
        &default_bbox_opts(Selection::First),
        OutputFormat::RawRgba,
        "application/octet-stream",
        |_, _| {
            Ok(RenderStyle::Terrain {
                band_1based: 1,
                algorithm: cogzilla_kernel::DemAlgorithm::Terrarium {
                    nodata_height: Some(42.),
                },
                math: None,
            })
        },
        |_, _, _| OutputFormat::RawRgba,
        |_, _| Ok(None),
        |_| ResampleMode::Nearest,
        simple_paint_fn,
        |b, _, direct| {
            assert!(direct);
            Ok(b)
        },
    )
    .await
    .unwrap();
    assert_eq!(&rgba[..], &[128, 10, 0, 255, 128, 42, 0, 255].repeat(2));
}

#[tokio::test]
async fn mosaic_expression_preserves_native_fractional_coverage() {
    let store = MemoryByteStore::new();
    let bounds = [-102., 38., -100., 40.];
    let zone = [-101.75, 39., -100.75, 40.];
    let mask = rect_polygon_mask(zone);
    let url = "mem://fractional.tif";
    store.insert(
        url,
        make_f32_cog(&[vec![2., 10., 3., 6.]], 2, 2, bounds, None),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    for expr in [None, Some("b1"), Some("b1*1"), Some("b1*2")] {
        let stats = StatsOptions {
            bidx: expr.is_none().then(|| vec![1]),
            area_weighted: false,
            ..Default::default()
        };
        let mut opts = default_stats_opts(Selection::First);
        if expr.is_none() {
            opts.bidx = &[1];
        }
        opts.expr_raw = expr;
        opts.orig_expr_raw = expr;
        let (v, used, failed) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &[vec![url.into()]],
            zone,
            Some(&mask),
            &opts,
            &stats,
            |_, _| match expr.unwrap() {
                "b1" => Ok(band_style(1, (0., 10.), ColormapName::Grayscale)),
                raw => Ok(RenderStyle::ExprVm {
                    prog: ExprProgram::compile(raw).unwrap(),
                    rescale: (0., 10.),
                    colormap: ColormapName::Grayscale,
                }),
            },
            |_, _, _| (1, 1),
        )
        .await
        .unwrap();
        assert_eq!(used, [url]);
        assert!(failed.is_empty());
        let scale = if expr == Some("b1*2") { 2. } else { 1. };
        for (key, expected) in [
            ("count", 1.),
            ("sum", 4. * scale),
            ("mean", 4. * scale),
            ("min", 2. * scale),
            ("max", 10. * scale),
        ] {
            assert_eq!(v["b1"][key], expected, "{expr:?} {key}: {v}");
        }
    }
}

#[tokio::test]
async fn mosaic_bare_band_mean_truncates_like_bidx_and_resized_stats() {
    let store = MemoryByteStore::new();
    let bbox = [-102., 38., -100., 40.];
    let mask = rect_polygon_mask(bbox);
    let scenes = [2, 3].map(|value| {
        let url = format!("mem://integer-{value}.tif");
        store.insert(
            url.clone(),
            make_u8_cog(&[vec![value; 16]], 4, 4, bbox, None),
        );
        vec![url]
    });
    let tiler = TilerContext::new(store, 0);
    for (expr, width) in [(None, None), (Some("b1"), Some(4)), (Some("b1"), None)] {
        let mut opts = default_stats_opts(Selection::Mean);
        opts.expr_raw = expr;
        opts.orig_expr_raw = expr;
        opts.width = width;
        if expr.is_none() {
            opts.bidx = &[1];
        }
        let stats = StatsOptions {
            bidx: expr.is_none().then(|| vec![1]),
            ..Default::default()
        };
        let (json, used, failed) = compute_mosaic_scenes_statistics_with_fold(
            &tiler,
            &scenes,
            bbox,
            Some(&mask),
            &opts,
            &stats,
            |_, _| Ok(single_band_style()),
            |_, _, _| (4, 4),
        )
        .await
        .unwrap();
        assert_eq!(used.len(), 2);
        assert!(failed.is_empty());
        assert_eq!(json["b1"]["mean"], 2.0, "{expr:?} {width:?}");
    }
}

#[tokio::test]
async fn mosaic_native_evaluates_expressions_before_mean_selection() {
    let store = MemoryByteStore::new();
    let bounds = [-102., 38., -100., 40.];
    let zone = [-101.75, 39., -100.75, 40.];
    let mask = rect_polygon_mask(zone);
    let urls = ["mem://a.tif", "mem://b.tif"];
    for (url, values) in urls
        .into_iter()
        .zip([vec![2., 10., 3., 6.], vec![4., 6., 3., 6.]])
    {
        store.insert(url, make_f32_cog(&[values], 2, 2, bounds, None));
    }
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let mut opts = default_stats_opts(Selection::Mean);
    opts.expr_raw = Some("b1*b1;b1");
    opts.orig_expr_raw = opts.expr_raw;
    let (v, used, failed) = compute_mosaic_scenes_statistics_with_fold(
        &tiler,
        &urls.map(|url| vec![url.into()]),
        zone,
        Some(&mask),
        &opts,
        &StatsOptions {
            area_weighted: false,
            ..Default::default()
        },
        |_, _| {
            Ok(RenderStyle::ExprMulti {
                progs: vec![
                    ExprProgram::compile("b1*b1").unwrap(),
                    ExprProgram::compile("b1").unwrap(),
                ],
            })
        },
        |_, _, _| (1, 1),
    )
    .await
    .unwrap();
    assert_eq!(used, urls);
    assert!(failed.is_empty());
    // Scene means of the squared values are 10 and 68 with 3/4 and 1/4 coverage.
    assert_eq!(v["b1"]["description"], "b1*b1");
    assert_eq!(v["b1"]["mean"], 24.5);
    assert_eq!(v["b2"]["mean"], 4.25);
}

#[tokio::test]
async fn mosaic_first_typed_canvas_widens_only_for_reached_scenes() {
    let bbox = [0., 0., 2., 2.];
    let store = MemoryByteStore::new();
    let front = "mem://front.tif";
    let rear = "mem://rear.tif";
    let wide = 16_777_217.5;
    store.insert(
        front,
        make_f32_cog(&[vec![42., 0., 42., 0.]], 2, 2, bbox, Some(0.)),
    );
    store.insert(
        rear,
        make_f64_cog(&[vec![wide; 4]], 2, 2, bbox, Some(-9999.)),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    for (first, second, shared) in [(front, rear, None), (rear, front, Some("-9999"))] {
        let common = crate::mosaic::render_ops::CommonNodata::default();
        let opts = MosaicBboxCompositeOpts {
            common_nodata: Some(&common),
            return_mask: false,
            ..default_bbox_opts(Selection::First)
        };
        let scenes = vec![
            vec![first.to_string()],
            vec![second.to_string()],
            vec!["mem://unreachable.tif".into()],
        ];
        let (bytes, used, failed) = run_composite(
            &tiler,
            &scenes,
            bbox,
            2,
            2,
            None,
            &opts,
            OutputFormat::NpyF64,
        )
        .await
        .unwrap();
        assert!(failed.is_empty());
        assert_eq!(common.shared(), shared);
        let h = cogzilla_raster::parse_npy_header(&bytes).unwrap();
        assert_eq!(h.descr, "<f8");
        let expected = if first == front {
            assert_eq!(used, [front, rear]);
            [42., wide, 42., wide]
        } else {
            assert_eq!(used, [rear]);
            [wide; 4]
        };
        assert_eq!(
            &bytes[h.data_offset..],
            expected.map(f64::to_le_bytes).as_flattened()
        );
    }
}

/// Two scenes over the right half and one over the left: the slope is that of the count, for
/// every numeric format, and a polygon does not add an edge of its own (#3334).
#[tokio::test]
async fn count_algorithm_works_on_the_folded_count_3334() {
    use cogzilla_kernel::DemAlgorithm;

    let store = MemoryByteStore::new();
    let bbox = [0., 0., 8., 8.];
    // A row of heights in every scene, whose slope must not show.
    let heights = vec![(1..=8).map(|v| v * 20).collect::<Vec<u8>>().repeat(8)];
    store.insert(
        "mem://all.tif",
        make_u8_cog(&heights, 8, 8, [-8., -8., 16., 16.], None),
    );
    store.insert(
        "mem://right.tif",
        make_u8_cog(&heights, 8, 8, [4., -8., 16., 16.], None),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = ["mem://all.tif", "mem://right.tif"].map(|u| vec![u.to_string()]);
    let algorithm = DemAlgorithm::Slope { z_factor: 100_000. };
    let opts = MosaicBboxCompositeOpts {
        count_algorithm: Some(CountAlgorithm::Style(RenderStyle::Dem {
            band_1based: 1,
            algorithm,
            rescale: (0., 90.),
            colormap: ColormapName::Grayscale,
            math: None,
        })),
        ..default_bbox_opts(Selection::Count)
    };
    let row = [1., 1., 1., 1., 1., 2., 2., 2., 2., 2.];
    let grid =
        crate::algorithms::ResolvedDemGrid::from_bbox(algorithm, bbox, &CrsModel::WGS84, 8, 8);
    let want = cogzilla_kernel::eval_dem_scalar_plane(
        &row.repeat(10),
        cogzilla_kernel::DemPlaneGrid {
            w: 8,
            h: 8,
            halo: 1,
            dx_m: grid.dx_m,
            dy_m: grid.dy_m,
        },
        algorithm,
    );
    assert!(want[0] == 0. && want[3] > 10. && want[4] > 10.);
    let mask = rect_polygon_mask([0., 0., 8., 3.9]);
    for poly in [None, Some(&mask)] {
        for fmt in [OutputFormat::RawF32, OutputFormat::RawF64] {
            let (raw, used, _) = run_composite(&tiler, &scenes, bbox, 8, 8, poly, &opts, fmt)
                .await
                .unwrap();
            assert_eq!(used.len(), 2);
            let got: Vec<f32> = if fmt == OutputFormat::RawF64 {
                decode_f64_le(&raw).iter().map(|&v| v as f32).collect()
            } else {
                decode_f32_le(&raw)
            };
            assert_eq!(got.len(), 64);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                if poly.is_some() && i < 32 {
                    assert!(g.is_nan(), "{fmt:?} {i}");
                } else {
                    assert!((g - w).abs() < 1e-3, "{fmt:?} {i}: {g} != {w}");
                }
            }
        }
    }
}

/// A side of 4096 pixels leaves the renderer no room for a halo in one read. Scenes that start
/// right outside the box must still shape the slope at its edges, on both axes (#3334).
#[tokio::test]
async fn count_algorithm_sees_scenes_around_the_largest_box_3334() {
    use cogzilla_kernel::DemAlgorithm;

    let (long, short) = (40.96, 0.04);
    let algorithm = DemAlgorithm::Slope { z_factor: 1_000. };
    for (w, h) in [(4096_usize, 4_usize), (4, 4096)] {
        let (x1, y1) = if w > h { (long, short) } else { (short, long) };
        let bbox = [0., 0., x1, y1];
        let store = MemoryByteStore::new();
        for (name, bounds) in [
            ("mem://all.tif", [-1., -1., 42., 42.]),
            ("mem://right.tif", [x1, -1., 42., 42.]),
            ("mem://top.tif", [-1., y1, 42., 42.]),
        ] {
            store.insert(name, make_u8_cog(&[vec![1; 64]], 8, 8, bounds, None));
        }
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = ["mem://all.tif", "mem://right.tif", "mem://top.tif"];
        let scenes = scenes.map(|u| vec![u.to_string()]);
        let opts = MosaicBboxCompositeOpts {
            count_algorithm: Some(CountAlgorithm::Style(RenderStyle::Dem {
                band_1based: 1,
                algorithm,
                rescale: (0., 90.),
                colormap: ColormapName::Grayscale,
                math: None,
            })),
            ..default_bbox_opts(Selection::Count)
        };
        let count: Vec<f32> = (0..h + 2)
            .flat_map(|y| {
                (0..w + 2).map(move |x| {
                    1. + f32::from(u8::from(x == w + 1)) + f32::from(u8::from(y == 0))
                })
            })
            .collect();
        let grid =
            crate::algorithms::ResolvedDemGrid::from_bbox(algorithm, bbox, &CrsModel::WGS84, w, h);
        let want = cogzilla_kernel::eval_dem_scalar_plane(
            &count,
            cogzilla_kernel::DemPlaneGrid {
                w,
                h,
                halo: 1,
                dx_m: grid.dx_m,
                dy_m: grid.dy_m,
            },
            algorithm,
        );
        // Steep along the right and the top edge, flat elsewhere.
        let (middle, bottom) = (w / 2, (h - 1) * w);
        assert!(want[middle] > 10. && want[bottom + w - 1] > 10. && want[bottom] == 0.);
        let (raw, used, _) = run_composite(
            &tiler,
            &scenes,
            bbox,
            w as u32,
            h as u32,
            None,
            &opts,
            OutputFormat::RawF32,
        )
        .await
        .unwrap();
        assert_eq!(used.len(), 3, "{w}x{h}");
        let got = decode_f32_le(&raw);
        assert_eq!(got.len(), want.len());
        for (i, (g, w_)) in got.iter().zip(&want).enumerate() {
            assert!((g - w_).abs() < 1e-3, "{w}x{h} at {i}: {g} != {w_}");
        }
    }
}
