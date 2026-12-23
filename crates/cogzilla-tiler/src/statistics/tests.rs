use cogzilla_zonal::PolygonMaskCrsExt;
use std::sync::Arc;

use crate::ExprProgram;
use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample};
use cogzilla_zonal::StatsOptions;

use crate::cog::TilerContext;
use crate::error::TilerError;

use super::compute_statistics_with_options;

async fn open_f32_cog(
    uri: &str,
    w: u32,
    h: u32,
    vals: &[f32],
    nodata: Option<&str>,
) -> (TilerContext<MemoryByteStore>, Arc<OpenedCog>) {
    let bytes = GeoTiffBuilder::new(w, h)
        .nodata(nodata.and_then(|s| s.parse().ok()))
        .build_raw(1, GeoTiffSample::F32, GeoTiffLayout::Chunky, |buf| {
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        });
    crate::test_support::open_mem_cog(uri, bytes).await
}

async fn open_u8_cog(
    uri: &str,
    w: u32,
    h: u32,
    vals: &[u8],
    nodata: Option<&str>,
) -> (TilerContext<MemoryByteStore>, Arc<OpenedCog>) {
    let bytes = GeoTiffBuilder::new(w, h)
        .nodata(nodata.and_then(|s| s.parse().ok()))
        .build_raw(1, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
            buf.extend_from_slice(vals);
        });
    crate::test_support::open_mem_cog(uri, bytes).await
}

#[tokio::test]
async fn statistics_min_max_mean_std_and_percentiles_accuracy() {
    // 4x4 raster with exact values 1..=16:
    // sum = 136, mean = 8.5, population variance = 21.25, std = sqrt(21.25) ≈ 4.6097722
    let vals: Vec<f32> = (1..=16).map(|v| v as f32).collect();
    let (ctx, cog) = open_f32_cog("mem://stats_ramp.tif", 4, 4, &vals, None).await;
    let opts = StatsOptions {
        percentiles: vec![0.0, 25.0, 50.0, 75.0, 100.0],
        ..StatsOptions::default()
    };

    let json = compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &opts)
        .await
        .unwrap();
    let b1 = &json["b1"];

    assert_eq!(b1["min"].as_f64(), Some(1.0));
    assert_eq!(b1["max"].as_f64(), Some(16.0));
    assert!((b1["mean"].as_f64().unwrap() - 8.5).abs() < 1e-5);
    assert!((b1["std"].as_f64().unwrap() - 21.25_f64.sqrt()).abs() < 1e-4);
    // rio-tiler quantile_rank: ceil(q * n) - 1 -> for 1..=16, 50% is lower middle (8.0)
    assert!((b1["median"].as_f64().unwrap() - 8.0).abs() < 1e-5);
    assert!((b1["sum"].as_f64().unwrap() - 136.0).abs() < 1e-5);
    assert_eq!(b1["valid_pixels"].as_u64(), Some(16));
    assert_eq!(b1["masked_pixels"].as_u64(), Some(0));
    assert!((b1["valid_percent"].as_f64().unwrap() - 100.0).abs() < 1e-5);

    assert!((b1["percentile_0"].as_f64().unwrap() - 1.0).abs() < 1e-5);
    assert!((b1["percentile_25"].as_f64().unwrap() - 4.0).abs() < 1e-5);
    assert!((b1["percentile_50"].as_f64().unwrap() - 8.0).abs() < 1e-5);
    assert!((b1["percentile_75"].as_f64().unwrap() - 12.0).abs() < 1e-5);
    assert!((b1["percentile_100"].as_f64().unwrap() - 16.0).abs() < 1e-5);
}

#[tokio::test]
async fn statistics_histogram_bins_edges_and_range() {
    // 16 values: four each in [0, 10), [10, 20), [20, 30), [30, 40]
    let vals: Vec<f32> = vec![
        1.0, 2.0, 5.0, 9.0, //
        11.0, 12.0, 15.0, 19.0, //
        21.0, 22.0, 25.0, 29.0, //
        31.0, 32.0, 35.0, 40.0, //
    ];
    let (ctx, cog) = open_f32_cog("mem://stats_hist.tif", 4, 4, &vals, None).await;

    // Explicit histogram_bins + histogram_range
    let opts_range = StatsOptions {
        histogram_bins: 4,
        histogram_range: Some((0.0, 40.0)),
        ..StatsOptions::default()
    };
    let json = compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &opts_range)
        .await
        .unwrap();
    let hist = json["b1"]["histogram"]
        .as_array()
        .expect("histogram [counts, edges]");
    assert_eq!(hist.len(), 2);
    let counts: Vec<u64> = hist[0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    let edges: Vec<f64> = hist[1]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(counts, vec![4, 4, 4, 4]);
    assert_eq!(edges.len(), 5);
    assert!((edges[0] - 0.0).abs() < 1e-6);
    assert!((edges[4] - 40.0).abs() < 1e-6);

    // Custom non-uniform histogram_edges: [0, 10, 30, 40] -> counts [4, 8, 4]
    let opts_edges = StatsOptions {
        histogram_edges: Some(vec![0.0, 10.0, 30.0, 40.0]),
        ..StatsOptions::default()
    };
    let json_e = compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &opts_edges)
        .await
        .unwrap();
    let hist_e = json_e["b1"]["histogram"].as_array().unwrap();
    let counts_e: Vec<u64> = hist_e[0]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(counts_e, vec![4, 8, 4]);
}

#[tokio::test]
async fn statistics_nodata_exclusion_and_all_nodata_handling() {
    // Partial nodata (-9999): 8 masked, 8 valid (4x 10.0, 4x 30.0 => mean=20, std=10)
    let partial: Vec<f32> = vec![
        -9999.0, -9999.0, -9999.0, -9999.0, //
        -9999.0, -9999.0, -9999.0, -9999.0, //
        10.0, 10.0, 10.0, 10.0, //
        30.0, 30.0, 30.0, 30.0, //
    ];
    let (ctx, cog) =
        open_f32_cog("mem://stats_partial_nd.tif", 4, 4, &partial, Some("-9999")).await;
    let json = compute_statistics_with_options(
        &ctx,
        &cog,
        1024,
        None,
        false,
        None,
        &StatsOptions::default(),
    )
    .await
    .unwrap();
    let b1 = &json["b1"];
    assert_eq!(b1["valid_pixels"].as_u64(), Some(8));
    assert_eq!(b1["masked_pixels"].as_u64(), Some(8));
    assert!((b1["valid_percent"].as_f64().unwrap() - 50.0).abs() < 1e-5);
    assert_eq!(b1["min"].as_f64(), Some(10.0));
    assert_eq!(b1["max"].as_f64(), Some(30.0));
    assert!((b1["mean"].as_f64().unwrap() - 20.0).abs() < 1e-5);
    assert!((b1["std"].as_f64().unwrap() - 10.0).abs() < 1e-5);

    // All-nodata raster: 0 valid, 16 masked, valid_percent == 0.0
    let all_nd = vec![-9999.0f32; 16];
    let (ctx_nd, cog_nd) =
        open_f32_cog("mem://stats_all_nd.tif", 4, 4, &all_nd, Some("-9999")).await;
    let json_nd = compute_statistics_with_options(
        &ctx_nd,
        &cog_nd,
        1024,
        None,
        false,
        None,
        &StatsOptions::default(),
    )
    .await
    .unwrap();
    let b1_nd = &json_nd["b1"];
    assert_eq!(b1_nd["valid_pixels"].as_u64(), Some(0));
    assert_eq!(b1_nd["masked_pixels"].as_u64(), Some(16));
    assert_eq!(b1_nd["valid_percent"].as_f64(), Some(0.0));
    assert!(b1_nd["min"].is_null());
    assert!(b1_nd["max"].is_null());
    assert!(b1_nd["mean"].is_null());
}

#[tokio::test]
async fn statistics_categorical_vs_continuous_and_category_filter() {
    // 4x4 uint8: 1 (x5), 2 (x7), 5 (x4)
    let vals: Vec<u8> = vec![
        1, 1, 1, 1, //
        1, 2, 2, 2, //
        2, 2, 2, 2, //
        5, 5, 5, 5, //
    ];
    let (ctx, cog) = open_u8_cog("mem://stats_cat.tif", 4, 4, &vals, None).await;

    // Continuous mode: no categories map, continuous histogram [[counts], [edges]]
    let cont = compute_statistics_with_options(
        &ctx,
        &cog,
        1024,
        None,
        false,
        None,
        &StatsOptions::default(),
    )
    .await
    .unwrap();
    assert!(cont["b1"].get("categories").is_none());
    assert_eq!(cont["b1"]["histogram"].as_array().unwrap().len(), 2);

    // Categorical mode: categories map has exact counts for 1, 2, 5
    let cat_opts = StatsOptions {
        categorical: true,
        ..StatsOptions::default()
    };
    let cat = compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &cat_opts)
        .await
        .unwrap();
    let cats = cat["b1"]["categories"]
        .as_object()
        .expect("categories object");
    assert_eq!(cats.get("1").and_then(|v| v.as_u64()), Some(5));
    assert_eq!(cats.get("2").and_then(|v| v.as_u64()), Some(7));
    assert_eq!(cats.get("5").and_then(|v| v.as_u64()), Some(4));

    // Categorical mode with explicit `categories` filter restricts reported keys
    let filtered_opts = StatsOptions {
        categorical: true,
        categories: Some(vec![1.0, 5.0]),
        ..StatsOptions::default()
    };
    let filtered =
        compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &filtered_opts)
            .await
            .unwrap();
    let fcats = filtered["b1"]["categories"].as_object().unwrap();
    assert_eq!(fcats.len(), 2);
    assert_eq!(fcats.get("1").and_then(|v| v.as_u64()), Some(5));
    assert_eq!(fcats.get("5").and_then(|v| v.as_u64()), Some(4));
    assert!(!fcats.contains_key("2"));
}

#[tokio::test]
async fn statistics_rejects_out_of_range_bidx_and_expression_bands() {
    let vals = vec![1.0f32; 16];
    let (ctx, cog) = open_f32_cog("mem://stats_oob_bidx.tif", 4, 4, &vals, None).await;

    for bad_bidx in [vec![0u16], vec![2u16]] {
        let opts = StatsOptions {
            bidx: Some(bad_bidx),
            ..StatsOptions::default()
        };
        let err = compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &opts)
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
    }

    let prog = ExprProgram::compile("b1 + b2").unwrap();
    let opts_expr = StatsOptions {
        expressions: Some(vec![("b1 + b2".to_string(), prog.into_program())]),
        ..StatsOptions::default()
    };
    let err = compute_statistics_with_options(&ctx, &cog, 1024, None, false, None, &opts_expr)
        .await
        .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
}

#[tokio::test]
async fn statistics_native_f64_unscale_preserves_f64_scale_offset_precision_1698() {
    // Cancellation case: raw = 2^24, scale = 1 + 2^-24, offset = -2^24.
    // In f64: 2^24 * (1 + 2^-24) - 2^24 == 1.0 exactly.
    // If scale is rounded to f32: (1 + 2^-24) as f32 == 1.0, producing 0.0!
    let raw_val = 16_777_216.0_f64; // 2^24
    let scale_f64 = 1.0_f64 + 1.0_f64 / 16_777_216.0_f64; // 1 + 2^-24
    let offset_f64 = -16_777_216.0_f64; // -2^24
    assert_eq!(scale_f64 as f32, 1.0_f32);
    assert_eq!(raw_val * scale_f64 + offset_f64, 1.0_f64);

    let xml = format!(
        "<GDALMetadata>\
             <Item name=\"SCALE\" role=\"scale\" sample=\"0\">{scale_f64:.17}</Item>\
             <Item name=\"OFFSET\" role=\"offset\" sample=\"0\">{offset_f64:.17}</Item>\
             </GDALMetadata>"
    );
    let raw_bytes: Vec<u8> = vec![raw_val; 4 * 4]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let tiff = cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 4)
        .gdal_metadata(xml)
        .build_raw_ifd(1, 64, 3, &raw_bytes);

    let store = MemoryByteStore::new();
    store.insert("mem://stats_f64_cancel_1698.tif", tiff);
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx
        .open_cog("mem://stats_f64_cancel_1698.tif")
        .await
        .unwrap();

    let json = compute_statistics_with_options(
        &ctx,
        &cog,
        1024,
        None,
        true,
        None,
        &StatsOptions::default(),
    )
    .await
    .unwrap();
    let b1 = &json["b1"];
    assert_eq!(b1["min"].as_f64(), Some(1.0));
    assert_eq!(b1["max"].as_f64(), Some(1.0));
    assert_eq!(b1["mean"].as_f64(), Some(1.0));
    assert_eq!(b1["sum"].as_f64(), Some(16.0));
}

#[tokio::test]
async fn explicit_dims_polygon_grid_reserves_actual_peak_and_scopes_lease_1904() {
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};
    use cogzilla_zonal::{PolygonMask, zone_types::ZoneGeometry};

    // One f32 plane plus retained geometry and weighted reducer scratch.
    let est = super::exact_grid_stats_bytes(1024, 1024, 1, false).unwrap();
    assert_eq!(est, 52 * 1024 * 1024);

    let tif = GeoTiffBuilder::new(16, 16)
        .bounds([-10.0, 40.0, -9.0, 41.0])
        .build_f32_const(&[42.0]);
    let poly = ZoneGeometry::Polygon(vec![vec![
        [-9.8, 40.2],
        [-9.2, 40.2],
        [-9.2, 40.8],
        [-9.8, 40.8],
        [-9.8, 40.2],
    ]]);
    let (pm, _) = PolygonMask::from_zone_geometry_in_crs(&poly, None).unwrap();
    let explicit_opts = StatsOptions {
        width: Some(1024),
        height: Some(1024),
        ..StatsOptions::default()
    };

    // 1. Oversized (16 MiB budget < 52 MiB grid peak) -> WorkError::TooLarge.
    let store1 = MemoryByteStore::new();
    store1.insert("mem://burn.tif", tif.clone());
    let tight = Arc::new(WorkingMemoryBudget::new(16 * 1024 * 1024));
    let ctx1 = TilerContext::new(store1, 4 * 1024 * 1024).with_working_mem(Arc::clone(&tight));
    let cog1 = ctx1.open_cog("mem://burn.tif").await.unwrap();
    let err =
        compute_statistics_with_options(&ctx1, &cog1, 1024, Some(&pm), false, None, &explicit_opts)
            .await
            .unwrap_err();
    assert!(
        matches!(err, TilerError::Work(WorkError::TooLarge { .. })),
        "expected WorkError::TooLarge for 52 MiB explicit grid on 16 MiB budget, got {err:?}"
    );
    assert_eq!(tight.snapshot().live_bytes, 0);

    // 2. Contended (128 MiB budget with 96 MiB held -> 32 MiB free < 52 MiB) -> WorkError::Busy.
    let store2 = MemoryByteStore::new();
    store2.insert("mem://burn.tif", tif);
    let shared = Arc::new(WorkingMemoryBudget::new(128 * 1024 * 1024));
    let ctx2 = TilerContext::new(store2, 4 * 1024 * 1024).with_working_mem(Arc::clone(&shared));
    let cog2 = ctx2.open_cog("mem://burn.tif").await.unwrap();
    let held = shared.try_acquire(96 * 1024 * 1024).unwrap();
    let err_busy =
        compute_statistics_with_options(&ctx2, &cog2, 1024, Some(&pm), false, None, &explicit_opts)
            .await
            .unwrap_err();
    assert!(
        matches!(err_busy, TilerError::Work(WorkError::Busy { .. })),
        "expected WorkError::Busy when headroom is contended, got {err_busy:?}"
    );

    // 3. Releasing contention allows the grid evaluation to succeed and drop its scoped lease cleanly.
    drop(held);
    let ok =
        compute_statistics_with_options(&ctx2, &cog2, 1024, Some(&pm), false, None, &explicit_opts)
            .await
            .unwrap();
    assert!((ok["b1"]["mean"].as_f64().unwrap() - 42.0).abs() < 1e-4);
    assert_eq!(shared.snapshot().live_bytes, 0);
}

/// #3486: the source window is rounded once, so `max_size` sees 5000x5 and not 4096x4.
#[tokio::test]
async fn polygon_grid_applies_max_size_to_the_native_window_3486() {
    use cogzilla_zonal::{PolygonMask, zone_types::ZoneGeometry};

    let tif = GeoTiffBuilder::new(5000, 5)
        .bounds([0.0, 0.0, 50.0, 0.05])
        .build_f32_const(&[1.0]);
    let (ctx, cog) = crate::test_support::open_mem_cog("mem://stats_5000x5.tif", tif).await;
    let poly = ZoneGeometry::Polygon(vec![vec![
        [0.0, 0.0],
        [50.0, 0.0],
        [50.0, 0.05],
        [0.0, 0.05],
        [0.0, 0.0],
    ]]);
    let (pm, _) = PolygonMask::from_zone_geometry_in_crs(&poly, None).unwrap();
    // `dst_crs` takes the render grid rather than the native exact window.
    let opts = StatsOptions {
        dst_crs: Some(cogzilla_proj::CrsModel::WGS84),
        max_size_explicit: true,
        ..StatsOptions::default()
    };
    let json = compute_statistics_with_options(&ctx, &cog, 1024, Some(&pm), false, None, &opts)
        .await
        .unwrap();
    // max_size_dims(5000, 5, 1024) == (1024, 2).
    assert_eq!(json["b1"]["count"].as_f64(), Some(2048.0));
}

/// #3005: the `max_size` grid is rio-tiler's `_get_width_height`, whose short side is rounded up.
#[tokio::test]
async fn statistics_max_size_and_single_dimension_round_the_derived_side_up() {
    let stats = |ctx, cog, max_size, opts: StatsOptions| async move {
        let json = compute_statistics_with_options(&ctx, &cog, max_size, None, false, None, &opts)
            .await
            .unwrap();
        json["b1"].clone()
    };
    let px = |b1: &serde_json::Value| b1["valid_pixels"].as_u64();

    // 47x27 at max_size=32 -> 32 x ceil(32 * 27 / 47) = 32x19 = 608 pixels (rounding gave 32x18).
    let vals: Vec<u8> = (0..47 * 27).map(|i| (i % 251) as u8).collect();
    let (ctx, cog) = open_u8_cog("mem://stats_47x27.tif", 47, 27, &vals, None).await;
    let b1 = stats(ctx, cog, 32, StatsOptions::default()).await;
    assert_eq!(px(&b1), Some(608));
    // A lone `width` / `height` derives the other side the same way: 32x19 and 34x19.
    for (width, height, expected) in [(Some(32), None, 608), (None, Some(19), 646)] {
        let (ctx, cog) = open_u8_cog("mem://stats_47x27.tif", 47, 27, &vals, None).await;
        let opts = StatsOptions {
            width,
            height,
            ..StatsOptions::default()
        };
        assert_eq!(px(&stats(ctx, cog, 1024, opts).await), Some(expected));
    }

    // 2x22 at max_size=16 -> ceil(16 / 11) x 16 = 2x16: both columns are sampled, 32 pixels.
    // Each row holds (r, 45 - r), so any set of whole rows has mean 22.5; one column would not.
    let vals: Vec<u8> = (0..22u8).flat_map(|r| [r, 45 - r]).collect();
    let (ctx, cog) = open_u8_cog("mem://stats_2x22.tif", 2, 22, &vals, None).await;
    let b1 = stats(ctx, cog, 16, StatsOptions::default()).await;
    assert_eq!(b1["count"].as_f64(), Some(32.0));
    assert_eq!(b1["mean"].as_f64(), Some(22.5));
}

/// #3005: `valid_percent` rounds half to even at two decimals, as Python's `round(x, 2)` does.
#[tokio::test]
async fn statistics_valid_percent_rounds_half_to_even() {
    // (width, height, valid pixels, expected): 78.125 -> 78.12, 79.925 -> 79.92, 78.135 -> 78.14.
    let cases = [
        (8u32, 4u32, 25usize, 78.12),
        (80, 50, 3197, 79.92),
        (200, 100, 15627, 78.14),
    ];
    for (w, h, valid, expected) in cases {
        // A constant band and a varying one take different reductions.
        for constant in [true, false] {
            let vals: Vec<u8> = (0..(w * h) as usize)
                .map(|i| match (i < valid, constant) {
                    (false, _) => 0,
                    (true, true) => 7,
                    (true, false) => 1 + (i % 200) as u8,
                })
                .collect();
            let (ctx, cog) = open_u8_cog("mem://stats_pct.tif", w, h, &vals, Some("0")).await;
            let json = compute_statistics_with_options(
                &ctx,
                &cog,
                1024,
                None,
                false,
                None,
                &StatsOptions::default(),
            )
            .await
            .unwrap();
            assert_eq!(
                json["b1"]["valid_percent"].as_f64(),
                Some(expected),
                "{valid} of {} valid, constant={constant}",
                w * h
            );
        }
    }
}

#[test]
fn polygon_grid_bbox_contains_curved_utm_edge() {
    let (mask,wgs) = cogzilla_zonal::PolygonMask::from_geojson(&serde_json::json!({
        "type":"Polygon","coordinates":[[[-105.5,45],[-104.5,45],[-104.5,46],[-105.5,46],[-105.5,45]]]
    })).unwrap();
    let utm = cogzilla_proj::CrsModel::from_epsg(32613).unwrap();
    let (_, south) = utm.from_lonlat_deg_raw(-105., 45.);
    assert!(mask.bbox_in_crs(&utm).unwrap()[1] > south + 100.);
    let bounds = super::polygon_grid_bbox(&mask, wgs, &utm).unwrap();
    for i in 0..=100 {
        let (x, y) = utm.from_lonlat_deg_raw(-105.5 + f64::from(i) / 100., 45.);
        assert!((bounds[0]..=bounds[2]).contains(&x));
        assert!((bounds[1]..=bounds[3]).contains(&y));
    }
}
