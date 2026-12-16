use super::*;
use std::future::Future;
use std::pin::Pin;

use cogzilla_catalog::CatalogError;
use cogzilla_catalog::catalog::{DatetimeRange, wgs84_bbox_to_3857};
use cogzilla_catalog::coverage::SampleGrid;
use cogzilla_io::MemoryByteStore;

#[derive(Clone)]
struct TimedScene {
    uri: String,
    bbox_3857: [f64; 4],
    ts_ns: i128,
}

struct TemporalPointCatalog {
    scenes: Vec<TimedScene>,
}

impl TemporalPointCatalog {
    fn new(scenes: Vec<TimedScene>) -> Self {
        Self { scenes }
    }
}

impl SceneCatalog for TemporalPointCatalog {
    fn len(&self) -> usize {
        self.scenes.len()
    }

    fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String> {
        self.scenes
            .iter()
            .filter(|s| {
                s.bbox_3857[0] <= max_x
                    && s.bbox_3857[2] >= min_x
                    && s.bbox_3857[1] <= max_y
                    && s.bbox_3857[3] >= min_y
            })
            .map(|s| s.uri.clone())
            .collect()
    }

    fn query_bbox_3857_in_datetime_async<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        range: &'a DatetimeRange,
        _grid: Option<SampleGrid>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, CatalogError>> + Send + 'a>> {
        let matched: Vec<String> = self
            .scenes
            .iter()
            .filter(|s| {
                s.bbox_3857[0] <= max_x
                    && s.bbox_3857[2] >= min_x
                    && s.bbox_3857[1] <= max_y
                    && s.bbox_3857[3] >= min_y
                    && range.intersects((s.ts_ns, s.ts_ns))
            })
            .map(|s| s.uri.clone())
            .collect();
        Box::pin(async move { Ok(matched) })
    }
}

fn make_window(raw_dt: &str, selection: Selection) -> TemporalWindow {
    TemporalWindow {
        datetime: raw_dt.to_string(),
        range: DatetimeRange::parse(raw_dt).expect("valid datetime range"),
        selection,
    }
}

fn ts_ns(iso: &str) -> i128 {
    DatetimeRange::parse(iso)
        .expect("valid iso timestamp")
        .start_ns
        .expect("start_ns")
}

fn make_const_wgs84_cog(
    width: u32,
    height: u32,
    bbox: [f64; 4],
    band_vals: &[f32],
    nodata: Option<f32>,
) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(width, height)
        .bounds(bbox)
        .nodata(nodata.map(f64::from))
        .build_f32_const(band_vals)
}

#[tokio::test]
async fn temporal_point_and_batch_share_integer_mean_and_header_score_nodata() {
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let store = MemoryByteStore::new();
    let mut scenes = Vec::new();
    for (i, (month, values)) in [
        (1, vec![1]),
        (1, vec![2]),
        (2, vec![2]),
        (3, vec![10, -2]),
        (3, vec![20, -9999]),
    ]
    .into_iter()
    .enumerate()
    {
        let uri = format!("mem://points/{i}.tif");
        let kind = if month == 3 {
            cogzilla_raster::SampleType::Int16
        } else {
            cogzilla_raster::SampleType::Uint8
        };
        let bytes = cogzilla_tiff::fixture::GeoTiffBuilder::new(1, 1)
            .bounds(bbox)
            .nodata((month == 3).then_some(-9999.0))
            .build_typed_f64(
                kind,
                values.len(),
                &values.into_iter().map(f64::from).collect::<Vec<_>>(),
            );
        store.insert(&uri, bytes);
        scenes.push(TimedScene {
            uri,
            bbox_3857: wgs84_bbox_to_3857(bbox),
            ts_ns: ts_ns(&format!("2024-0{month}-15T00:00:00Z")),
        });
    }
    let ctx = TilerContext::new(store, 1 << 20);
    let catalog = TemporalPointCatalog::new(scenes);
    let windows = [
        make_window("2024-01", Selection::Mean),
        make_window("2024-02", Selection::First),
        make_window("2024-03", Selection::LastBandHigh),
    ];
    let pt = (0.5, 0.5);
    let expr = "t2_b1-t1_b1;t3_b1";
    let (one, _, _) = query_temporal_mosaic_point_native(
        &ctx,
        &catalog,
        &windows,
        &[],
        expr,
        pt,
        pt,
        lonlat_deg_to_mercator(pt.0, pt.1),
        &[],
        false,
        None,
        None,
    )
    .await
    .unwrap();
    assert_eq!(one["values"], json!([1.0, 10.0]));
    let (mat, _, _, _) = sample_temporal_mosaic_matrix_native(
        &ctx,
        &catalog,
        &windows,
        &[],
        expr,
        &[pt],
        &[],
        ResampleMode::Nearest,
        false,
        None,
        None,
        0,
        None,
    )
    .await
    .unwrap();
    assert_eq!(mat.rows[0], [1.0, 2.0, 10.0]);
}

#[tokio::test]
async fn query_temporal_mosaic_point_two_window_diff_and_multipart() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bbox);
    let store = MemoryByteStore::new();
    let u1 = "mem://bitemp_pts/pt_t1.tif";
    let u2 = "mem://bitemp_pts/pt_t2.tif";
    store.insert(u1, make_const_wgs84_cog(8, 8, bbox, &[20.0, 40.0], None));
    store.insert(u2, make_const_wgs84_cog(8, 8, bbox, &[70.0, 100.0], None));
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let cat = TemporalPointCatalog::new(vec![
        TimedScene {
            uri: u1.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-01-15T00:00:00Z"),
        },
        TimedScene {
            uri: u2.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-07-15T00:00:00Z"),
        },
    ]);
    let windows = vec![
        make_window("2024-01", Selection::First),
        make_window("2024-07", Selection::First),
    ];

    let (lon, lat) = (-9.5, 40.5);
    let (mx, my) = lonlat_deg_to_mercator(lon, lat);
    let (val, assets, _) = query_temporal_mosaic_point_native(
        &ctx,
        &cat,
        &windows,
        &[],
        "t2_b1 - t1_b1; t2_b2 - t1_b2",
        (lon, lat),
        (lon, lat),
        (mx, my),
        &[],
        false,
        None,
        None,
    )
    .await
    .expect("point query succeeds");

    assert_eq!(val["coordinates"], json!([lon, lat]));
    assert_eq!(val["values"], json!([50.0, 60.0]));
    assert_eq!(val["band_names"], json!(["b1", "b2"]));
    assert_eq!(
        val["band_descriptions"],
        json!(["t2_b1 - t1_b1", "t2_b2 - t1_b2"])
    );
    assert_eq!(assets, vec![format!("t1:{u1}"), format!("t2:{u2}")]);

    // Subsetting with bidx = &[2] maps band 2 of each window to t1_b1 / t2_b1.
    let (val_sub, _, _) = query_temporal_mosaic_point_native(
        &ctx,
        &cat,
        &windows,
        &[],
        "t2_b1 - t1_b1",
        (lon, lat),
        (lon, lat),
        (mx, my),
        &[2],
        false,
        None,
        None,
    )
    .await
    .expect("bidx subsetting succeeds");
    assert_eq!(val_sub["values"], json!([60.0]));

    // Out-of-range bidx returns BadRequest.
    let err = query_temporal_mosaic_point_native(
        &ctx,
        &cat,
        &windows,
        &[],
        "t2_b1 - t1_b1",
        (lon, lat),
        (lon, lat),
        (mx, my),
        &[3],
        false,
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[tokio::test]
async fn query_temporal_mosaic_point_selection_modes_union_and_errors() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bbox);
    let store = MemoryByteStore::new();
    let u1a = "mem://bitemp_pts/sel_t1a.tif";
    let u1b = "mem://bitemp_pts/sel_t1b.tif";
    let u2_nd = "mem://bitemp_pts/sel_t2_nd.tif";
    store.insert(u1a, make_const_wgs84_cog(4, 4, bbox, &[10.0], None));
    store.insert(u1b, make_const_wgs84_cog(4, 4, bbox, &[30.0], None));
    store.insert(
        u2_nd,
        make_const_wgs84_cog(4, 4, bbox, &[-9999.0], Some(-9999.0)),
    );
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let cat_t1_only = TemporalPointCatalog::new(vec![
        TimedScene {
            uri: u1a.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-01-10T00:00:00Z"),
        },
        TimedScene {
            uri: u1b.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-01-20T00:00:00Z"),
        },
    ]);
    let windows_mean = vec![
        make_window("2024-01", Selection::Mean),
        make_window("2024-07", Selection::First),
    ];

    let (lon, lat) = (-9.5, 40.5);
    let (mx, my) = lonlat_deg_to_mercator(lon, lat);

    // 1. Intersection mode with missing window 2 -> NoContent.
    let err = query_temporal_mosaic_point_native(
        &ctx,
        &cat_t1_only,
        &windows_mean,
        &[],
        "t2_b1 - t1_b1",
        (lon, lat),
        (lon, lat),
        (mx, my),
        &[],
        false,
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::Empty));

    // 2. Union mode with missing window 2 -> evaluates mean(10, 30) = 20 via fallback branch.
    let (val_union, _, _) = query_temporal_mosaic_point_native(
        &ctx,
        &cat_t1_only,
        &windows_mean,
        &[],
        "where(isfinite(t2_b1), t2_b1, t1_b1)",
        (lon, lat),
        (lon, lat),
        (mx, my),
        &[],
        false,
        None,
        None,
    )
    .await
    .expect("union mode succeeds with one empty window");
    assert_eq!(val_union["values"], json!([20.0]));

    // 3. LastBandHigh on 1-band dataset -> BadRequest.
    let windows_last = vec![
        make_window("2024-01", Selection::LastBandHigh),
        make_window("2024-07", Selection::First),
    ];
    let err = query_temporal_mosaic_point_native(
        &ctx,
        &cat_t1_only,
        &windows_last,
        &[],
        "where(isfinite(t2_b1), t2_b1, t1_b1)",
        (lon, lat),
        (lon, lat),
        (mx, my),
        &[],
        false,
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // 4. Intersection mode where window 2 is all nodata -> output is null -> NoContent.
    let cat_with_nd = TemporalPointCatalog::new(vec![
        TimedScene {
            uri: u1a.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-01-10T00:00:00Z"),
        },
        TimedScene {
            uri: u2_nd.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-07-10T00:00:00Z"),
        },
    ]);
    let windows_first = vec![
        make_window("2024-01", Selection::First),
        make_window("2024-07", Selection::First),
    ];
    let err = query_temporal_mosaic_point_native(
        &ctx,
        &cat_with_nd,
        &windows_first,
        &[],
        "t2_b1 - t1_b1",
        (lon, lat),
        (lon, lat),
        (mx, my),
        &[],
        false,
        Some(-9999.0),
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::Empty));
}

#[tokio::test]
async fn sample_temporal_mosaic_matrix_batch_mean_count_lastband_and_union() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bbox);
    let store = MemoryByteStore::new();
    let u1a = "mem://bitemp_pts/mat_t1a.tif";
    let u1b = "mem://bitemp_pts/mat_t1b.tif";
    let u2a = "mem://bitemp_pts/mat_t2a.tif";
    let u2b = "mem://bitemp_pts/mat_t2b.tif";
    // 2-band COGs: band 1 = value, band 2 = quality/weight
    store.insert(u1a, make_const_wgs84_cog(8, 8, bbox, &[10.0, 1.0], None));
    store.insert(u1b, make_const_wgs84_cog(8, 8, bbox, &[30.0, 5.0], None));
    store.insert(u2a, make_const_wgs84_cog(8, 8, bbox, &[50.0, 2.0], None));
    store.insert(u2b, make_const_wgs84_cog(8, 8, bbox, &[90.0, 9.0], None));
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let cat = TemporalPointCatalog::new(vec![
        TimedScene {
            uri: u1a.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-01-10T00:00:00Z"),
        },
        TimedScene {
            uri: u1b.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-01-20T00:00:00Z"),
        },
        TimedScene {
            uri: u2a.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-07-10T00:00:00Z"),
        },
        TimedScene {
            uri: u2b.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-07-20T00:00:00Z"),
        },
    ]);

    let pts = [(-9.75, 40.25), (-9.25, 40.75)];

    // 1. Window 1: Mean (2 bands), Window 2: LastBandHigh (strips last band -> 1 band, picks 90.0)
    let windows = vec![
        make_window("2024-01", Selection::Mean),
        make_window("2024-07", Selection::LastBandHigh),
    ];
    let (mat, rewritten, assets, _) = sample_temporal_mosaic_matrix_native(
        &ctx,
        &cat,
        &windows,
        &[],
        "t2_b1 - t1_b1",
        &pts,
        &[],
        ResampleMode::Nearest,
        false,
        None,
        None,
        64,
        Some(500.0),
    )
    .await
    .expect("matrix sampling succeeds");

    assert_eq!(mat.band_names, vec!["t1_b1", "t1_b2", "t2_b1"]);
    assert_eq!(mat.rows.len(), 2);
    assert_eq!(rewritten, "b3 - b1");
    assert_eq!(assets.len(), 4);
    for row in &mat.rows {
        assert!((row[0] - 20.0).abs() < 1e-6);
        assert!((row[1] - 3.0).abs() < 1e-6);
        assert!((row[2] - 90.0).abs() < 1e-6);
    }

    // 2. Selection::Count yields 1 band per window (count = 2 scenes).
    let windows_count = vec![
        make_window("2024-01", Selection::Count),
        make_window("2024-07", Selection::Count),
    ];
    let (mat_cnt, _, _, _) = sample_temporal_mosaic_matrix_native(
        &ctx,
        &cat,
        &windows_count,
        &[],
        "t2_b1 + t1_b1",
        &pts,
        &[1],
        ResampleMode::Nearest,
        false,
        None,
        None,
        64,
        None,
    )
    .await
    .expect("count matrix sampling succeeds");
    assert_eq!(mat_cnt.band_names, vec!["t1_b1", "t2_b1"]);
    for row in &mat_cnt.rows {
        assert_eq!(row, &[2.0, 2.0]);
    }

    // 3. LastBandHigh with bidx=&[1] (only 1 band) -> BadRequest.
    let err = sample_temporal_mosaic_matrix_native(
        &ctx,
        &cat,
        &windows,
        &[],
        "t2_b1 - t1_b1",
        &pts,
        &[1],
        ResampleMode::Nearest,
        false,
        None,
        None,
        64,
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // 4. Intersection mode with missing window 2 -> NotFound; Union mode fills NaN.
    let cat_t1_only = TemporalPointCatalog::new(vec![TimedScene {
        uri: u1a.into(),
        bbox_3857,
        ts_ns: ts_ns("2024-01-10T00:00:00Z"),
    }]);
    let windows_first = vec![
        make_window("2024-01", Selection::First),
        make_window("2024-07", Selection::First),
    ];
    let err = sample_temporal_mosaic_matrix_native(
        &ctx,
        &cat_t1_only,
        &windows_first,
        &[],
        "t2_b1 - t1_b1",
        &pts,
        &[1],
        ResampleMode::Nearest,
        false,
        None,
        None,
        64,
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::NotFound(_)));

    let (mat_union, _, _, _) = sample_temporal_mosaic_matrix_native(
        &ctx,
        &cat_t1_only,
        &windows_first,
        &[],
        "where(isfinite(t2_b1), t2_b1, t1_b1)",
        &pts,
        &[1],
        ResampleMode::Nearest,
        false,
        None,
        None,
        64,
        None,
    )
    .await
    .expect("union matrix sampling succeeds with empty window");
    assert_eq!(mat_union.band_names, vec!["t1_b1", "t2_b1"]);
    for row in &mat_union.rows {
        assert!((row[0] - 10.0).abs() < 1e-6);
        assert!(row[1].is_nan());
    }
}

#[tokio::test]
async fn discretize_temporal_profile_native_grid_and_geodesic_paths() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bbox);
    let store = MemoryByteStore::new();
    let u1 = "mem://bitemp_pts/prof_t1.tif";
    store.insert(u1, make_const_wgs84_cog(16, 16, bbox, &[12.0], None));
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let cat = TemporalPointCatalog::new(vec![TimedScene {
        uri: u1.into(),
        bbox_3857,
        ts_ns: ts_ns("2024-01-15T00:00:00Z"),
    }]);
    let first_win = make_window("2024-01", Selection::First);

    // 1. NativeGrid inside bounds returns (profile, None) with sampled points.
    let in_bounds = vec![vec![(-9.8, 40.2), (-9.2, 40.8)]];
    let (prof_native, step_native) = discretize_temporal_profile_native(
        &ctx,
        &cat,
        &first_win,
        &[],
        &in_bounds,
        false,
        ProfileSampling::NativeGrid,
    )
    .await
    .expect("native grid discretization succeeds");
    assert!(step_native.is_none());
    assert!(!prof_native.lonlat_pts.is_empty());

    // 2. NativeGrid outside bounds returns NotFound.
    let out_bounds = vec![vec![(20.0, 10.0), (21.0, 11.0)]];
    let err = discretize_temporal_profile_native(
        &ctx,
        &cat,
        &first_win,
        &[],
        &out_bounds,
        false,
        ProfileSampling::NativeGrid,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::OutOfBounds(_)));

    // 3. NativeGrid when catalog points to a missing COG surfaces fetch error.
    let broken_cat = TemporalPointCatalog::new(vec![TimedScene {
        uri: "mem://bitemp_pts/prof_missing.tif".into(),
        bbox_3857,
        ts_ns: ts_ns("2024-01-15T00:00:00Z"),
    }]);
    assert!(
        discretize_temporal_profile_native(
            &ctx,
            &broken_cat,
            &first_win,
            &[],
            &in_bounds,
            false,
            ProfileSampling::NativeGrid,
        )
        .await
        .is_err()
    );

    // 4. Geodesic FixedSamples does not need catalog scenes and returns Some(avg_step_m).
    let empty_cat = TemporalPointCatalog::new(vec![]);
    let (prof_geo, step_geo) = discretize_temporal_profile_native(
        &ctx,
        &empty_cat,
        &first_win,
        &[],
        &in_bounds,
        false,
        ProfileSampling::FixedSamples(10),
    )
    .await
    .expect("geodesic discretization succeeds");
    assert_eq!(prof_geo.lonlat_pts.len(), 10);
    assert!(step_geo.is_some_and(|s| s > 0.0));
}

#[tokio::test]
async fn quality_high_without_quality_expr_errors_even_on_empty_windows() {
    let store = MemoryByteStore::new();
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);
    let empty_cat = TemporalPointCatalog::new(vec![]);
    let windows = vec![
        TemporalWindow {
            datetime: "2024-01-01T00:00:00Z/2024-01-31T00:00:00Z".into(),
            range: cogzilla_catalog::datetime::DatetimeRange::parse(
                "2024-01-01T00:00:00Z/2024-01-31T00:00:00Z",
            )
            .unwrap(),
            selection: Selection::QualityHigh,
        },
        TemporalWindow {
            datetime: "2024-06-01T00:00:00Z/2024-06-30T00:00:00Z".into(),
            range: cogzilla_catalog::datetime::DatetimeRange::parse(
                "2024-06-01T00:00:00Z/2024-06-30T00:00:00Z",
            )
            .unwrap(),
            selection: Selection::First,
        },
    ];

    let err_pt = query_temporal_mosaic_point_native(
        &ctx,
        &empty_cat,
        &windows,
        &[],
        "t2_b1 - t1_b1",
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        &[],
        false,
        None,
        None,
    )
    .await
    .expect_err(
        "quality_high without quality_expr must return BadRequest before empty-window check",
    );
    assert!(
        matches!(err_pt, TilerError::BadRequest(_)),
        "expected BadRequest, got {err_pt:?}"
    );

    let err_mat = sample_temporal_mosaic_matrix_native(
        &ctx,
        &empty_cat,
        &windows,
        &[],
        "t2_b1 - t1_b1",
        &[(0.0, 0.0)],
        &[],
        ResampleMode::Nearest,
        false,
        None,
        None,
        64,
        None,
    )
    .await
    .expect_err(
        "quality_high without quality_expr must return BadRequest before empty-window check",
    );
    assert!(
        matches!(err_mat, TilerError::BadRequest(_)),
        "expected BadRequest, got {err_mat:?}"
    );

    // Whitespace-only quality_expr must also be rejected for quality_high.
    let err_ws =
        validate_window_quality_expr([Selection::QualityHigh, Selection::First], Some("   "))
            .expect_err("whitespace-only quality_expr must fail");
    assert!(matches!(err_ws, TilerError::BadRequest(_)));
}
