use super::*;
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_zarr::{RectilinearAxis, RectilinearGrid, ZarrCrs};
use cogzilla_zonal::PolygonMaskCrsExt;

fn test_zarr_geo(
    crs: CrsModel,
    grid: ZarrGrid,
    width: u32,
    height: u32,
    bounds: [f64; 4],
) -> ZarrGeo {
    ZarrGeo {
        crs: ZarrCrs {
            model: crs,
            epsg: None,
            description: "test".to_string(),
        },
        grid,
        width,
        height,
        bounds,
        x_dim: "x".to_string(),
        y_dim: "y".to_string(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    }
}

#[test]
fn zarr_ring_lon_shifts_handles_0_360_and_projected_grids() {
    let p2c_0_360 = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 90.0,
    };
    let zarr_0_360 = test_zarr_geo(
        CrsModel::WGS84,
        ZarrGrid::Regular(p2c_0_360),
        360,
        180,
        [0.0, -90.0, 360.0, 90.0],
    );

    let west_ring = [
        (-120.0, 30.0),
        (-110.0, 30.0),
        (-110.0, 40.0),
        (-120.0, 40.0),
        (-120.0, 30.0),
    ];
    assert_eq!(zarr_ring_lon_shifts(&west_ring, &zarr_0_360), vec![360.0]);

    let prime_meridian_ring = [
        (-10.0, 10.0),
        (10.0, 10.0),
        (10.0, 20.0),
        (-10.0, 20.0),
        (-10.0, 10.0),
    ];
    assert_eq!(
        zarr_ring_lon_shifts(&prime_meridian_ring, &zarr_0_360),
        vec![0.0, 360.0]
    );

    let p2c_merc = Affine2D {
        a: 1000.0,
        b: 0.0,
        c: -100_000.0,
        d: 0.0,
        e: -1000.0,
        f: 100_000.0,
    };
    let zarr_merc = test_zarr_geo(
        CrsModel::WEB_MERCATOR,
        ZarrGrid::Regular(p2c_merc),
        200,
        200,
        [-100_000.0, -100_000.0, 100_000.0, 100_000.0],
    );
    assert_eq!(zarr_ring_lon_shifts(&west_ring, &zarr_merc), vec![0.0]);
}

#[test]
fn densify_ring_lonlat_to_pixel_for_zarr_matches_cog_grids() {
    let p2c_merc = Affine2D {
        a: 1000.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1000.0,
        f: 6_000_000.0,
    };
    let c2p_merc = p2c_merc.invert().unwrap();
    let ring_merc = [
        (0.5, 45.0),
        (1.0, 45.0),
        (1.0, 45.5),
        (0.5, 45.5),
        (0.5, 45.0),
    ];
    let zarr_reg_merc = test_zarr_geo(
        CrsModel::WEB_MERCATOR,
        ZarrGrid::Regular(p2c_merc),
        200,
        200,
        [0.0, 5_800_000.0, 200_000.0, 6_000_000.0],
    );
    let mut cog_pts = Vec::new();
    cogzilla_zonal::visit_densified_lonlat(&ring_merc, true, ring_merc.len(), false, |lon, lat| {
        let (sx, sy) = cogzilla_zonal::lonlat_to_dataset_crs(
            &CrsModel::WEB_MERCATOR,
            false,
            false,
            0.0,
            lon,
            lat,
        );
        let (c, r) = c2p_merc.forward(sx, sy);
        cog_pts.push((
            cogzilla_zonal::snap_near_int(c),
            cogzilla_zonal::snap_near_int(r),
        ));
    });
    let zarr_reg_pts =
        densify_ring_lonlat_to_pixel_for_zarr(&ring_merc, &zarr_reg_merc, 0.0, ring_merc.len());
    assert_eq!(cog_pts, zarr_reg_pts);

    let xs: Vec<f64> = (0..10).map(|i| 240.5 + i as f64).collect();
    let ys: Vec<f64> = (0..10).map(|i| 49.5 - i as f64).collect();
    let rect = RectilinearGrid {
        x: RectilinearAxis::from_centers("lon", &xs).unwrap(),
        y: RectilinearAxis::from_centers("lat", &ys).unwrap(),
    };
    let p2c_geo = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 240.0,
        d: 0.0,
        e: -1.0,
        f: 50.0,
    };
    let c2p_geo = p2c_geo.invert().unwrap();
    let zarr_rect = test_zarr_geo(
        CrsModel::WGS84,
        ZarrGrid::Rectilinear1D(rect),
        10,
        10,
        [240.0, 40.0, 250.0, 50.0],
    );
    let geo_ring = [
        (-118.0, 48.0),
        (-115.0, 48.0),
        (-115.0, 44.0),
        (-118.0, 44.0),
        (-118.0, 48.0),
    ];
    let mut cog_geo_pts = Vec::new();
    cogzilla_zonal::visit_densified_lonlat(&geo_ring, true, geo_ring.len(), false, |lon, lat| {
        let (sx, sy) =
            cogzilla_zonal::lonlat_to_dataset_crs(&CrsModel::WGS84, true, true, 360.0, lon, lat);
        let (c, r) = c2p_geo.forward(sx, sy);
        cog_geo_pts.push((
            cogzilla_zonal::snap_near_int(c),
            cogzilla_zonal::snap_near_int(r),
        ));
    });
    let zarr_rect_pts =
        densify_ring_lonlat_to_pixel_for_zarr(&geo_ring, &zarr_rect, 360.0, geo_ring.len());
    assert_eq!(cog_geo_pts.len(), zarr_rect_pts.len());
    for (a, b) in cog_geo_pts.iter().zip(zarr_rect_pts.iter()) {
        assert!(
            (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9,
            "mismatch: {a:?} vs {b:?}"
        );
    }
}

#[test]
fn rectilinear_uneven_axes_diagonal_line_lengths_and_per_cell_weights() {
    let xs = [0.0, 0.0001, 0.001];
    let ys = [0.0, 0.0005, 0.001];
    let rect = RectilinearGrid {
        x: RectilinearAxis::from_centers("lon", &xs).unwrap(),
        y: RectilinearAxis::from_centers("lat", &ys).unwrap(),
    };
    let geo = test_zarr_geo(
        CrsModel::WGS84,
        ZarrGrid::Rectilinear1D(rect),
        3,
        3,
        [-0.00005, -0.00025, 0.00145, 0.00125],
    );

    let line_json = serde_json::json!({
        "type": "LineString",
        "coordinates": [[0.0, 0.0], [0.001, 0.001]]
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&line_json, None).unwrap();
    let meta = ArrayMeta::from_v2_value(
        &serde_json::json!({
            "zarr_format": 2,
            "shape": [3, 3],
            "chunks": [3, 3],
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
    let zone = PreparedZarrZone::prepare(&meta, &dims, &geo, &mask, false)
        .expect("prepare rectilinear line")
        .expect("in-bounds rectilinear line");
    assert_eq!((zone.c0, zone.r0, zone.win_w, zone.win_h), (0, 0, 3, 3));

    let ZarrZoneGeom::Line { line_len_m } = &zone.geom else {
        panic!("expected Line geometry");
    };
    let total_len: f64 = line_len_m.iter().sum();
    let expected_total =
        cogzilla_zonal::wgs84::segment_length_m([0.0, 0.0], [0.001, 0.001]).unwrap();
    assert!(
        (total_len - 156.9037).abs() < 0.05,
        "expected ~156.90 m (not 163.87 m), got {total_len}"
    );
    assert!(
        (total_len - expected_total).abs() < 1e-6,
        "sum of per-cell lengths ({total_len}) must equal geodesic diagonal ({expected_total})"
    );

    // Exact clipped fractions along diagonal y = x against cell edges:
    // x edges: 0.00005, 0.00055; y edges: 0.00025, 0.00075
    // cells: (0,0): 0.05, (1,0): 0.20, (1,1): 0.30, (2,1): 0.20, (2,2): 0.25
    let expected_fracs = [0.05, 0.20, 0.0, 0.0, 0.30, 0.20, 0.0, 0.0, 0.25];
    for (idx, &frac) in expected_fracs.iter().enumerate() {
        let exp_m = frac * expected_total;
        assert!(
            (line_len_m[idx] - exp_m).abs() < 1e-4,
            "cell {idx} expected {exp_m:.6} m (frac {frac}), got {:.6} m",
            line_len_m[idx]
        );
        if frac > 0.0 {
            assert!(zone.cov()[idx] > COV_EPS, "cell {idx} must have cov > 0");
        } else {
            assert!(zone.cov()[idx] <= COV_EPS, "cell {idx} must have cov == 0");
        }
    }

    // Verify length-weighted mean uses the exact clipped physical lengths as weights.
    let pixels = [10.0_f32, 20.0, 999.0, 999.0, 30.0, 40.0, 999.0, 999.0, 50.0];
    let opts = StatsOptions::default();
    let st = zone.stats_json(&pixels, true, "b1", &opts).unwrap();
    let expected_mean = 0.05 * 10.0 + 0.20 * 20.0 + 0.30 * 30.0 + 0.20 * 40.0 + 0.25 * 50.0;
    assert!(
        (st["mean"].as_f64().unwrap() - expected_mean).abs() < 1e-5,
        "expected length-weighted mean {expected_mean}, got {}",
        st["mean"]
    );
    assert!(
        (st["length"].as_f64().unwrap() - expected_total).abs() < 1e-5,
        "expected length {expected_total}, got {}",
        st["length"]
    );
}

#[test]
fn rectilinear_vertical_line_on_cell_edge_matches_coverage_column() {
    // x centres [0.01, 0.02, 0.04] have cell edge 1 at x = 0.015.
    // In f64, coord_to_pixel(0.015) evaluates to 0.9999999999999999; coverage snaps it to
    // pixel 1.0 (column 1), so line-length clipping must also assign it to column 1 (not col 0).
    let rect = RectilinearGrid {
        x: RectilinearAxis::from_centers("lon", &[0.01, 0.02, 0.04]).unwrap(),
        y: RectilinearAxis::from_centers("lat", &[0.01, 0.02, 0.03]).unwrap(),
    };
    let geo = test_zarr_geo(
        CrsModel::WGS84,
        ZarrGrid::Rectilinear1D(rect),
        3,
        3,
        [0.005, 0.005, 0.05, 0.035],
    );
    let line_gj = serde_json::json!({
        "type": "LineString",
        "coordinates": [[0.015, 0.01], [0.015, 0.03]]
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&line_gj, None).unwrap();
    let meta = ArrayMeta::from_v2_value(
        &serde_json::json!({
            "zarr_format": 2,
            "shape": [3, 3],
            "chunks": [3, 3],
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
    let zone = PreparedZarrZone::prepare(&meta, &dims, &geo, &mask, false)
        .expect("prepare vertical boundary line")
        .expect("in-bounds vertical boundary line");
    let line_len_m = match &zone.geom {
        ZarrZoneGeom::Line { line_len_m } => line_len_m.as_slice(),
        other => panic!("expected ZarrZoneGeom::Line, got {other:?}"),
    };
    let expected_total =
        cogzilla_zonal::wgs84::segment_length_m([0.015, 0.01], [0.015, 0.03]).unwrap();

    // Every cell in the prepared window must agree between coverage and physical length,
    // and the vertical line at x=0.015 must live in column 1 (not dropped into column 0).
    assert_eq!(
        zone.c0, 1,
        "vertical line at edge x=0.015 must start at col 1"
    );
    assert_eq!(zone.win_w, 1);
    for row in 0..zone.win_h {
        let idx = row * zone.win_w;
        assert!(zone.cov()[idx] > COV_EPS, "col 1 row {row} cov must be > 0");
        assert!(line_len_m[idx] > 0.0, "col 1 row {row} length must be > 0");
    }
    let sum_m: f64 = line_len_m.iter().sum();
    assert!(
        (sum_m - expected_total).abs() < 1e-4,
        "expected total length {expected_total:.6} m, got {sum_m:.6} m"
    );
}

#[test]
fn zarr_zone_prepare_enforces_working_mem_too_large_and_busy_1904() {
    use cogzilla_raster::Affine2D;
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};
    use std::sync::Arc;

    // 1024x1024 window -> exact_coverage_burn_bytes = 24 MiB + 8 KiB.
    assert_eq!(
        exact_coverage_burn_bytes(1024, 1024),
        Some(24 * 1024 * 1024 + 8 * 1024)
    );
    let geo = test_zarr_geo(
        CrsModel::WGS84,
        ZarrGrid::Regular(Affine2D {
            a: 1.0 / 1024.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0 / 1024.0,
            f: 1.0,
        }),
        1024,
        1024,
        [0.0, 0.0, 1.0, 1.0],
    );
    let meta = ArrayMeta::from_v2_value(
        &serde_json::json!({
            "zarr_format": 2,
            "shape": [1024, 1024],
            "chunks": [256, 256],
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
    let poly_gj = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_gj, None).unwrap();

    // 1. Oversized (16 MiB budget < 24 MiB pre-rasterization peak) -> ZarrError::Work(TooLarge).
    let tight = Arc::new(WorkingMemoryBudget::new(16 * 1024 * 1024));
    let err =
        PreparedZarrZone::prepare_with_working_mem(&meta, &dims, &geo, &mask, false, Some(&tight))
            .unwrap_err();
    assert!(
        matches!(err, ZarrError::Work(WorkError::TooLarge { .. })),
        "expected ZarrError::Work(TooLarge), got {err:?}"
    );
    assert!(matches!(
        crate::zarr::store_adapter::zarr_err_to_tiler_err(err),
        crate::error::TilerError::Work(WorkError::TooLarge { .. })
    ));
    assert_eq!(tight.snapshot().live_bytes, 0);

    // 2. Contended (32 MiB budget with 16 MiB held -> 16 MiB free < 24 MiB) -> ZarrError::Work(Busy).
    let shared = Arc::new(WorkingMemoryBudget::new(32 * 1024 * 1024));
    let held = shared.try_acquire(16 * 1024 * 1024).unwrap();
    let err_busy =
        PreparedZarrZone::prepare_with_working_mem(&meta, &dims, &geo, &mask, false, Some(&shared))
            .unwrap_err();
    assert!(
        matches!(err_busy, ZarrError::Work(WorkError::Busy { .. })),
        "expected ZarrError::Work(Busy), got {err_busy:?}"
    );
    drop(held);
    assert_eq!(shared.snapshot().live_bytes, 0);
}

#[tokio::test]
async fn compute_zarr_mask_stats_enforces_working_mem_via_tiler_context_1904() {
    use crate::context::TilerContext;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_raster::Affine2D;
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};
    use cogzilla_zarr::MemoryStore;
    use std::sync::Arc;

    // 1024x1024 f32 Zarr grid (> WORKING_MEM_RESERVE_THRESHOLD = 8 MiB):
    // - prepare peak: 24 * 1_048_576 + 8 * 1024 = 24 MiB + 8 KiB
    // - retained zone: 8 MiB (+ 8 KiB PerRow)
    // - pixel plane: 4 MiB
    // - CPU weighted-stats scratch incl. radix-sort ping-pong (area_weighted=false): 32 * 1_048_576 = 32 MiB
    // - total CPU stats reservation: 44 MiB + 8 KiB
    let (w, h) = (1024usize, 1024usize);
    let mut zstore = MemoryStore::new();
    let raw_bytes: Vec<u8> = vec![7.0f32; w * h]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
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
    let geo = test_zarr_geo(
        CrsModel::WGS84,
        ZarrGrid::Regular(Affine2D {
            a: 1.0 / (w as f64),
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0 / (h as f64),
            f: 1.0,
        }),
        w as u32,
        h as u32,
        [0.0, 0.0, 1.0, 1.0],
    );
    let sel_var = cogzilla_zarr::SelectedVariable {
        name: "var".to_string(),
        store_prefix: "var".to_string(),
        meta: &meta,
        dims,
        valid_min: None,
        valid_max: None,
    };
    let poly_gj = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_gj, None).unwrap();
    let selection = ZarrBandSelection::Single(Vec::new());
    let opts = StatsOptions::default();

    let caps = ZarrCaps::from_env();
    let single = [("b1".to_string(), selection)];
    let req = ZarrMaskStatsRequest {
        gpu_backend: None,
        stats: None,
        geo: &geo,
        mask: &mask,
        area_weighted: false,
        unscale: false,
        nodata: None,
        opts: &opts,
        empty_if_outside: false,
        temporal_gpu: None,
    };

    // 1. TilerContext::with_working_mem (16 MiB) propagates to zarr_caches and rejects at prepare (24 MiB > 16 MiB).
    let budget_16m = Arc::new(WorkingMemoryBudget::new(16 * 1024 * 1024));
    let ctx_16m = TilerContext::new(MemoryByteStore::new(), 4 * 1024 * 1024)
        .with_working_mem(Arc::clone(&budget_16m));
    let err_prep = compute_zarr_mask_stats_bands_with_ctx(
        ZarrVarCtx::new(&zstore, &ctx_16m.zarr_caches, &sel_var),
        &req,
        &caps,
        &single,
        None,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_prep, ZarrError::Work(WorkError::TooLarge { .. })),
        "expected TooLarge at prepare via TilerContext::with_working_mem, got {err_prep:?}"
    );
    assert_eq!(budget_16m.snapshot().live_bytes, 0);

    // 2. 40 MiB fits 24 MiB prepare and 12 MiB retained+plane, but NOT 44 MiB with CPU stats ping-pong scratch.
    let budget_40m = Arc::new(WorkingMemoryBudget::new(40 * 1024 * 1024));
    let ctx_40m = TilerContext::new(MemoryByteStore::new(), 4 * 1024 * 1024)
        .with_working_mem(Arc::clone(&budget_40m));
    let err_cpu = compute_zarr_mask_stats_bands_with_ctx(
        ZarrVarCtx::new(&zstore, &ctx_40m.zarr_caches, &sel_var),
        &req,
        &caps,
        &single,
        None,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_cpu, ZarrError::Work(WorkError::TooLarge { .. })),
        "expected TooLarge for CPU weighted-stats scratch reservation, got {err_cpu:?}"
    );
    assert_eq!(budget_40m.snapshot().live_bytes, 0);

    // 3. 64 MiB budget succeeds end-to-end and releases its lease.
    let budget_64m = Arc::new(WorkingMemoryBudget::new(64 * 1024 * 1024));
    let ctx_64m = TilerContext::new(MemoryByteStore::new(), 4 * 1024 * 1024)
        .with_working_mem(Arc::clone(&budget_64m));
    let ok = compute_zarr_mask_stats_bands_with_ctx(
        ZarrVarCtx::new(&zstore, &ctx_64m.zarr_caches, &sel_var),
        &req,
        &caps,
        &single,
        None,
    )
    .await
    .unwrap();
    assert!((ok["b1"]["mean"].as_f64().unwrap() - 7.0).abs() < 1e-4);
    assert_eq!(budget_64m.snapshot().live_bytes, 0);
}

fn build_issue_1879_curvilinear_fixture() -> cogzilla_zarr::MemoryStore {
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;

    let mut lon_bytes = Vec::with_capacity(16 * 8);
    let mut lat_bytes = Vec::with_capacity(16 * 8);
    let mut elev_bytes = Vec::with_capacity(16 * 2);
    for y in 0..4usize {
        for x in 0..4usize {
            let lon = -1.5 + x as f64 + 0.04 * y as f64;
            let lat = 1.5 - y as f64 + 0.03 * x as f64;
            let elev = (1 + 4 * y + x) as u16;
            lon_bytes.extend_from_slice(&lon.to_le_bytes());
            lat_bytes.extend_from_slice(&lat.to_le_bytes());
            elev_bytes.extend_from_slice(&elev.to_le_bytes());
        }
    }
    ZarrFixtureBuilder::v3()
        .array_meta(
            "lon",
            &[4, 4],
            &[4, 4],
            "float64",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({ "standard_name": "longitude", "units": "degrees_east" }),
        )
        .chunk("lon", &[0, 0], lon_bytes)
        .array_meta(
            "lat",
            &[4, 4],
            &[4, 4],
            "float64",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({ "standard_name": "latitude", "units": "degrees_north" }),
        )
        .chunk("lat", &[0, 0], lat_bytes)
        .array_meta(
            "elev",
            &[4, 4],
            &[4, 4],
            "uint16",
            &["y", "x"],
            serde_json::json!(0),
            serde_json::json!({ "coordinates": "lat lon" }),
        )
        .chunk("elev", &[0, 0], elev_bytes)
        .build_memory()
}

#[tokio::test]
async fn curvilinear_zonal_enclosing_partial_and_disjoint_1879() {
    use crate::context::TilerContext;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_zarr::{ZarrHierarchy, resolve_geo, select_variable};

    let store = build_issue_1879_curvilinear_fixture();
    let h = ZarrHierarchy::open(&store).await.unwrap();
    let g = h.group(None).unwrap();
    let caps = ZarrCaps::from_env();
    let sel_var = select_variable(&h, None, Some("elev")).unwrap();
    let geo = resolve_geo(&store, &g, sel_var.meta).await.unwrap();
    assert_eq!(geo.grid_type_label(), "curvilinear");

    let ctx = TilerContext::new(MemoryByteStore::new(), 4 * 1024 * 1024);
    let opts = StatsOptions::default();
    let single = [("b1".to_string(), ZarrBandSelection::Single(Vec::new()))];

    let run_stats = |gj: serde_json::Value, area_weighted: bool, empty_if_outside: bool| {
        let ctx = &ctx;
        let store = &store;
        let sel_var = &sel_var;
        let geo = &geo;
        let opts = &opts;
        let caps = &caps;
        let single = &single;
        async move {
            let (mask, _) = PolygonMask::from_geojson_in_crs(&gj, None).unwrap();
            let req = ZarrMaskStatsRequest {
                gpu_backend: None,
                stats: None,
                geo,
                mask: &mask,
                area_weighted,
                unscale: false,
                nodata: None,
                opts,
                empty_if_outside,
                temporal_gpu: None,
            };
            compute_zarr_mask_stats_bands_with_ctx(
                ZarrVarCtx::new(store, &ctx.zarr_caches, sel_var),
                &req,
                caps,
                single,
                None,
            )
            .await
        }
    };

    // 1. Enclosing polygons (a = 2.5 deg, a = 8.0 deg, and wide [-66.75, 111.25] x [-4, 4]
    // spanning lon=0 without sampling it) all yield valid_pixels=16, mean=8.5, sum=136.
    for (label, poly) in [
        (
            "a=2.5",
            serde_json::json!({
                "type": "Polygon",
                "coordinates": [[[-2.5, -2.5], [2.5, -2.5], [2.5, 2.5], [-2.5, 2.5], [-2.5, -2.5]]]
            }),
        ),
        (
            "a=8.0",
            serde_json::json!({
                "type": "Polygon",
                "coordinates": [[[-8.0, -8.0], [8.0, -8.0], [8.0, 8.0], [-8.0, 8.0], [-8.0, -8.0]]]
            }),
        ),
        (
            "wide_lon_span",
            serde_json::json!({
                "type": "Polygon",
                "coordinates": [[[-66.75, -4.0], [111.25, -4.0], [111.25, 4.0], [-66.75, 4.0], [-66.75, -4.0]]]
            }),
        ),
    ] {
        let st = run_stats(poly.clone(), false, true).await.unwrap();
        let b1 = &st["b1"];
        assert!(
            (b1["valid_pixels"].as_f64().unwrap() - 16.0).abs() < 1e-6,
            "{label}: expected valid_pixels=16, got {}",
            b1["valid_pixels"]
        );
        assert!(
            (b1["count"].as_f64().unwrap() - 16.0).abs() < 1e-6,
            "{label}: expected count=16, got {}",
            b1["count"]
        );
        assert!(
            (b1["sum"].as_f64().unwrap() - 136.0).abs() < 1e-6,
            "{label}: expected sum=136, got {}",
            b1["sum"]
        );
        assert!(
            (b1["mean"].as_f64().unwrap() - 8.5).abs() < 1e-6,
            "{label}: expected mean=8.5, got {}",
            b1["mean"]
        );
        assert!(
            (b1["valid_percent"].as_f64().unwrap() - 100.0).abs() < 1e-4,
            "{label}: expected valid_percent=100, got {}",
            b1["valid_percent"]
        );

        // area_weighted=true must preserve identical pixel count.
        let st_aw = run_stats(poly, true, true).await.unwrap();
        assert!((st_aw["b1"]["count"].as_f64().unwrap() - 16.0).abs() < 1e-6);
    }

    // 2. Partial overlap where ALL 4 query vertices are outside the swath's inversion domain:
    // pixel-space rectangle [-3, 1.25] x [-3, 7] mapped through the fixture's analytic affine map.
    let map_px = |c: f64, r: f64| -> [f64; 2] {
        let u = c - 0.5;
        let v = r - 0.5;
        [-1.5 + u + 0.04 * v, 1.5 - v + 0.03 * u]
    };
    let partial_ring = vec![
        map_px(-3.0, -3.0),
        map_px(1.25, -3.0),
        map_px(1.25, 7.0),
        map_px(-3.0, 7.0),
        map_px(-3.0, -3.0),
    ];
    // Confirm all 4 vertices fail Newton inversion (the exact failure mode from #1879).
    for pt in &partial_ring[..4] {
        assert!(
            geo.lonlat_to_pixel(pt[0], pt[1]).is_none(),
            "expected vertex {pt:?} outside curvilinear inversion domain"
        );
    }
    let partial_gj = serde_json::json!({
        "type": "Polygon",
        "coordinates": [partial_ring]
    });
    let (partial_mask, _) = PolygonMask::from_geojson_in_crs(&partial_gj, None).unwrap();
    let zone = PreparedZarrZone::prepare(sel_var.meta, &sel_var.dims, &geo, &partial_mask, false)
        .unwrap()
        .unwrap();
    assert_eq!((zone.c0, zone.r0, zone.win_w, zone.win_h), (0, 0, 2, 4));
    for row in 0..4 {
        assert!(
            (zone.cov()[row * 2] - 1.0).abs() < 1e-9,
            "row {row} col 0 expected 1.0, got {}",
            zone.cov()[row * 2]
        );
        assert!(
            (zone.cov()[row * 2 + 1] - 0.25).abs() < 1e-9,
            "row {row} col 1 expected 0.25, got {}",
            zone.cov()[row * 2 + 1]
        );
    }
    let st_partial = run_stats(partial_gj, false, true).await.unwrap();
    assert!((st_partial["b1"]["count"].as_f64().unwrap() - 5.0).abs() < 1e-6);
    assert!((st_partial["b1"]["sum"].as_f64().unwrap() - 36.0).abs() < 1e-6);
    assert!((st_partial["b1"]["mean"].as_f64().unwrap() - 7.2).abs() < 1e-6);

    // 3. Disjoint polygon yields 0 valid samples (empty_if_outside=true) and OutOfBounds (false).
    let disjoint_gj = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[50.0, 50.0], [60.0, 50.0], [60.0, 60.0], [50.0, 60.0], [50.0, 50.0]]]
    });
    let st_disjoint = run_stats(disjoint_gj.clone(), false, true).await.unwrap();
    assert_eq!(st_disjoint["b1"]["valid_pixels"].as_f64().unwrap(), 0.0);
    assert!(st_disjoint["b1"]["mean"].is_null());
    let err_disjoint = run_stats(disjoint_gj, false, false).await.unwrap_err();
    assert!(matches!(err_disjoint, ZarrError::OutOfBounds { .. }));
}

fn zonal_meta(width: u32, height: u32) -> (ArrayMeta, ArrangedDims) {
    let meta = ArrayMeta::from_v2_value(
        &serde_json::json!({
            "zarr_format": 2,
            "shape": [height, width],
            "chunks": [height, width],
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
    (meta, dims)
}

fn central_projected_swath(crs: CrsModel) -> ZarrGeo {
    let grid = cogzilla_zarr::CurvilinearGrid2D::new(
        "x",
        "y",
        2,
        2,
        vec![0.0, 40_000.0, 0.0, 40_000.0],
        vec![0.0, 0.0, 40_000.0, 40_000.0],
        false,
    )
    .unwrap();
    test_zarr_geo(
        crs,
        ZarrGrid::Curvilinear2D(grid.into()),
        2,
        2,
        [-20_000.0, -20_000.0, 60_000.0, 60_000.0],
    )
}

#[test]
fn curvilinear_hole_closing_edge_crosses_projection_antipode() {
    use cogzilla_proj::{Ellipsoid, LambertAzimuthalEqualArea};

    let geo = central_projected_swath(cogzilla_proj::CrsModel::new(
        cogzilla_proj::Projection::Laea(LambertAzimuthalEqualArea::new(
            Ellipsoid::WGS84,
            0.0,
            180.0,
            0.0,
            0.0,
        )),
    ));
    // All vertices project. Only the midpoint of the hole's implicit closing edge
    // hits the antipode (0,0). The whole feature is far from the swath at 180°.
    let gj = serde_json::json!({
        "type": "Polygon",
        "coordinates": [
            [[-2,-2],[2,-2],[2,2],[-2,2]],
            [[0,-1],[1,-1],[1,1],[0,1]]
        ],
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&gj, None).unwrap();
    let (meta, dims) = zonal_meta(2, 2);
    assert!(
        PreparedZarrZone::prepare(&meta, &dims, &geo, &mask, true)
            .unwrap()
            .is_none()
    );
}

#[test]
fn curvilinear_wide_ring_covers_dateline_swath() {
    let xs = (0..22).map(|i| 179.5 + (i % 11) as f64).collect();
    let ys = (0..22).map(|i| if i < 11 { -0.5 } else { 0.5 }).collect();
    let grid = cogzilla_zarr::CurvilinearGrid2D::new("lon", "lat", 11, 2, xs, ys, true).unwrap();
    let geo = test_zarr_geo(
        CrsModel::WGS84,
        ZarrGrid::Curvilinear2D(grid.into()),
        11,
        2,
        [179.0, -1.0, 190.0, 1.0],
    );
    let gj = serde_json::json!({
        "type": "Polygon", "coordinates": [[[-176,-2],[176,-2],[176,2],[-176,2]]],
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&gj, None).unwrap();
    let (meta, dims) = zonal_meta(11, 2);
    let zone = PreparedZarrZone::prepare(&meta, &dims, &geo, &mask, false)
        .unwrap()
        .unwrap();
    assert_eq!((zone.c0, zone.r0, zone.win_w, zone.win_h), (5, 0, 6, 2));
    assert!(zone.cov().iter().all(|&v| (v - 1.0).abs() < 1e-12));
}

#[test]
fn curvilinear_geostationary_union_across_projection_horizon() {
    use cogzilla_proj::{Ellipsoid, Geostationary, SweepAxis};

    let crs = cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::Geostationary(
        Geostationary::new(Ellipsoid::WGS84, 35_785_831.0, 0.0, SweepAxis::X, 0.0, 0.0),
    ));
    let geo = central_projected_swath(crs);
    let (meta, dims) = zonal_meta(2, 2);
    let west = [[-2, -2], [0, -2], [0, 2], [-2, 2]];
    let east = [[0, -2], [100, -2], [100, 2], [0, 2]];
    // Cell (0,0) straddles the central meridian. Each part covers one half.
    for (parts, expected) in [
        (vec![vec![west]], 0.5),
        (vec![vec![east]], 0.5),
        (vec![vec![west], vec![east]], 1.0),
        (vec![vec![east], vec![west]], 1.0),
    ] {
        let gj = serde_json::json!({ "type": "MultiPolygon", "coordinates": parts });
        let (mask, _) = PolygonMask::from_geojson_in_crs(&gj, None).unwrap();
        let zone = PreparedZarrZone::prepare(&meta, &dims, &geo, &mask, false)
            .unwrap()
            .unwrap();
        assert_eq!((zone.c0, zone.r0), (0, 0));
        assert!(
            (zone.cov()[0] - expected).abs() < 1e-10,
            "coverage {}",
            zone.cov()[0]
        );
    }
}

#[test]
fn curvilinear_zonal_holes_multipart_union_and_mixed_geometry_1879() {
    use cogzilla_zarr::CurvilinearGrid2D;
    use std::sync::Arc;

    // 4x4 curvilinear grid in 0..360 domain straddling 359.5..362.5 (i.e. -0.5..2.5 deg)
    let mut xs = Vec::with_capacity(16);
    let mut ys = Vec::with_capacity(16);
    for r in 0..4usize {
        for c in 0..4usize {
            xs.push(359.5 + c as f64);
            ys.push(1.5 - r as f64);
        }
    }
    let curv = Arc::new(CurvilinearGrid2D::new("x", "y", 4, 4, xs, ys, true).unwrap());
    let geo = test_zarr_geo(
        CrsModel::WGS84,
        ZarrGrid::Curvilinear2D(curv),
        4,
        4,
        [359.0, -2.0, 363.0, 2.0],
    );
    let (meta, dims) = zonal_meta(4, 4);

    // 1. Hole enclosing the entire swath -> empty (Ok(None) / OutOfBounds).
    let holed_all = serde_json::json!({
        "type": "Polygon",
        "coordinates": [
            [[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0], [-10.0, -10.0]],
            [[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0], [-5.0, -5.0]]
        ]
    });
    let (mask_holed, _) = PolygonMask::from_geojson_in_crs(&holed_all, None).unwrap();
    assert!(
        PreparedZarrZone::prepare(&meta, &dims, &geo, &mask_holed, true)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        PreparedZarrZone::prepare(&meta, &dims, &geo, &mask_holed, false),
        Err(ZarrError::OutOfBounds { .. })
    ));

    // 2. Duplicate overlapping quarter-cell parts on cell (0,0) ([-1.0, 0.0] x [1.0, 2.0]):
    // true union must be 0.25, not 0.5.
    let q = [
        [-1.0, 1.5],
        [-0.5, 1.5],
        [-0.5, 2.0],
        [-1.0, 2.0],
        [-1.0, 1.5],
    ];
    let dup_mp = serde_json::json!({
        "type": "MultiPolygon",
        "coordinates": [[q], [q]]
    });
    let (mask_dup, _) = PolygonMask::from_geojson_in_crs(&dup_mp, None).unwrap();
    let z_dup = PreparedZarrZone::prepare(&meta, &dims, &geo, &mask_dup, false)
        .unwrap()
        .unwrap();
    assert_eq!((z_dup.c0, z_dup.r0, z_dup.win_w, z_dup.win_h), (0, 0, 1, 1));
    assert!(
        (z_dup.cov()[0] - 0.25).abs() < 1e-9,
        "expected union 0.25, got {}",
        z_dup.cov()[0]
    );

    // 3. Exterior covering cell (1,0) ([0, 1] x [1, 2]) with a 0.5x0.5 hole AND an island
    // covering 0.25x0.25 inside that hole -> 1.0 - 0.25 + 0.0625 = 0.8125.
    let island_mp = serde_json::json!({
        "type": "MultiPolygon",
        "coordinates": [
            [
                [[0.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0], [0.0, 1.0]],
                [[0.25, 1.25], [0.75, 1.25], [0.75, 1.75], [0.25, 1.75], [0.25, 1.25]]
            ],
            [
                [[0.375, 1.375], [0.625, 1.375], [0.625, 1.625], [0.375, 1.625], [0.375, 1.375]]
            ]
        ]
    });
    let (mask_island, _) = PolygonMask::from_geojson_in_crs(&island_mp, None).unwrap();
    let z_island = PreparedZarrZone::prepare(&meta, &dims, &geo, &mask_island, false)
        .unwrap()
        .unwrap();
    assert_eq!(
        (z_island.c0, z_island.r0, z_island.win_w, z_island.win_h),
        (1, 0, 1, 1)
    );
    assert!(
        (z_island.cov()[0] - 0.8125).abs() < 1e-9,
        "expected 0.8125, got {}",
        z_island.cov()[0]
    );

    // 4. Crossing sloped edges in x-slab union on cell (1,0) ([0, 1] x [1, 2]):
    // two triangles of area 0.5 intersecting in a triangle of area 0.25 -> exact union 0.75.
    let sloped_mp = serde_json::json!({
        "type": "MultiPolygon",
        "coordinates": [
            [[[0.0, 1.0], [1.0, 1.0], [0.0, 2.0], [0.0, 1.0]]],
            [[[0.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 1.0]]]
        ]
    });
    let (mask_sloped, _) = PolygonMask::from_geojson_in_crs(&sloped_mp, None).unwrap();
    let z_sloped = PreparedZarrZone::prepare(&meta, &dims, &geo, &mask_sloped, false)
        .unwrap()
        .unwrap();
    assert_eq!(
        (z_sloped.c0, z_sloped.r0, z_sloped.win_w, z_sloped.win_h),
        (1, 0, 1, 1)
    );
    assert!(
        (z_sloped.cov()[0] - 0.75).abs() < 1e-9,
        "expected sloped union 0.75, got {}",
        z_sloped.cov()[0]
    );

    // 5. Disjoint polygon + two repeated in-bounds points preserves pure-point count (2.0).
    let mixed_gc = serde_json::json!({
        "type": "GeometryCollection",
        "geometries": [
            {
                "type": "Polygon",
                "coordinates": [[[50.0, 50.0], [55.0, 50.0], [55.0, 55.0], [50.0, 55.0], [50.0, 50.0]]]
            },
            {
                "type": "Point",
                "coordinates": [0.5, 1.5]
            },
            {
                "type": "Point",
                "coordinates": [0.5, 1.5]
            }
        ]
    });
    let (mask_mixed, _) = PolygonMask::from_geojson_in_crs(&mixed_gc, None).unwrap();
    let z_mixed = PreparedZarrZone::prepare(&meta, &dims, &geo, &mask_mixed, false)
        .unwrap()
        .unwrap();
    assert_eq!(
        (z_mixed.c0, z_mixed.r0, z_mixed.win_w, z_mixed.win_h),
        (1, 0, 1, 1)
    );
    assert!((z_mixed.cov()[0] - 2.0).abs() < 1e-9);
    assert!(matches!(z_mixed.geom, ZarrZoneGeom::Point));
}

#[test]
fn zarr_mask_default_cap_and_native_override() {
    let geo = test_zarr_geo(
        CrsModel::WGS84,
        ZarrGrid::Regular(Affine2D {
            a: 0.01,
            b: 0.,
            c: 0.,
            d: 0.,
            e: -0.01,
            f: 10.24,
        }),
        2048,
        1024,
        [0., 0., 20.48, 10.24],
    );
    let polygon = serde_json::json!({"type":"Polygon","coordinates":[[[0,0],[20.48,0],[20.48,10.24],[0,10.24],[0,0]]]});
    let (mask, _) = PolygonMask::from_geojson_in_crs(&polygon, None).unwrap();
    let mut opts = StatsOptions::default();
    apply_mask_max_size(&geo, &mask, &mut opts, Some(0));
    assert_eq!((opts.width, opts.height), (None, None));
    apply_mask_max_size(&geo, &mask, &mut opts, None);
    assert_eq!((opts.width, opts.height), (None, None));
    apply_mask_max_size(&geo, &mask, &mut opts, Some(1024));
    assert_eq!((opts.width, opts.height), (Some(1024), Some(512)));
}
