use super::*;
use cogzilla_codec::{BandData, BlockStats, DecodedBand};
use cogzilla_zonal::PolygonMaskCrsExt;

fn make_f64_tile(width: u32, height: u32, values: &[f64]) -> Arc<DecodedTile> {
    Arc::new(DecodedTile {
        bands: vec![DecodedBand {
            width,
            height,
            data: BandData::F64(values.to_vec().into_boxed_slice()),
            stats: BlockStats {
                all_nodata: false,
                no_nodata: false,
                min: 0.0,
                max: 0.0,
            },
        }],
    })
}

#[test]
fn stitch_tiles_f64_and_stats_preserve_wide_precision_and_nodata_1157() {
    let win = TileWindow {
        c0: 0,
        c1: 3,
        r0: 0,
        r1: 2,
        win_w: 3,
        n_px: 6,
        tw: 3,
        th: 2,
        tx0: 0,
        ty0: 0,
        blocks_x: 1,
        blocks_y: 1,
    };
    let full_ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(3, 2)
        .sample_type(cogzilla_raster::SampleType::Float64)
        .pixel_to_crs(Affine2D::from_gdal([0.0, 1.0, 0.0, 2.0, 0.0, -1.0]))
        .offsets_and_counts(Vec::new(), Vec::new())
        .build();
    let full_json = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [3.0, 0.0], [3.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
    });
    let (full_pm, _) = PolygonMask::from_geojson_in_crs(&full_json, None).unwrap();
    let full_proj =
        project_mask_to_grid(&full_pm, &CrsModel::WGS84, &grid_desc(&full_ifd), true).unwrap();
    let geom = ExactGeomContext::build(&full_proj, &CrsModel::WGS84, &full_ifd.pixel_to_crs, None)
        .unwrap();
    let opts = StatsOptions {
        area_weighted: false,
        ..StatsOptions::default()
    };

    // 1. uint32 samples with nodata 16_777_216 (16_777_217 collides with 16_777_216 in f32).
    let u32_vals = [
        16_777_217.0,
        16_777_216.0,
        16_777_219.0,
        0.0,
        17.0,
        2_147_483_651.0,
    ];
    let tiles = vec![Some(make_f64_tile(3, 2, &u32_vals))];
    let stitched = win
        .stitch_tiles_f64(
            &Default::default(),
            &tiles,
            StitchTileSpec {
                band_in_tile: 0,
                tile_w: 3,
                tile_h: 2,
                eff_nodata: Some(16_777_216.0),
                scale_off: None,
            },
        )
        .unwrap();
    let stats = geom.stats_for_plane_f64(&stitched, "b1", &opts).unwrap();
    assert_eq!(stats["count"].as_f64(), Some(5.0));
    assert_eq!(stats["masked_pixels"].as_f64(), Some(1.0));
    assert_eq!(stats["min"].as_f64(), Some(0.0));
    assert_eq!(stats["max"].as_f64(), Some(2_147_483_651.0));
    assert_eq!(stats["sum"].as_f64(), Some(2_181_038_104.0));

    // 2. int32 max 2_147_483_627 must not round up to 2_147_483_648.
    let i32_vals = [
        -100.0,
        0.0,
        16_777_217.0,
        16_777_219.0,
        42.0,
        2_147_483_627.0,
    ];
    let tiles_i32 = vec![Some(make_f64_tile(3, 2, &i32_vals))];
    let stitched_i32 = win
        .stitch_tiles_f64(
            &Default::default(),
            &tiles_i32,
            StitchTileSpec {
                band_in_tile: 0,
                tile_w: 3,
                tile_h: 2,
                eff_nodata: None,
                scale_off: None,
            },
        )
        .unwrap();
    let stats_i32 = geom
        .stats_for_plane_f64(&stitched_i32, "b1", &opts)
        .unwrap();
    assert_eq!(stats_i32["count"].as_f64(), Some(6.0));
    assert_eq!(stats_i32["masked_pixels"].as_f64(), Some(0.0));
    assert_eq!(stats_i32["min"].as_f64(), Some(-100.0));
    assert_eq!(stats_i32["max"].as_f64(), Some(2_147_483_627.0));
    assert_eq!(stats_i32["sum"].as_f64(), Some(2_181_038_005.0));

    // 3. float64 sub-f32 differences must be preserved.
    let f64_vals = [
        1_000_000.000_1,
        1_000_000.000_2,
        1_000_000.000_3,
        1_000_000.000_4,
        1_000_000.000_5,
        1_000_000.000_6,
    ];
    let tiles_f64 = vec![Some(make_f64_tile(3, 2, &f64_vals))];
    let stitched_f64 = win
        .stitch_tiles_f64(
            &Default::default(),
            &tiles_f64,
            StitchTileSpec {
                band_in_tile: 0,
                tile_w: 3,
                tile_h: 2,
                eff_nodata: None,
                scale_off: None,
            },
        )
        .unwrap();
    let stats_f64 = geom
        .stats_for_plane_f64(&stitched_f64, "b1", &opts)
        .unwrap();
    assert_eq!(stats_f64["count"].as_f64(), Some(6.0));
    assert_eq!(stats_f64["masked_pixels"].as_f64(), Some(0.0));
    assert_eq!(stats_f64["min"].as_f64(), Some(1_000_000.000_1));
    assert_eq!(stats_f64["max"].as_f64(), Some(1_000_000.000_6));
    assert!((stats_f64["sum"].as_f64().unwrap() - 6_000_000.002_1).abs() < 1e-9);
}

#[test]
fn gcp_full_cell_area_weights_follow_quadratic_longitude() {
    let mut ties = Vec::new();
    for r in [0.0, 1.0, 2.0] {
        for c in [0.0, 1.0, 2.0] {
            ties.extend([c, r, 0.0, c + c * c, r, 0.0]);
        }
    }
    let fit = cogzilla_raster::fit_gcps(&ties, false).unwrap();
    let gcp_affine = *fit.affine();
    let gcp_poly = fit
        .poly()
        .expect("quadratic GCPs must produce a GcpPoly")
        .clone();
    let mut ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(2, 1)
        .sample_type(cogzilla_raster::SampleType::Float32)
        .pixel_to_crs(gcp_affine)
        .offsets_and_counts(Vec::new(), Vec::new())
        .build();
    ifd.gcp_poly = Some(Box::new(gcp_poly));
    let poly_json = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [6.0, 0.0], [6.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
    });
    let (pm, _) = PolygonMask::from_geojson_in_crs(&poly_json, None).unwrap();
    let grid = project_mask_to_grid(&pm, &CrsModel::WGS84, &grid_desc(&ifd), true).unwrap();
    let ctx = ExactGeomContext::build(
        &grid,
        &CrsModel::WGS84,
        &ifd.pixel_to_crs,
        ifd.gcp_poly.as_deref(),
    )
    .unwrap();
    assert_eq!(ctx.cov(), [1.0, 1.0]);
    let stats = ctx
        .stats_for_plane(&[0.0, 30.0], "b1", &StatsOptions::default())
        .unwrap();
    assert!((stats["mean"].as_f64().unwrap() - 20.0).abs() < 1e-10);
}

#[test]
fn gcp_nonlinear_warp_line_measurement_uses_gcp_poly_not_affine() {
    // Construct a 100x100 UTM (EPSG:32610) IFD with a quadratic nonlinear GCP warp:
    //   x(col, row) = 500_000 + 10*col + 0.05*col^2
    //   y(col, row) = 4_200_000 - 10*row
    // Along row = 50 from col = 0 to col = 20:
    //   True GCP x goes from 500_000 to 500_220 (220 m).
    //   Best-fit affine over [0..100] has slope dx/dcol = 15 m/px, so affine over [0..20]
    //   would overestimate ~300 m instead of ~220 m!
    let mut tiepoints = Vec::new();
    for r in [0.0, 25.0, 50.0, 75.0, 100.0] {
        for c in [0.0, 25.0, 50.0, 75.0, 100.0] {
            let x = 500_000.0 + 10.0 * c + 0.05 * c * c;
            let y = 4_200_000.0 - 10.0 * r;
            tiepoints.extend_from_slice(&[c, r, 0.0, x, y, 0.0]);
        }
    }
    let fit = cogzilla_raster::fit_gcps(&tiepoints, false).expect("fit nonlinear GCPs");
    let gcp_affine = *fit.affine();
    let gcp_poly = fit
        .poly()
        .expect("quadratic GCPs must produce a GcpPoly")
        .clone();

    let crs = CrsModel::from_epsg(32610).unwrap();
    // Interior segment along row = 50 from col = 10 (x = 500_105) to col = 30 (x = 500_345):
    // True GCP length = 240 m, whereas best-fit affine over [0..100] has slope 15 m/px (~300 m).
    let (lon0, lat0) = crs.to_lonlat_deg_raw(500_105.0, 4_199_500.0);
    let (lon1, lat1) = crs.to_lonlat_deg_raw(500_345.0, 4_199_500.0);
    let line_json = serde_json::json!({
        "type": "LineString",
        "coordinates": [[lon0, lat0], [lon1, lat1]]
    });
    let (pm, _) = PolygonMask::from_geojson_in_crs(&line_json, None).unwrap();

    let mut ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(100, 100)
        .sample_type(cogzilla_raster::SampleType::Float32)
        .pixel_to_crs(gcp_affine)
        .offsets_and_counts(Vec::new(), Vec::new())
        .build();
    ifd.gcp_poly = Some(Box::new(gcp_poly));

    let proj = project_mask_to_grid(&pm, &crs, &grid_desc(&ifd), false).unwrap();
    let geom_gcp = ExactGeomContext::build(&proj, &crs, &ifd.pixel_to_crs, ifd.gcp_poly.as_deref())
        .expect("build with GCP poly");
    let geom_aff = ExactGeomContext::build(&proj, &crs, &ifd.pixel_to_crs, None)
        .expect("build with affine only");

    let pixels = vec![1.0_f32; geom_gcp.cov().len()];
    let opts = StatsOptions::default();
    let st_gcp = geom_gcp.stats_for_plane(&pixels, "b1", &opts).unwrap();
    let st_aff = geom_aff.stats_for_plane(&pixels, "b1", &opts).unwrap();

    let len_gcp = st_gcp["length"].as_f64().unwrap();
    let len_aff = st_aff["length"].as_f64().unwrap();
    assert!(
        (len_gcp - 240.0).abs() < 3.0,
        "GCP-warped line length expected ~240 m, got {len_gcp} m"
    );
    assert!(
        (len_aff - len_gcp).abs() > 40.0,
        "affine approximation ({len_aff} m) should differ markedly from GCP warp ({len_gcp} m)"
    );
}

#[test]
fn zonal_working_bytes_sizes_pinned_tiles_by_native_sample_width_1759() {
    let make_ifd = |sample_type: cogzilla_raster::SampleType| {
        cogzilla_tiff::fixture::IfdMetaBuilder::new(8192, 8192)
            .tile_size(512, 512)
            .sample_type(sample_type)
            .bands(3)
            .pixel_to_crs(Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, -1.0]))
            .offsets_and_counts(Vec::new(), Vec::new())
            .build()
    };
    let win = TileWindow {
        c0: 0,
        c1: 1024,
        r0: 0,
        r1: 1024,
        win_w: 1024,
        n_px: 1024 * 1024,
        tw: 512,
        th: 512,
        tx0: 0,
        ty0: 0,
        blocks_x: 2,
        blocks_y: 2,
    };
    let est_u8 = estimate_native_zonal_working_bytes(
        &make_ifd(cogzilla_raster::SampleType::Uint8),
        &win,
        1,
        3,
        true,
        false,
        false,
    )
    .unwrap();
    let est_u16 = estimate_native_zonal_working_bytes(
        &make_ifd(cogzilla_raster::SampleType::Uint16),
        &win,
        1,
        3,
        true,
        false,
        false,
    )
    .unwrap();
    let est_f32 = estimate_native_zonal_working_bytes(
        &make_ifd(cogzilla_raster::SampleType::Float32),
        &win,
        1,
        3,
        true,
        false,
        false,
    )
    .unwrap();
    let est_weighted = estimate_native_zonal_working_bytes(
        &make_ifd(cogzilla_raster::SampleType::Uint8),
        &win,
        1,
        3,
        true,
        false,
        true,
    )
    .unwrap();
    // 4 tiles × 512² × 3 bands: u8 = 3 MiB, u16 = 6 MiB, f32 = 12 MiB
    // + 1 stitched f32 plane (4 MiB) + eval peak (48 MiB unweighted / 64 MiB area-weighted).
    let mib = 1024 * 1024;
    assert_eq!(est_u8, 55 * mib);
    assert_eq!(est_u16, 58 * mib);
    assert_eq!(est_f32, 64 * mib);
    assert_eq!(est_weighted, 71 * mib);
}
