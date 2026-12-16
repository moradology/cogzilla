use super::*;
use cogzilla_zonal::PolygonMaskCrsExt;

#[test]
fn zarr_open_opts_defaults_and_pinned() {
    let def = ZarrOpenOpts::default();
    assert!(!def.decode_times);
    assert!(!def.require_pinned);
    assert!(def.sel.is_empty());
    assert!(def.bidx_0based.is_none());
    assert!(def.temporal_op.is_none());
    assert!(!def.default_multiscale);
    assert!(def.caps.is_none());

    let pinned = ZarrOpenOpts::default_pinned();
    assert!(pinned.decode_times);
    assert!(pinned.require_pinned);
    assert!(pinned.sel.is_empty());
}

#[test]
fn temporal_raster_cube_dimension_accessors() {
    let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 6, 5).expect("geobox");
    let cube = TemporalRasterCube {
        geobox,
        time_dimension: "time".into(),
        times: vec![
            json!("2024-01-01"),
            json!("2024-01-02"),
            json!("2024-01-03"),
        ],
        channels: 1,
        data: RasterPlanes::F32(cogzilla_codec::AlignedF32Slab::filled(3 * 6 * 5, 0.0)),
        mask: RasterMask::AllValid,
        band_meta: vec![],
    };
    assert_eq!(cube.time_steps(), 3);
    assert_eq!(cube.width(), 6);
    assert_eq!(cube.height(), 5);
}

#[cfg(not(target_arch = "wasm32"))]
mod async_tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ResampleMode;
    #[cfg(feature = "zonal")]
    use cogzilla_zonal::StatCount;

    fn f32_le(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn insert_fixture(
        mem: &MemoryByteStore,
        base: &str,
        builder: cogzilla_zarr::fixture::ZarrFixtureBuilder,
    ) {
        for (k, v) in builder.build_files() {
            mem.insert(format!("{base}/{k}"), v);
        }
    }

    fn insert_2d_multi_var_store(mem: &MemoryByteStore, base: &str) {
        let grid: Vec<f32> = (0..16).map(|i| 10.0 + (i as f32) * 10.0).collect();
        let b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
            .array_meta(
                "temp",
                &[4, 4],
                &[4, 4],
                "<f4",
                &["y", "x"],
                json!("NaN"),
                json!({"valid_min": 0.0, "valid_max": 200.0}),
            )
            .chunk("temp", &[0, 0], f32_le(&grid))
            .array_meta(
                "scaled",
                &[4, 4],
                &[4, 4],
                "<f4",
                &["y", "x"],
                json!(null),
                json!({"scale_factor": 0.5, "add_offset": 100.0}),
            )
            .chunk("scaled", &[0, 0], f32_le(&grid));
        insert_fixture(mem, base, b);
    }

    fn insert_3d_single_var_store(mem: &MemoryByteStore, base: &str) {
        let mut vals = Vec::with_capacity(48);
        for t in 0..3 {
            vals.extend(std::iter::repeat_n(100.0 * (t as f32 + 1.0), 16));
        }
        let b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .coord_f64(
                "time",
                &[0.0, 1.0, 2.0],
                json!({"units": "days since 2024-01-01"}),
            )
            .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
            .array_meta(
                "temp",
                &[3, 4, 4],
                &[3, 4, 4],
                "<f4",
                &["time", "y", "x"],
                json!("NaN"),
                json!({}),
            )
            .chunk("temp", &[0, 0, 0], f32_le(&vals));
        insert_fixture(mem, base, b);
    }

    #[tokio::test]
    async fn open_zarr_asset_variable_selection_pinning_and_metadata() {
        let mem = MemoryByteStore::new();
        insert_2d_multi_var_store(&mem, "mem://multi.zarr");
        insert_3d_single_var_store(&mem, "mem://cube3d.zarr");
        let caches = Arc::new(ZarrCaches::new());

        // Disambiguate multi-variable store via cube_vars_hint.
        let hints = vec!["temp".to_string(), "unrelated".to_string()];
        let asset = open_zarr_asset(
            &mem,
            &caches,
            "mem://multi.zarr",
            &ZarrAssetOpenOpts {
                cube_vars_hint: Some(&hints),
                require_pinned: true,
                ..ZarrAssetOpenOpts::default()
            },
        )
        .await
        .expect("open via cube_vars_hint");
        assert_eq!(asset.variable, "temp");
        assert!(format!("{asset:?}").contains("temp"));

        let ds_info = asset.dataset_info();
        assert_eq!(
            (ds_info.width, ds_info.height, ds_info.band_count),
            (4, 4, 1)
        );
        assert_eq!(ds_info.bounds_wgs84, [0.0, 0.0, 4.0, 4.0]);
        assert_eq!(ds_info.band_descriptions, vec!["temp"]);

        let sv = asset.selected_variable();
        assert_eq!(sv.name, "temp");
        assert_eq!(sv.valid_min, Some(0.0));
        assert_eq!(sv.valid_max, Some(200.0));

        let info_val = build_zarr_asset_info_value(&asset);
        assert_eq!(info_val["driver"], "Zarr");
        assert_eq!(info_val["variable"], "temp");
        assert_eq!(info_val["width"], 4);
        assert_eq!(info_val["height"], 4);
        assert_eq!(info_val["nodata_type"], "Nodata");
        assert_eq!(info_val["nodata_value"], "nan");
        assert_eq!(info_val["valid_min"], 0.0);
        assert_eq!(info_val["valid_max"], 200.0);

        // Auto-select single variable in 3D store and pin via sel + decode_times.
        let sel_time = vec!["time=2024-01-03".to_string()];
        let a3d = open_zarr_asset(
            &mem,
            &caches,
            "mem://cube3d.zarr",
            &ZarrAssetOpenOpts {
                sel: &sel_time,
                decode_times: true,
                require_pinned: true,
                ..ZarrAssetOpenOpts::default()
            },
        )
        .await
        .expect("open 3d pinned by sel");
        assert_eq!(a3d.pinned, vec![(0, 2)]);
        let pt = query_zarr_point_value(&a3d, 0.5, 3.5, 0.5, 3.5, true, None)
            .await
            .expect("point on t=2");
        assert_eq!(pt.values, vec![Some(300.0)]);

        // Pin via bidx_0based when sel is empty.
        let a3d_bidx = open_zarr_asset(
            &mem,
            &caches,
            "mem://cube3d.zarr",
            &ZarrAssetOpenOpts {
                bidx_0based: Some(1),
                require_pinned: true,
                ..ZarrAssetOpenOpts::default()
            },
        )
        .await
        .expect("open 3d pinned by bidx");
        assert_eq!(a3d_bidx.pinned, vec![(0, 1)]);

        // require_pinned: false leaves pinned empty.
        let a3d_unpinned = open_zarr_asset(
            &mem,
            &caches,
            "mem://cube3d.zarr",
            &ZarrAssetOpenOpts {
                require_pinned: false,
                ..ZarrAssetOpenOpts::default()
            },
        )
        .await
        .expect("open 3d unpinned");
        assert!(a3d_unpinned.pinned.is_empty());
    }

    #[tokio::test]
    async fn zoom_range_bbox_coverage_footprint_plane_and_point_queries() {
        let mem = MemoryByteStore::new();
        insert_2d_multi_var_store(&mem, "mem://multi.zarr");
        let caches = Arc::new(ZarrCaches::new());

        let temp = open_zarr_asset(
            &mem,
            &caches,
            "mem://multi.zarr",
            &ZarrAssetOpenOpts {
                variable_hint: Some("temp"),
                require_pinned: true,
                ..ZarrAssetOpenOpts::default()
            },
        )
        .await
        .expect("open temp");

        // Zoom range and bbox coverage.
        let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").expect("WebMercatorQuad");
        let (minz, maxz) = zarr_zoom_range(tms, &temp);
        assert!(minz <= maxz);
        assert!(zarr_asset_covers_bbox(
            &temp,
            &CrsModel::WGS84,
            [1.0, 1.0, 2.0, 2.0]
        ));
        assert!(!zarr_asset_covers_bbox(
            &temp,
            &CrsModel::WGS84,
            [50.0, 50.0, 60.0, 60.0]
        ));

        // Footprint checks inside and outside bounds.
        let fp_in =
            sample_zarr_footprint(&temp, [0.0, 0.0, 4.0, 4.0], &CrsModel::WGS84, 4, 4, None);
        assert_eq!(fp_in.len(), 16);
        assert!(fp_in.iter().all(|&v| v));

        let fp_out = sample_zarr_footprint(
            &temp,
            [50.0, 50.0, 54.0, 54.0],
            &CrsModel::WGS84,
            2,
            2,
            None,
        );
        assert_eq!(fp_out, vec![false; 4]);

        // sample_zarr_plane in-bounds, out-of-bounds, and with nodata_override.
        let plane = sample_zarr_plane(
            &temp,
            [0.0, 0.0, 4.0, 4.0],
            &CrsModel::WGS84,
            4,
            4,
            None,
            ResampleMode::Nearest,
            None,
            true,
            false,
        )
        .await
        .expect("sample plane");
        assert!((plane[0] - 10.0).abs() < 1e-3);
        assert!((plane[15] - 160.0).abs() < 1e-3);

        let plane_oob = sample_zarr_plane(
            &temp,
            [50.0, 50.0, 54.0, 54.0],
            &CrsModel::WGS84,
            2,
            2,
            None,
            ResampleMode::Nearest,
            None,
            true,
            false,
        )
        .await
        .expect("sample oob");
        assert!(plane_oob.iter().all(|v| v.is_nan()));

        let plane_nd = sample_zarr_plane(
            &temp,
            [0.0, 0.0, 4.0, 4.0],
            &CrsModel::WGS84,
            4,
            4,
            None,
            ResampleMode::Nearest,
            Some(10.0),
            true,
            false,
        )
        .await
        .expect("sample nodata_override");
        assert!(plane_nd[0].is_nan());
        assert!((plane_nd[1] - 20.0).abs() < 1e-3);

        // Point query: valid, nodata_override -> None, out-of-bounds -> NotFound, invalid lon -> NotFound.
        let pt = query_zarr_point_value(&temp, 0.5, 3.5, 0.5, 3.5, true, None)
            .await
            .expect("point");
        assert_eq!(pt.coordinates, [0.5, 3.5]);
        assert_eq!(pt.band_names, vec!["b1"]);
        assert!((pt.values[0].unwrap() - 10.0).abs() < 1e-3);

        let pt_nd = query_zarr_point_value(&temp, 0.5, 3.5, 0.5, 3.5, true, Some(10.0))
            .await
            .expect("point nodata");
        assert_eq!(pt_nd.values, vec![None]);

        assert!(matches!(
            query_zarr_point_value(&temp, 50.0, 50.0, 50.0, 50.0, true, None).await,
            Err(TilerError::OutOfBounds(_))
        ));
        assert!(matches!(
            query_zarr_point_value(&temp, f64::NAN, 0.0, f64::NAN, 0.0, true, None).await,
            Err(TilerError::OutOfBounds(_))
        ));

        // Scaled array: unscale=true applies 0.5*v + 100.0 (f64 path); unscale=false returns raw.
        let scaled = open_zarr_asset(
            &mem,
            &caches,
            "mem://multi.zarr",
            &ZarrAssetOpenOpts {
                variable_hint: Some("scaled"),
                require_pinned: true,
                ..ZarrAssetOpenOpts::default()
            },
        )
        .await
        .expect("open scaled");
        let info_scaled = build_zarr_asset_info_value(&scaled);
        assert_eq!(info_scaled["nodata_type"], "None");
        assert!(info_scaled["nodata_value"].is_null());

        let pt_unscaled = query_zarr_point_value(&scaled, 0.5, 3.5, 0.5, 3.5, true, None)
            .await
            .expect("scaled point");
        assert!((pt_unscaled.values[0].unwrap() - 105.0).abs() < 1e-6);

        let pt_raw = query_zarr_point_value(&scaled, 0.5, 3.5, 0.5, 3.5, false, None)
            .await
            .expect("raw point");
        assert!((pt_raw.values[0].unwrap() - 10.0).abs() < 1e-6);
    }

    #[cfg(feature = "zonal")]
    #[tokio::test]
    async fn compute_zarr_asset_stats_full_downsampled_scaled_typed_and_polygon() {
        let mem = MemoryByteStore::new();
        insert_2d_multi_var_store(&mem, "mem://stats.zarr");
        let caches = Arc::new(ZarrCaches::new());

        let temp = open_zarr_asset(
            &mem,
            &caches,
            "mem://stats.zarr",
            &ZarrAssetOpenOpts {
                variable_hint: Some("temp"),
                require_pinned: true,
                ..ZarrAssetOpenOpts::default()
            },
        )
        .await
        .expect("open temp");

        // Full-res f32 stats.
        let st_full = compute_zarr_asset_stats_json(
            None,
            None,
            &temp,
            0,
            true,
            None,
            &StatsOptions::default(),
        )
        .await
        .expect("full stats");
        assert!((st_full["b1"]["mean"].as_f64().unwrap() - 85.0).abs() < 1e-3);
        assert_eq!(st_full["b1"]["valid_pixels"], 16);

        // Downsampled f32 stats (max_size = 2 on 4x4 grid).
        let st_ds = compute_zarr_asset_stats_json(
            None,
            None,
            &temp,
            2,
            true,
            None,
            &StatsOptions::default(),
        )
        .await
        .expect("downsampled stats");
        assert_eq!(st_ds["b1"]["valid_pixels"], 4);

        // Typed DatasetStatistics.
        let typed = compute_zarr_asset_stats_typed(None, None, &temp, &DatasetStatsOpts::default())
            .await
            .expect("typed stats");
        let b1 = typed.bands.get("b1").expect("b1");
        assert!(matches!(b1.valid_pixels, StatCount::Int(16)));
        assert!((b1.mean.unwrap() - 85.0).abs() < 1e-3);

        // Scaled array exercises the f64 path (both full-res and downsampled).
        let scaled = open_zarr_asset(
            &mem,
            &caches,
            "mem://stats.zarr",
            &ZarrAssetOpenOpts {
                variable_hint: Some("scaled"),
                require_pinned: true,
                ..ZarrAssetOpenOpts::default()
            },
        )
        .await
        .expect("open scaled");
        let st_scaled = compute_zarr_asset_stats_json(
            None,
            None,
            &scaled,
            0,
            true,
            None,
            &StatsOptions::default(),
        )
        .await
        .expect("scaled full stats");
        // 0.5 * 85.0 + 100.0 = 142.5
        assert!((st_scaled["b1"]["mean"].as_f64().unwrap() - 142.5).abs() < 1e-6);

        let st_scaled_ds = compute_zarr_asset_stats_json(
            None,
            None,
            &scaled,
            2,
            true,
            None,
            &StatsOptions::default(),
        )
        .await
        .expect("scaled downsampled stats");
        assert_eq!(st_scaled_ds["b1"]["valid_pixels"], 4);

        // Polygon zonal stats over bottom-left quadrant [0, 0, 2, 2]:
        // rows 2,3 and cols 0,1 -> indices 8,9,12,13 -> values 90, 100, 130, 140 -> mean 115.0.
        let poly = json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
        });
        let (mask, _) = PolygonMask::from_geojson_in_crs(&poly, None).expect("mask");
        let zstats = compute_zarr_polygon_stats(
            None,
            None,
            &temp,
            &mask,
            false,
            true,
            None,
            &StatsOptions::default(),
        )
        .await
        .expect("polygon stats");
        assert!((zstats["b1"]["mean"].as_f64().unwrap() - 115.0).abs() < 1e-3);
    }
}
