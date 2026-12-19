use super::*;
use cogzilla_kernel::ResampleMode;
use cogzilla_zonal::PolygonMaskCrsExt;

#[test]
fn parse_dims_ext_valid_and_invalid_cases() {
    assert_eq!(parse_dims_ext("256x128").unwrap(), ((256, 128), None));
    assert_eq!(
        parse_dims_ext("512X256.png").unwrap(),
        ((512, 256), Some("png"))
    );
    assert_eq!(parse_dims_ext("1x1").unwrap(), ((1, 1), None));
    assert_eq!(
        parse_dims_ext("2048x2048.tif").unwrap(),
        ((2048, 2048), Some("tif"))
    );

    for bad in ["256", "axb", "0x10", "10x0", "2049x10", "10x2049", ""] {
        assert!(
            matches!(parse_dims_ext(bad), Err(ZarrError::InvalidSelection { .. })),
            "expected InvalidSelection for {bad:?}"
        );
    }
}

#[test]
fn split_bbox_ext_handles_decimals_extensions_and_edge_cases() {
    assert_eq!(
        split_bbox_ext("-10,40,-9,41.png"),
        ("-10,40,-9,41".into(), Some("png".into()))
    );
    assert_eq!(
        split_bbox_ext("-10.5,40.25,-9.5,41.75"),
        ("-10.5,40.25,-9.5,41.75".into(), None)
    );
    assert_eq!(
        split_bbox_ext("-10.5,40.25,-9.5,41.75.tif"),
        ("-10.5,40.25,-9.5,41.75".into(), Some("tif".into()))
    );
    assert_eq!(split_bbox_ext("0,0,1,1."), ("0,0,1,1.".into(), None));
    assert_eq!(split_bbox_ext("0,0,1,1.v2"), ("0,0,1,1.v2".into(), None));
}

#[test]
fn compute_preview_dims_respects_explicit_max_size_and_caps() {
    assert_eq!(
        compute_preview_dims(4000, 2000, Some((320, 240)), Some(100)),
        (320, 240)
    );
    assert_eq!(compute_preview_dims(100, 50, None, None), (100, 50));
    assert_eq!(compute_preview_dims(4000, 2000, None, None), (1024, 512));
    assert_eq!(compute_preview_dims(1000, 4000, None, None), (256, 1024));
    // max_size=0 caps at 2048 while preserving aspect ratio (3000x1500 -> 2048x1024).
    assert_eq!(
        compute_preview_dims(3000, 1500, None, Some(0)),
        (2048, 1024)
    );
    assert_eq!(compute_preview_dims(500, 300, None, Some(0)), (500, 300));
    assert_eq!(compute_preview_dims(10_000, 1, None, Some(100)), (100, 1));
}

#[test]
fn compute_contour_grid_dims_validates_and_scales_properly() {
    let bounds_2_to_1 = [0.0, 0.0, 20.0, 10.0];

    // width or height < 2 returns InvalidSelection.
    assert!(matches!(
        compute_contour_grid_dims(64, 64, bounds_2_to_1, Some(1), None, None),
        Err(ZarrError::InvalidSelection { .. })
    ));
    assert!(matches!(
        compute_contour_grid_dims(64, 64, bounds_2_to_1, None, Some(0), None),
        Err(ZarrError::InvalidSelection { .. })
    ));

    // Explicit width + height clamped to 2..=4096.
    assert_eq!(
        compute_contour_grid_dims(64, 64, bounds_2_to_1, Some(5000), Some(100), None).unwrap(),
        (4096, 100)
    );

    // Single explicit dimension derives the other from dst_bounds aspect ratio.
    assert_eq!(
        compute_contour_grid_dims(64, 64, bounds_2_to_1, Some(200), None, None).unwrap(),
        (200, 100)
    );
    assert_eq!(
        compute_contour_grid_dims(64, 64, bounds_2_to_1, None, Some(100), None).unwrap(),
        (200, 100)
    );

    // Neither specified: downscales native to max_size, never upscales, clamps >= 2.
    assert_eq!(
        compute_contour_grid_dims(1000, 500, bounds_2_to_1, None, None, Some(200)).unwrap(),
        (200, 100)
    );
    assert_eq!(
        compute_contour_grid_dims(64, 32, bounds_2_to_1, None, None, Some(512)).unwrap(),
        (64, 32)
    );
    assert_eq!(
        compute_contour_grid_dims(1, 1, bounds_2_to_1, None, None, None).unwrap(),
        (2, 2)
    );
    assert_eq!(
        compute_contour_grid_dims(8000, 4000, bounds_2_to_1, None, None, Some(0)).unwrap(),
        (4096, 2048)
    );

    // Degenerate zero-height bounds clamp aspect to 20.0.
    assert_eq!(
        compute_contour_grid_dims(64, 64, [0.0, 5.0, 10.0, 5.0], Some(200), None, None).unwrap(),
        (200, 10)
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod async_tests {
    use super::*;
    use crate::zarr::cache::ZarrCaches;
    use crate::zarr::{OpenedZarrAsset, ZarrAssetOpenOpts, open_zarr_asset};
    use cogzilla_io::MemoryByteStore;
    use serde_json::json;
    use std::sync::Arc;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f64_bytes(vals: &[f64]) -> Vec<u8> {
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

    fn insert_v2_2d_f32_store(mem: &MemoryByteStore, base: &str, scaled: bool) {
        let temp_attrs = if scaled {
            json!({ "scale_factor": 0.5, "add_offset": 100.0 })
        } else {
            json!({})
        };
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
                temp_attrs,
            )
            .chunk("temp", &[0, 0], f32_bytes(&grid));
        insert_fixture(mem, base, b);
    }

    fn insert_v2_2d_f64_store(mem: &MemoryByteStore, base: &str) {
        let grid: Vec<f64> = (0..16).map(|i| 1_000_000.0 + (i as f64) * 0.25).collect();
        let b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
            .array_meta(
                "elev",
                &[4, 4],
                &[4, 4],
                "<f8",
                &["y", "x"],
                json!("NaN"),
                json!({}),
            )
            .chunk("elev", &[0, 0], f64_bytes(&grid));
        insert_fixture(mem, base, b);
    }

    fn insert_v2_2d_complex64_store(mem: &MemoryByteStore, base: &str) {
        // Constant complex value (3.0, 4.0) => amplitude = 5.0, phase = atan2(4, 3).
        let mut raw = Vec::with_capacity(16 * 8);
        for _ in 0..16 {
            raw.extend_from_slice(&3.0f32.to_le_bytes());
            raw.extend_from_slice(&4.0f32.to_le_bytes());
        }
        let b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
            .array_meta(
                "slc",
                &[4, 4],
                &[4, 4],
                "<c8",
                &["y", "x"],
                json!(null),
                json!({}),
            )
            .chunk("slc", &[0, 0], raw);
        insert_fixture(mem, base, b);
    }

    fn insert_v2_3d_time_store(mem: &MemoryByteStore, base: &str) {
        let mut data = Vec::with_capacity(32);
        // t=0: all 10.0, t=1: all 30.0
        data.extend(std::iter::repeat_n(10.0f32, 16));
        data.extend(std::iter::repeat_n(30.0f32, 16));
        let b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .coord_f64("time", &[0.0, 1.0], json!({}))
            .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
            .array_meta(
                "temp",
                &[2, 4, 4],
                &[2, 4, 4],
                "<f4",
                &["time", "y", "x"],
                json!("NaN"),
                json!({}),
            )
            .chunk("temp", &[0, 0, 0], f32_bytes(&data));
        insert_fixture(mem, base, b);
    }

    async fn open_test_asset(
        mem: &MemoryByteStore,
        uri: &str,
        var: &str,
    ) -> Arc<OpenedZarrAsset<MemoryByteStore>> {
        let caches = Arc::new(ZarrCaches::new());
        open_zarr_asset(
            mem,
            &caches,
            uri,
            &ZarrAssetOpenOpts {
                variable_hint: Some(var),
                require_pinned: true,
                ..Default::default()
            },
        )
        .await
        .expect("open_zarr_asset")
    }

    #[tokio::test]
    async fn render_zarr_tile_fast_256_png_rawf32_npy_fallback_and_oob() {
        let mem = MemoryByteStore::new();
        let uri = "mem://zarr-tile-test/render-2d.zarr";
        insert_v2_2d_f32_store(&mem, uri, false);
        let asset = open_test_asset(&mem, uri, "temp").await;
        let sel_var = asset.selected_variable();
        let selection = ZarrBandSelection::Single(asset.pinned.clone());
        let opts = ZarrRenderOpts {
            rescale: Some((0.0, 200.0)),
            colormap: ColormapName::Viridis,
            resample: ResampleMode::Nearest,
            ..Default::default()
        };
        let spec = ZarrRenderSpec::default();
        let caps = ZarrCaps::default();

        let exec_ctx = ZarrExecCtx {
            var: ZarrVarCtx {
                caches: &asset.caches,
                store: &asset.store,
                sel_var: &sel_var,
            },
            gpu: None,
            stats: None,
            store_url: &asset.store_url,
            revision: &asset.revision,
        };
        let base_target = ZarrTileTarget {
            geo: &asset.geo,
            selection: &selection,
            tms_id: "WorldCRS84Quad",
            tms_epsg: 4326,
            coord: TileCoord::new(2, 4, 1),
            dst_crs: &CrsModel::WGS84,
            tile_bounds: [0.0, 0.0, 4.0, 4.0],
            tile_size: 256,
            out_dim: 256,
            buffer: 0.0,
            opts: &opts,
            spec: &spec,
            fmt: OutputFormat::Png,
        };

        // 1. Fast 256x256 PNG
        let (png, path) = render_zarr_tile_with_ctx(exec_ctx, &base_target, &caps)
            .await
            .unwrap();
        assert!(png.starts_with(b"\x89PNG"));
        assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));

        // 2. Fast 256x256 RawF32 -> GeoTIFF (unset rescale/colormap so styled_array is false)
        let raw_opts = ZarrRenderOpts {
            resample: ResampleMode::Nearest,
            ..Default::default()
        };
        let raw_target = ZarrTileTarget {
            opts: &raw_opts,
            fmt: OutputFormat::RawF32,
            ..base_target
        };
        let (tif, _) = render_zarr_tile_with_ctx(exec_ctx, &raw_target, &caps)
            .await
            .unwrap();
        assert!(tif.starts_with(b"II*\0") || tif.starts_with(b"MM\0*"));

        // 3. Fast 256x256 Npy -> NumPy array
        let npy_target = ZarrTileTarget {
            opts: &raw_opts,
            fmt: OutputFormat::Npy,
            ..base_target
        };
        let (npy, _) = render_zarr_tile_with_ctx(exec_ctx, &npy_target, &caps)
            .await
            .unwrap();
        assert!(npy.starts_with(b"\x93NUMPY"));

        // 4. General fallback path (non-256 dimensions)
        let general_target = ZarrTileTarget {
            tile_size: 64,
            out_dim: 64,
            ..base_target
        };
        let (small_png, _) = render_zarr_tile_with_ctx(exec_ctx, &general_target, &caps)
            .await
            .unwrap();
        assert!(small_png.starts_with(b"\x89PNG"));

        // 5. Tile outside dataset bounds returns NotFound
        let oob_target = ZarrTileTarget {
            tile_bounds: [50.0, 50.0, 54.0, 54.0],
            ..base_target
        };
        let oob_err = render_zarr_tile_with_ctx(exec_ctx, &oob_target, &caps)
            .await
            .unwrap_err();
        assert!(matches!(oob_err, ZarrError::OutOfBounds { .. }));
    }

    #[tokio::test]
    async fn unscale_cancellation_zarr_expression() {
        let mem = MemoryByteStore::new();
        let uri = "mem://packed.zarr";
        let builder = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
            .array_meta(
                "temp",
                &[2, 2],
                &[2, 2],
                "<i2",
                &["y", "x"],
                json!(7),
                json!({"scale_factor":-16777216.0,"add_offset":16777217.0}),
            )
            .chunk(
                "temp",
                &[0, 0],
                [1i16, 7, 1, 1]
                    .into_iter()
                    .flat_map(i16::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
        insert_fixture(&mem, uri, builder);
        let asset = open_test_asset(&mem, uri, "temp").await;
        let sel_var = asset.selected_variable();
        let selection = ZarrBandSelection::Single(asset.pinned.clone());
        let opts = ZarrRenderOpts {
            unscale: true,

            resample: ResampleMode::Nearest,
            ..Default::default()
        };
        let spec = ZarrRenderSpec {
            expr: Some(crate::ExprProgram::compile("b1*2+3").unwrap()),
            ..Default::default()
        };
        let caps = ZarrCaps::default();

        let exec_ctx = ZarrExecCtx {
            var: ZarrVarCtx {
                caches: &asset.caches,
                store: &asset.store,
                sel_var: &sel_var,
            },
            gpu: None,
            stats: None,
            store_url: &asset.store_url,
            revision: &asset.revision,
        };
        let base_target = ZarrTileTarget {
            geo: &asset.geo,
            selection: &selection,
            tms_id: "WorldCRS84Quad",
            tms_epsg: 4326,
            coord: TileCoord::new(2, 4, 1),
            dst_crs: &CrsModel::WGS84,
            tile_bounds: [0.0, 0.0, 2.0, 2.0],
            tile_size: 2,
            out_dim: 2,
            buffer: 0.0,
            opts: &opts,
            spec: &spec,
            fmt: OutputFormat::Npy,
        };

        let (npy, _) = render_zarr_tile_with_ctx(exec_ctx, &base_target, &caps)
            .await
            .unwrap();
        let start = 10 + usize::from(u16::from_le_bytes([npy[8], npy[9]]));
        let vals: Vec<_> = npy[start..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        assert_eq!([vals[0], vals[2], vals[3]], [5.; 3]);
        assert_eq!(&vals[4..], &[f32::MAX, f32::MIN, f32::MAX, f32::MAX]);
    }
    #[tokio::test]
    async fn render_zarr_tile_fast_256_complex64_amplitude_and_phase() {
        let mem = MemoryByteStore::new();
        let uri = "mem://zarr-tile-test/render-c64.zarr";
        insert_v2_2d_complex64_store(&mem, uri);
        let asset = open_test_asset(&mem, uri, "slc").await;
        let sel_var = asset.selected_variable();
        let selection = ZarrBandSelection::Single(asset.pinned.clone());
        let spec = ZarrRenderSpec::default();
        let caps = ZarrCaps::default();
        let exec_ctx = ZarrExecCtx {
            var: ZarrVarCtx {
                caches: &asset.caches,
                store: &asset.store,
                sel_var: &sel_var,
            },
            gpu: None,
            stats: None,
            store_url: &asset.store_url,
            revision: &asset.revision,
        };

        for mode in [None, Some(ComplexMode::Phase)] {
            let opts = ZarrRenderOpts {
                complex_mode: mode,
                resample: ResampleMode::Nearest,
                ..Default::default()
            };
            let target = ZarrTileTarget {
                geo: &asset.geo,
                selection: &selection,
                tms_id: "WorldCRS84Quad",
                tms_epsg: 4326,
                coord: TileCoord::new(2, 4, 1),
                dst_crs: &CrsModel::WGS84,
                tile_bounds: [0.0, 0.0, 4.0, 4.0],
                tile_size: 256,
                out_dim: 256,
                buffer: 0.0,
                opts: &opts,
                spec: &spec,
                fmt: OutputFormat::Png,
            };
            let (png, _) = render_zarr_tile_with_ctx(exec_ctx, &target, &caps)
                .await
                .unwrap();
            assert!(png.starts_with(b"\x89PNG"));
        }
    }

    #[tokio::test]
    async fn query_zarr_point_wgs84_reprojected_scaled_complex_and_errors() {
        let mem = MemoryByteStore::new();
        let uri = "mem://zarr-tile-test/point-scaled.zarr";
        insert_v2_2d_f32_store(&mem, uri, true);
        let asset = open_test_asset(&mem, uri, "temp").await;
        let sel_var = asset.selected_variable();
        let single = [(
            "b1".to_string(),
            ZarrBandSelection::Single(asset.pinned.clone()),
        )];
        let var_ctx = ZarrVarCtx {
            caches: &asset.caches,
            store: &asset.store,
            sel_var: &sel_var,
        };
        let caps = ZarrCaps::default();

        // 1. Raw WGS84 point at top-left cell (0.5, 3.5) => value 10.0.
        let target = ZarrPointTarget {
            px: 0.5,
            py: 3.5,
            coord_crs: None,
            unscale: false,
            nodata: None,
            complex_mode: None,
        };
        let pt =
            query_zarr_point_bands_with_ctx(var_ctx, &asset.geo, &target, &caps, &single, None)
                .await
                .unwrap();
        assert_eq!(pt.band_names, vec!["b1"]);
        assert!((pt.values[0].unwrap() - 10.0).abs() < 1e-4);

        // 2. Unscaled point: 10.0 * 0.5 + 100.0 = 105.0.
        let scaled_pt = query_zarr_point_bands_with_ctx(
            var_ctx,
            &asset.geo,
            &ZarrPointTarget {
                unscale: true,
                ..target
            },
            &caps,
            &single,
            None,
        )
        .await
        .unwrap();
        assert!((scaled_pt.values[0].unwrap() - 105.0).abs() < 1e-4);

        // 3. Reprojected point from EPSG:3857 corresponding to (0.5, 3.5) deg.
        let (mx, my) = CrsModel::from_epsg(3857)
            .unwrap()
            .from_lonlat_deg_raw(0.5, 3.5);
        let proj_pt = query_zarr_point_bands_with_ctx(
            var_ctx,
            &asset.geo,
            &ZarrPointTarget {
                px: mx,
                py: my,
                coord_crs: Some(3857),
                ..target
            },
            &caps,
            &single,
            None,
        )
        .await
        .unwrap();
        assert!((proj_pt.values[0].unwrap() - 10.0).abs() < 1e-4);

        // 4. Unsupported coord_crs returns UnsupportedCrs.
        let bad_crs = query_zarr_point_bands_with_ctx(
            var_ctx,
            &asset.geo,
            &ZarrPointTarget {
                coord_crs: Some(9999),
                ..target
            },
            &caps,
            &single,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(bad_crs, ZarrError::UnsupportedCrs { .. }));

        // 5. Out-of-bounds point and non-finite longitude return NotFound.
        let oob = query_zarr_point_bands_with_ctx(
            var_ctx,
            &asset.geo,
            &ZarrPointTarget {
                px: 50.0,
                py: 50.0,
                ..target
            },
            &caps,
            &single,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(oob, ZarrError::OutOfBounds { .. }));

        let bad_lon = query_zarr_point_bands_with_ctx(
            var_ctx,
            &asset.geo,
            &ZarrPointTarget {
                px: f64::NAN,
                py: 3.5,
                ..target
            },
            &caps,
            &single,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(bad_lon, ZarrError::OutOfBounds { .. }));

        // 6. Complex64 point query (3 + 4i => amplitude 5.0, phase atan2(4, 3)).
        let c_uri = "mem://zarr-tile-test/point-c64.zarr";
        insert_v2_2d_complex64_store(&mem, c_uri);
        let c_asset = open_test_asset(&mem, c_uri, "slc").await;
        let c_var = c_asset.selected_variable();
        let c_single = [(
            "b1".to_string(),
            ZarrBandSelection::Single(c_asset.pinned.clone()),
        )];
        let c_ctx = ZarrVarCtx {
            caches: &c_asset.caches,
            store: &c_asset.store,
            sel_var: &c_var,
        };
        let amp = query_zarr_point_bands_with_ctx(
            c_ctx,
            &c_asset.geo,
            &ZarrPointTarget {
                complex_mode: Some(ComplexMode::Amplitude),
                ..target
            },
            &caps,
            &c_single,
            None,
        )
        .await
        .unwrap();
        assert!((amp.values[0].unwrap() - 5.0).abs() < 1e-4);

        let phase = query_zarr_point_bands_with_ctx(
            c_ctx,
            &c_asset.geo,
            &ZarrPointTarget {
                complex_mode: Some(ComplexMode::Phase),
                ..target
            },
            &caps,
            &c_single,
            None,
        )
        .await
        .unwrap();
        assert!((phase.values[0].unwrap() - 4.0f64.atan2(3.0)).abs() < 1e-4);
    }

    #[cfg(feature = "zonal")]
    #[tokio::test]
    async fn native_fractional_footprints_u8() {
        use cogzilla_kernel::ResampleMode::{Average, Q1, Q3};
        let mut sums = Vec::new();
        for (row, size, resample) in [
            (vec![1, 1, 1, 1, 201, 201, 201, 201], 6, Q1),
            (vec![201, 201, 201, 201, 1, 1, 1, 1], 6, Q3),
            (vec![1, 1, 1, 3], 3, Average),
        ] {
            let opts = StatsOptions {
                resample,
                ..Default::default()
            };
            let mem = MemoryByteStore::new();
            let uri = "mem://zarr-tile-test/fractional.zarr";
            let shape = [2, row.len() as u64];
            let x: Vec<_> = (0..row.len()).map(|i| i as f64 + 0.5).collect();
            let fixture = cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
                .consolidated(true)
                .coord_f64(
                    "x",
                    &x,
                    json!({"standard_name":"longitude","units":"degrees_east"}),
                )
                .coord_f64(
                    "y",
                    &[0.5, -0.5],
                    json!({"standard_name":"latitude","units":"degrees_north"}),
                )
                .array_meta(
                    "data",
                    &shape,
                    &shape,
                    "uint8",
                    &["y", "x"],
                    json!(0),
                    json!({}),
                )
                .chunk("data", &[0, 0], row.repeat(2));
            insert_fixture(&mem, uri, fixture);
            let asset = open_test_asset(&mem, uri, "data").await;
            let pixels = crate::zarr::sample_zarr_plane(
                &asset,
                [0., -1., row.len() as f64, 1.],
                &asset.geo.crs.model,
                size,
                2,
                None,
                resample,
                None,
                false,
                true,
            )
            .await
            .unwrap();
            let expected = match resample {
                Q1 => vec![1., 1., 1., 201., 201., 201.],
                Q3 => vec![201., 201., 201., 1., 1., 1.],
                Average => vec![1., 1., 2.5],
                _ => unreachable!(),
            };
            assert_eq!(pixels, expected.repeat(2));
            let sel_var = asset.selected_variable();
            let ctx = ZarrExecCtx {
                var: ZarrVarCtx {
                    caches: &asset.caches,
                    store: &asset.store,
                    sel_var: &sel_var,
                },
                gpu: None,
                stats: None,
                store_url: &asset.store_url,
                revision: &asset.revision,
            };
            let stats = compute_zarr_whole_stats_bands_with_ctx(
                ctx,
                false,
                None,
                &opts,
                &ZarrCaps::default(),
                &[("b1".into(), ZarrBandSelection::Single(vec![]))],
                None,
                Some(size),
            )
            .await
            .unwrap();
            sums.push(stats["b1"]["sum"].as_f64().unwrap());
        }
        assert_eq!(sums, [1212., 1212., 10.]);
    }
    #[cfg(feature = "zonal")]
    #[tokio::test]
    async fn query_zarr_point_bands_and_whole_stats_with_expressions_and_f64() {
        let mem = MemoryByteStore::new();
        let uri_3d = "mem://zarr-tile-test/bands-3d.zarr";
        insert_v2_3d_time_store(&mem, uri_3d);
        let asset_3d = open_test_asset(&mem, uri_3d, "temp").await;
        let sel_var_3d = asset_3d.selected_variable();
        let bands = vec![
            ("t0".to_string(), ZarrBandSelection::Single(vec![(0, 0)])),
            ("t1".to_string(), ZarrBandSelection::Single(vec![(0, 1)])),
        ];
        let var_ctx_3d = ZarrVarCtx {
            caches: &asset_3d.caches,
            store: &asset_3d.store,
            sel_var: &sel_var_3d,
        };
        let exec_ctx_3d = ZarrExecCtx {
            var: var_ctx_3d,
            gpu: None,
            stats: None,
            store_url: &asset_3d.store_url,
            revision: &asset_3d.revision,
        };
        let caps = ZarrCaps::default();

        // 1. Multi-band point query with expressions (including constant expression).
        let pt_target = ZarrPointTarget {
            px: 0.5,
            py: 3.5,
            coord_crs: None,
            unscale: false,
            nodata: None,
            complex_mode: None,
        };
        let pt_raw = query_zarr_point_bands_with_ctx(
            var_ctx_3d,
            &asset_3d.geo,
            &pt_target,
            &caps,
            &bands,
            None,
        )
        .await
        .unwrap();
        assert_eq!(pt_raw.band_names, vec!["t0", "t1"]);
        assert!((pt_raw.values[0].unwrap() - 10.0).abs() < 1e-4);
        assert!((pt_raw.values[1].unwrap() - 30.0).abs() < 1e-4);

        let pt_expr = query_zarr_point_bands_with_ctx(
            var_ctx_3d,
            &asset_3d.geo,
            &pt_target,
            &caps,
            &bands,
            Some("b2 - b1; 42"),
        )
        .await
        .unwrap();
        assert_eq!(pt_expr.band_names, vec!["b1", "b2"]);
        assert!((pt_expr.values[0].unwrap() - 20.0).abs() < 1e-4);
        assert!((pt_expr.values[1].unwrap() - 42.0).abs() < 1e-4);

        // 2. Whole-array stats on multi-band with expression.
        let stats_opts = StatsOptions::default();
        let expr_stats = compute_zarr_whole_stats_bands_with_ctx(
            exec_ctx_3d,
            false,
            None,
            &stats_opts,
            &caps,
            &bands,
            Some("b2 - b1; b1 + b2"),
            None,
        )
        .await
        .unwrap();
        assert!((expr_stats["b1"]["mean"].as_f64().unwrap() - 20.0).abs() < 1e-3);
        assert!((expr_stats["b2"]["mean"].as_f64().unwrap() - 40.0).abs() < 1e-3);

        let sampled = compute_zarr_whole_stats_bands_with_ctx(
            exec_ctx_3d,
            false,
            None,
            &stats_opts,
            &caps,
            &bands,
            Some("b2 - b1; b1 + b2"),
            Some(2),
        )
        .await
        .unwrap();
        assert_eq!(sampled["b1"]["count"], 4);
        assert_eq!(sampled["b2"]["sum"].as_f64(), Some(160.0));

        // 3. Single-band f32 whole stats.
        let single_3d = [("b1".to_string(), bands[0].1.clone())];
        let single_stats = compute_zarr_whole_stats_bands_with_ctx(
            exec_ctx_3d,
            false,
            None,
            &stats_opts,
            &caps,
            &single_3d,
            None,
            None,
        )
        .await
        .unwrap();
        assert!((single_stats["b1"]["mean"].as_f64().unwrap() - 10.0).abs() < 1e-3);
        assert_eq!(single_stats["b1"]["valid_pixels"].as_u64(), Some(16));

        // 4. Wide Float64 whole stats (exercises `is_wide_f64` -> `compute_f64_band_stats`).
        let uri_f64 = "mem://zarr-tile-test/stats-f64.zarr";
        insert_v2_2d_f64_store(&mem, uri_f64);
        let asset_f64 = open_test_asset(&mem, uri_f64, "elev").await;
        let sel_var_f64 = asset_f64.selected_variable();
        let single_f64 = [(
            "b1".to_string(),
            ZarrBandSelection::Single(asset_f64.pinned.clone()),
        )];
        let exec_ctx_f64 = ZarrExecCtx {
            var: ZarrVarCtx {
                caches: &asset_f64.caches,
                store: &asset_f64.store,
                sel_var: &sel_var_f64,
            },
            gpu: None,
            stats: None,
            store_url: &asset_f64.store_url,
            revision: &asset_f64.revision,
        };
        let f64_stats = compute_zarr_whole_stats_bands_with_ctx(
            exec_ctx_f64,
            false,
            None,
            &stats_opts,
            &caps,
            &single_f64,
            None,
            None,
        )
        .await
        .unwrap();
        // Values: 1_000_000.0 + 0.25 * i for i in 0..16 => min=1_000_000.0, max=1_000_003.75, mean=1_000_001.875
        assert!((f64_stats["b1"]["min"].as_f64().unwrap() - 1_000_000.0).abs() < 1e-6);
        assert!((f64_stats["b1"]["max"].as_f64().unwrap() - 1_000_003.75).abs() < 1e-6);
        assert!((f64_stats["b1"]["mean"].as_f64().unwrap() - 1_000_001.875).abs() < 1e-6);

        let sampled = compute_zarr_whole_stats_bands_with_ctx(
            exec_ctx_f64,
            false,
            None,
            &stats_opts,
            &caps,
            &single_f64,
            None,
            Some(1),
        )
        .await
        .unwrap();
        assert_eq!(sampled["b1"]["count"], 1);
        assert_eq!(sampled["b1"]["mean"].as_f64(), Some(1_000_002.5));
    }

    fn insert_v3_3d_f64_temporal_store(
        mem: &MemoryByteStore,
        base: &str,
        slice0_val: f64,
        slice1_val: f64,
    ) {
        let t_bytes: Vec<u8> = [0i64, 1i64].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b = cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
            .consolidated(true)
            .array_meta("time", &[2], &[2], "int64", &["time"], json!(0), json!({}))
            .chunk("time", &[0], t_bytes)
            .coord_f64(
                "x",
                &[-1.5, -0.5, 0.5, 1.5],
                json!({"standard_name": "longitude", "units": "degrees_east"}),
            )
            .coord_f64(
                "y",
                &[0.5, -0.5],
                json!({"standard_name": "latitude", "units": "degrees_north"}),
            )
            .array_meta(
                "elev",
                &[2, 2, 4],
                &[1, 2, 4],
                "float64",
                &["time", "y", "x"],
                json!("NaN"),
                json!({}),
            )
            .chunk("elev", &[0, 0, 0], f64_bytes(&[slice0_val; 8]))
            .chunk("elev", &[1, 0, 0], f64_bytes(&[slice1_val; 8]));
        insert_fixture(mem, base, b);
    }

    #[cfg(feature = "zonal")]
    #[tokio::test]
    async fn temporal_f64_whole_and_polygon_stats_preserve_precision_and_large_values() {
        use crate::zarr::selection::TemporalPlan;
        use crate::zarr::zonal::{ZarrMaskStatsRequest, compute_zarr_mask_stats_bands_with_ctx};
        use cogzilla_raster::TemporalOp;
        use cogzilla_zarr::{TemporalParams, TemporalSlice};
        use cogzilla_zonal::PolygonMask;

        let mem = MemoryByteStore::new();
        let poly_gj = json!({
            "type": "Feature",
            "properties": {},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-2.0, -1.0], [2.0, -1.0], [2.0, 1.0], [-2.0, 1.0], [-2.0, -1.0]]]
            }
        });
        let (mask, _) = PolygonMask::from_geojson_in_crs(&poly_gj, None).unwrap();
        let stats_opts = StatsOptions::default();
        let caps = ZarrCaps::default();

        let assert_f64_close = |actual: Option<f64>, expected: f64, ctx: &str| {
            let v = actual.unwrap_or_else(|| panic!("{ctx}: expected {expected}, got None"));
            assert!(
                (v - expected).abs() <= expected.abs() * 1e-12,
                "{ctx}: expected {expected}, got {v}"
            );
        };

        for (label, s0, s1, expected) in [
            ("precise", 1.00000001_f64, 1.00000003_f64, 1.00000002_f64),
            ("large", 0.5e40_f64, 1.5e40_f64, 1e40_f64),
        ] {
            let uri = format!("mem://zarr-tile-test/temporal-f64-{label}.zarr");
            insert_v3_3d_f64_temporal_store(&mem, &uri, s0, s1);
            let asset = open_test_asset(&mem, &uri, "elev").await;
            let sel_var = asset.selected_variable();
            let var_ctx = ZarrVarCtx {
                caches: &asset.caches,
                store: &asset.store,
                sel_var: &sel_var,
            };
            let exec_ctx = ZarrExecCtx {
                var: var_ctx,
                gpu: None,
                stats: None,
                store_url: &asset.store_url,
                revision: &asset.revision,
            };
            let temporal_sel = ZarrBandSelection::Temporal(TemporalPlan {
                op: TemporalOp::Mean,
                params: TemporalParams::default(),
                time_axis: 0,
                pinned: Vec::new(),
                slices: vec![
                    TemporalSlice {
                        slice_idx: 0,
                        t_val: 0.0,
                        duration_days: 1.0,
                        is_last: false,
                    },
                    TemporalSlice {
                        slice_idx: 1,
                        t_val: 1.0,
                        duration_days: 1.0,
                        is_last: true,
                    },
                ],
            });
            let single = [("b1".to_string(), temporal_sel)];

            // 1. Whole-array temporal statistics (#1880).
            let whole = compute_zarr_whole_stats_bands_with_ctx(
                exec_ctx,
                false,
                None,
                &stats_opts,
                &caps,
                &single,
                None,
                None,
            )
            .await
            .unwrap();
            let whole_b1 = &whole["b1"];
            assert_eq!(
                whole_b1["valid_pixels"].as_u64(),
                Some(8),
                "{label} whole valid_pixels"
            );
            assert_eq!(
                whole_b1["masked_pixels"].as_u64(),
                Some(0),
                "{label} whole masked_pixels"
            );
            assert_f64_close(
                whole_b1["min"].as_f64(),
                expected,
                &format!("{label} whole min"),
            );
            assert_f64_close(
                whole_b1["max"].as_f64(),
                expected,
                &format!("{label} whole max"),
            );
            assert_f64_close(
                whole_b1["mean"].as_f64(),
                expected,
                &format!("{label} whole mean"),
            );
            if expected.abs() < (1u64 << 53) as f64 {
                let whole_hist_sum: f64 = whole_b1["histogram"][0]
                    .as_array()
                    .expect("whole histogram counts")
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .sum();
                assert_eq!(whole_hist_sum, 8.0, "{label} whole histogram count sum");
            } else {
                // Constant values with |v| >= 2^53 cannot be widened by ±0.5 in f64; matches numpy.histogram.
                let err = whole_b1["histogram"]["error"]
                    .as_str()
                    .expect("expected histogram error string for unwidenable constant f64");
                assert!(
                    err.contains("distinct histogram bins cannot be represented"),
                    "{label} unexpected histogram error: {err}"
                );
            }

            // 2. Polygon temporal statistics with area_weighted = false (#1880).
            let poly = compute_zarr_mask_stats_bands_with_ctx(
                var_ctx,
                &ZarrMaskStatsRequest {
                    gpu_backend: None,
                    stats: None,
                    geo: &asset.geo,
                    mask: &mask,
                    area_weighted: false,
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
            let poly_b1 = &poly["b1"];
            assert_eq!(
                poly_b1["valid_pixels"].as_f64(),
                Some(8.0),
                "{label} poly valid_pixels"
            );
            assert_eq!(
                poly_b1["masked_pixels"].as_f64(),
                Some(0.0),
                "{label} poly masked_pixels"
            );
            assert_f64_close(
                poly_b1["min"].as_f64(),
                expected,
                &format!("{label} poly min"),
            );
            assert_f64_close(
                poly_b1["max"].as_f64(),
                expected,
                &format!("{label} poly max"),
            );
            assert_f64_close(
                poly_b1["mean"].as_f64(),
                expected,
                &format!("{label} poly mean"),
            );
            if expected.abs() < (1u64 << 53) as f64 {
                let poly_hist_sum: f64 = poly_b1["histogram"][0]
                    .as_array()
                    .expect("poly histogram counts")
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .sum();
                assert_eq!(poly_hist_sum, 8.0, "{label} poly histogram count sum");
            } else {
                let err = poly_b1["histogram"]["error"]
                    .as_str()
                    .expect("expected poly histogram error string for unwidenable constant f64");
                assert!(
                    err.contains("distinct histogram bins cannot be represented"),
                    "{label} unexpected poly histogram error: {err}"
                );
            }
        }
    }
}
