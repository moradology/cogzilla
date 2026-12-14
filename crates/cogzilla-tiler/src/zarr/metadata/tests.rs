use super::*;

#[test]
fn build_zarr_info_geojson_wraps_bounds_and_properties() {
    let info = json!({ "variable": "temp", "width": 4, "height": 4 });
    let feature = build_zarr_info_geojson(info.clone(), [10.0, 20.0, 30.0, 40.0]);
    assert_eq!(feature["type"], "Feature");
    assert_eq!(feature["geometry"]["type"], "Polygon");
    assert_eq!(
        feature["geometry"]["coordinates"],
        json!([[
            [10.0, 20.0],
            [30.0, 20.0],
            [30.0, 40.0],
            [10.0, 40.0],
            [10.0, 20.0],
        ]])
    );
    assert_eq!(feature["properties"], info);
}

#[cfg(not(target_arch = "wasm32"))]
mod async_tests {
    use std::sync::Arc;

    use super::*;
    use crate::zarr::store_open::open_store_and_hierarchy_url;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    use cogzilla_zarr::select_variable;

    fn f64_le(vals: &[f64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn insert_fixture(mem: &MemoryByteStore, base: &str, builder: ZarrFixtureBuilder) {
        for (k, v) in builder.build_files() {
            mem.insert(format!("{base}/{k}"), v);
        }
    }

    fn insert_multiscale_store(mem: &MemoryByteStore, base: &str) {
        let b = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .group_attrs(json!({
                "title": "multiscale demo",
                "multiscales": { "layout": [{ "asset": "0" }, { "asset": "1" }] }
            }))
            .group("0", json!({}))
            .coord_f64(
                "0/x",
                &[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5],
                json!({"_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude"}),
            )
            .coord_f64(
                "0/y",
                &[7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5],
                json!({"_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude"}),
            )
            .array_meta(
                "0/temp",
                &[8, 8],
                &[8, 8],
                "<f4",
                &["y", "x"],
                json!(-9999.0),
                json!({"valid_min": -50.0, "valid_max": 60.0}),
            )
            .group("1", json!({}))
            .coord_f64(
                "1/x",
                &[1.0, 3.0, 5.0, 7.0],
                json!({"_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude"}),
            )
            .coord_f64(
                "1/y",
                &[7.0, 5.0, 3.0, 1.0],
                json!({"_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude"}),
            )
            .array_meta(
                "1/temp",
                &[4, 4],
                &[4, 4],
                "<f4",
                &["y", "x"],
                json!(-9999.0),
                json!({}),
            );
        insert_fixture(mem, base, b);
    }

    fn insert_3d_and_4d_store(mem: &MemoryByteStore, base: &str) {
        let levels: Vec<u8> = [100_i64, 500, 850]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .group_attrs(json!({ "Conventions": "CF-1.8" }))
            .coord_f64(
                "time",
                &[0.0, 1.0, 2.0, 3.0],
                json!({"units": "days since 2024-01-01"}),
            )
            .array_meta(
                "level",
                &[3],
                &[3],
                "<i8",
                &["level"],
                json!(null),
                json!({}),
            )
            .chunk("level", &[0], levels)
            .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
            .array_meta(
                "temp3d",
                &[4, 4, 4],
                &[4, 4, 4],
                "<f4",
                &["time", "y", "x"],
                json!("NaN"),
                json!({"valid_min": 0.0, "valid_max": 100.0}),
            )
            .array_meta(
                "temp4d",
                &[4, 3, 4, 4],
                &[4, 3, 4, 4],
                "<f4",
                &["time", "level", "y", "x"],
                json!(null),
                json!({}),
            );
        insert_fixture(mem, base, b);
    }

    #[tokio::test]
    async fn resolve_default_and_tile_multiscale_groups() {
        let mem = MemoryByteStore::new();
        let base = "mem://ms.zarr";
        insert_multiscale_store(&mem, base);

        let caches = Arc::new(ZarrCaches::new());
        let (adapter, hierarchy, revision) = open_store_and_hierarchy_url(&mem, &caches, base)
            .await
            .expect("open");

        // Default multiscale resolves to finest level "0"; explicit group is preserved.
        assert_eq!(
            resolve_default_multiscale_group(&hierarchy, None, Some("temp")).as_deref(),
            Some("0")
        );
        assert_eq!(
            resolve_default_multiscale_group(&hierarchy, Some("1"), Some("temp")).as_deref(),
            Some("1")
        );

        // Tile resolution: fine tile picks "0", coarse tile picks "1", explicit group wins.
        let fine_params = ZarrMultiscaleTileParams {
            caches: &caches,
            url: Some(base),
            revision: &revision,
            store: &adapter,
            hierarchy: &hierarchy,
            explicit_group: None,
            variable: Some("temp"),
            dst_crs: &CrsModel::WGS84,
            tile_bounds: [0.0, 0.0, 8.0, 8.0],
            out_dim: 8,
        };
        assert!(format!("{fine_params:?}").contains("ZarrMultiscaleTileParams"));
        assert_eq!(
            resolve_multiscale_group_for_tile(&fine_params)
                .await
                .as_deref(),
            Some("0")
        );

        let coarse_params = ZarrMultiscaleTileParams {
            out_dim: 2,
            ..fine_params
        };
        assert_eq!(
            resolve_multiscale_group_for_tile(&coarse_params)
                .await
                .as_deref(),
            Some("1")
        );

        let explicit_params = ZarrMultiscaleTileParams {
            explicit_group: Some("1"),
            ..fine_params
        };
        assert_eq!(
            resolve_multiscale_group_for_tile(&explicit_params)
                .await
                .as_deref(),
            Some("1")
        );
    }

    #[tokio::test]
    async fn direct_array_ome_multiscale_tile_resolution_hands_off_selected_variable() {
        let mem = MemoryByteStore::new();
        let base = "mem://ome_direct.zarr";
        let b = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .group_attrs(json!({
                "multiscales": [{
                    "version": "0.4",
                    "datasets": [
                        { "path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1]}] },
                        { "path": "1", "coordinateTransformations": [{"type": "scale", "scale": [2, 2]}] }
                    ]
                }]
            }))
            .lat_lon_f64(&[7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
            .array_meta("0", &[8, 8], &[8, 8], "<u2", &["y", "x"], json!(0), json!({}))
            .array_meta("1", &[4, 4], &[4, 4], "<u2", &["y", "x"], json!(0), json!({}));
        insert_fixture(&mem, base, b);

        let caches = Arc::new(ZarrCaches::new());
        let (adapter, hierarchy, revision) = open_store_and_hierarchy_url(&mem, &caches, base)
            .await
            .expect("open");

        // Default multiscale target selects root group "" and finest array "0".
        assert_eq!(
            resolve_default_multiscale_target(&hierarchy, None, None),
            (Some(String::new()), Some("0".to_string()))
        );

        // Fine tile selects ("", "0"); coarse tile selects ("", "1") even when caller passed variable="0".
        let fine_params = ZarrMultiscaleTileParams {
            caches: &caches,
            url: Some(base),
            revision: &revision,
            store: &adapter,
            hierarchy: &hierarchy,
            explicit_group: None,
            variable: Some("0"),
            dst_crs: &CrsModel::WGS84,
            tile_bounds: [0.0, 0.0, 8.0, 8.0],
            out_dim: 8,
        };
        assert_eq!(
            resolve_multiscale_target_for_tile(&fine_params).await,
            (Some(String::new()), Some("0".to_string()))
        );

        let coarse_params = ZarrMultiscaleTileParams {
            out_dim: 2,
            ..fine_params
        };
        assert_eq!(
            resolve_multiscale_target_for_tile(&coarse_params).await,
            (Some(String::new()), Some("1".to_string()))
        );
    }

    #[tokio::test]
    async fn build_zarr_info_json_caps_3d_band_count_for_huge_non_spatial_dim() {
        let mem = MemoryByteStore::new();
        let base = "mem://huge3d.zarr";
        let b = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
            .array_meta(
                "huge3d",
                &[3_000_000, 4, 4],
                &[1, 4, 4],
                "<f4",
                &["band", "y", "x"],
                json!("NaN"),
                json!({}),
            );
        insert_fixture(&mem, base, b);
        let caches = Arc::new(ZarrCaches::new());
        let (adapter, hierarchy, revision) = open_store_and_hierarchy_url(&mem, &caches, base)
            .await
            .expect("open");
        let group = hierarchy.group(None).expect("root group");
        let sel = select_variable(&hierarchy, None, Some("huge3d")).expect("huge3d");
        let geo = caches
            .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
                url: Some(base),
                revision: &revision,
                store: &adapter,
                group: &group,
                group_path: None,
                variable: "huge3d",
                meta: sel.meta,
            })
            .await
            .expect("geo");
        let (info, _) =
            build_zarr_info_json(&adapter, None, &sel, &group, &geo, &[], None, false, false)
                .await
                .expect("info");
        assert_eq!(info["count"], 1024);
        assert_eq!(
            info["band_descriptions"].as_array().map(|a| a.len()),
            Some(1024)
        );
    }

    #[tokio::test]
    async fn build_zarr_info_json_handles_3d_4d_sel_times_and_errors() {
        let mem = MemoryByteStore::new();
        let base = "mem://nd.zarr";
        insert_3d_and_4d_store(&mem, base);

        let caches = Arc::new(ZarrCaches::new());
        let (adapter, hierarchy, revision) = open_store_and_hierarchy_url(&mem, &caches, base)
            .await
            .expect("open");
        let group = hierarchy.group(None).expect("root group");

        // Non-multiscale store returns None from resolve_default_multiscale_group.
        assert_eq!(
            resolve_default_multiscale_group(&hierarchy, None, Some("temp3d")),
            None
        );

        let sel3d = select_variable(&hierarchy, None, Some("temp3d")).expect("temp3d");
        let geo3d = caches
            .resolve_geo_cached(&crate::zarr::cache::ZarrGeoResolveParams {
                url: Some(base),
                revision: &revision,
                store: &adapter,
                group: &group,
                group_path: None,
                variable: "temp3d",
                meta: sel3d.meta,
            })
            .await
            .expect("geo3d");

        // 3D unpinned with show_times + decode_times.
        let (info, wgs84) = build_zarr_info_json(
            &adapter,
            None,
            &sel3d,
            &group,
            &geo3d,
            &[],
            None,
            true,
            true,
        )
        .await
        .expect("info 3d");
        assert_eq!(info["count"], 4);
        assert_eq!(info["width"], 4);
        assert_eq!(info["height"], 4);
        assert_eq!(info["nodata_type"], "Nodata");
        assert_eq!(info["nodata_value"], "nan");
        assert_eq!(info["valid_min"], 0.0);
        assert_eq!(info["valid_max"], 100.0);
        assert_eq!(wgs84, [0.0, 0.0, 4.0, 4.0]);
        let times = info["times"].as_array().expect("decoded times");
        assert_eq!(times.len(), 4);
        assert!(times[0].as_str().unwrap().starts_with("2024-01-01"));

        // show_times with decode_times = false returns raw numeric values.
        let (raw_info, _) = build_zarr_info_json(
            &adapter,
            None,
            &sel3d,
            &group,
            &geo3d,
            &[],
            None,
            false,
            true,
        )
        .await
        .expect("info raw times");
        assert_eq!(raw_info["times"], json!([0.0, 1.0, 2.0, 3.0]));

        // 3D with sel narrowing to 2 slices.
        let sel_two = vec!["time=2024-01-01".to_string(), "time=2024-01-03".to_string()];
        let (info_sel, _) = build_zarr_info_json(
            &adapter, None, &sel3d, &group, &geo3d, &sel_two, None, true, false,
        )
        .await
        .expect("info sel");
        assert_eq!(info_sel["count"], 2);
        assert!(info_sel.get("times").is_none());

        // Range syntax without temporal_op is rejected.
        let sel_range = vec!["time=0..2".to_string()];
        let err = build_zarr_info_json(
            &adapter, None, &sel3d, &group, &geo3d, &sel_range, None, false, false,
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("temporal_op"));

        // Range syntax with valid temporal_op collapses count to 1; bogus op fails.
        let (info_op, _) = build_zarr_info_json(
            &adapter,
            None,
            &sel3d,
            &group,
            &geo3d,
            &sel_range,
            Some("mean"),
            false,
            false,
        )
        .await
        .expect("info temporal_op");
        assert_eq!(info_op["count"], 1);
        assert!(
            build_zarr_info_json(
                &adapter,
                None,
                &sel3d,
                &group,
                &geo3d,
                &[],
                Some("bogus_op"),
                false,
                false,
            )
            .await
            .is_err()
        );

        // 4D variable: unpinned caps count at 1; fully pinned multiplies counts.
        let sel4d = select_variable(&hierarchy, None, Some("temp4d")).expect("temp4d");
        let (info4d_unpinned, _) = build_zarr_info_json(
            &adapter,
            None,
            &sel4d,
            &group,
            &geo3d,
            &[],
            None,
            false,
            false,
        )
        .await
        .expect("info 4d unpinned");
        assert_eq!(info4d_unpinned["count"], 1);
        assert_eq!(info4d_unpinned["nodata_type"], "None");
        assert!(info4d_unpinned["nodata_value"].is_null());

        let sel4d_pinned = vec![
            "time=0".to_string(),
            "level=100".to_string(),
            "level=500".to_string(),
        ];
        let (info4d_pinned, _) = build_zarr_info_json(
            &adapter,
            None,
            &sel4d,
            &group,
            &geo3d,
            &sel4d_pinned,
            None,
            false,
            false,
        )
        .await
        .expect("info 4d pinned");
        assert_eq!(info4d_pinned["count"], 2);
    }

    #[tokio::test]
    async fn build_zarr_validate_dataset_dict_and_coordinate_json() {
        let mem = MemoryByteStore::new();
        let base = "mem://meta.zarr";
        insert_3d_and_4d_store(&mem, base);

        let caches = Arc::new(ZarrCaches::new());
        let (adapter, hierarchy, revision) = open_store_and_hierarchy_url(&mem, &caches, base)
            .await
            .expect("open");
        let group = hierarchy.group(None).expect("root group");
        let sel3d = select_variable(&hierarchy, None, Some("temp3d")).expect("temp3d");

        // Validate consolidated store.
        let val_json = build_zarr_validate_json(
            &caches,
            Some(base),
            &revision,
            &adapter,
            &hierarchy,
            None,
            &sel3d,
            &group,
        )
        .await
        .expect("validate");
        assert_eq!(val_json["valid"], true);
        assert_eq!(val_json["version"], 2);
        assert_eq!(val_json["consolidated"], true);
        assert_eq!(val_json["open_mode"], "v2_consolidated");
        assert_eq!(val_json["regular_grid"], true);
        assert_eq!(val_json["sharded"], false);
        assert!(val_json["geo_error"].is_null());
        assert_eq!(val_json["warnings"], json!([]));

        // Dataset dict summarizes dims, attrs, coords, data_vars, and groups.
        let dict = build_zarr_dataset_dict_json(&group);
        assert_eq!(dict["attrs"]["Conventions"], "CF-1.8");
        assert!(dict["data_vars"].get("temp3d").is_some());
        assert!(dict["data_vars"].get("temp4d").is_some());
        assert!(dict["coords"].get("x").is_some());
        assert!(dict["coords"].get("time").is_some());
        assert_eq!(dict["groups"], json!([]));

        // Coordinate JSON: numeric 1D, CF decoded time, int64 level, and missing coord error.
        let x_coord = build_zarr_coordinate_json(&adapter, &group, "x", false)
            .await
            .expect("x coord");
        assert_eq!(x_coord["name"], "x");
        assert_eq!(x_coord["data"], json!([0.5, 1.5, 2.5, 3.5]));

        let t_iso = build_zarr_coordinate_json(&adapter, &group, "time", true)
            .await
            .expect("time iso");
        assert!(t_iso["data"][0].as_str().unwrap().starts_with("2024-01-01"));

        let t_raw = build_zarr_coordinate_json(&adapter, &group, "time", false)
            .await
            .expect("time raw");
        assert_eq!(t_raw["data"], json!([0.0, 1.0, 2.0, 3.0]));

        let lvl_coord = build_zarr_coordinate_json(&adapter, &group, "level", false)
            .await
            .expect("level coord");
        assert_eq!(lvl_coord["data"], json!([100, 500, 850]));

        assert!(matches!(
            build_zarr_coordinate_json(&adapter, &group, "nonexistent", false).await,
            Err(ZarrError::VariableNotFound { .. })
        ));
    }

    #[tokio::test]
    async fn build_zarr_validate_warns_on_unconsolidated_and_2d_coord_json() {
        // Unconsolidated v2 store with 2D lon/lat coordinates.
        let store = ZarrFixtureBuilder::v2()
            .consolidated(false)
            .array_meta(
                "lon",
                &[2, 2],
                &[2, 2],
                "<f8",
                &["y", "x"],
                json!(null),
                json!({"standard_name": "longitude"}),
            )
            .chunk("lon", &[0, 0], f64_le(&[10.0, 11.0, 10.1, 11.1]))
            .array_meta(
                "lat",
                &[2, 2],
                &[2, 2],
                "<f8",
                &["y", "x"],
                json!(null),
                json!({"standard_name": "latitude"}),
            )
            .chunk("lat", &[0, 0], f64_le(&[21.0, 21.0, 20.0, 20.0]))
            .array_meta(
                "sst",
                &[2, 2],
                &[2, 2],
                "<f4",
                &["y", "x"],
                json!("NaN"),
                json!({"coordinates": "lat lon"}),
            )
            .build_memory();

        let caches = Arc::new(ZarrCaches::new());
        let hierarchy = ZarrHierarchy::open(&store).await.expect("open walked v2");
        let group = hierarchy.group(None).expect("root");
        let sel = select_variable(&hierarchy, None, Some("sst")).expect("sst");

        let val_json = build_zarr_validate_json(
            &caches,
            Some("mem://uncons.zarr"),
            &crate::zarr::ZarrSourceRevision::Virtual,
            &store,
            &hierarchy,
            None,
            &sel,
            &group,
        )
        .await
        .expect("validate unconsolidated");
        assert_eq!(val_json["valid"], true);
        assert_eq!(val_json["consolidated"], false);
        assert_eq!(val_json["open_mode"], "v2_walked");
        assert_eq!(val_json["regular_grid"], false);
        let warnings = val_json["warnings"].as_array().unwrap();
        assert!(!warnings.is_empty());

        // 2D coordinate JSON returns row-major 2D array.
        let lon_2d = build_zarr_coordinate_json(&store, &group, "lon", false)
            .await
            .expect("2d lon");
        assert_eq!(lon_2d["data"], json!([[10.0, 11.0], [10.1, 11.1]]));
    }

    #[tokio::test]
    async fn masked_nan_and_out_of_range_time_coordinates_serialize_as_null() {
        let store = ZarrFixtureBuilder::v2()
            .array_meta(
                "x",
                &[2],
                &[2],
                "<f8",
                &["x"],
                json!(null),
                json!({"standard_name": "longitude"}),
            )
            .chunk("x", &[0], f64_le(&[0.5, 1.5]))
            .array_meta(
                "y",
                &[2],
                &[2],
                "<f8",
                &["y"],
                json!(null),
                json!({"standard_name": "latitude"}),
            )
            .chunk("y", &[0], f64_le(&[1.5, 0.5]))
            .array_meta(
                "time",
                &[4],
                &[4],
                "<f8",
                &["time"],
                json!(-999.0),
                json!({"units": "seconds since 2000-01-01T00:00:01", "calendar": "standard"}),
            )
            .chunk(
                "time",
                &[0],
                f64_le(&[0.0, -999.0, f64::NAN, 2.0_f64.powi(63)]),
            )
            .array_meta(
                "temp",
                &[4, 2, 2],
                &[4, 2, 2],
                "<f4",
                &["time", "y", "x"],
                json!("NaN"),
                json!({}),
            )
            .build_memory();

        let hierarchy = ZarrHierarchy::open(&store).await.expect("open v2");
        let group = hierarchy.group(None).expect("root");
        let sel = select_variable(&hierarchy, None, Some("temp")).expect("temp");
        let geo = cogzilla_zarr::resolve_geo(&store, &group, sel.meta)
            .await
            .expect("geo");

        let (info, _) =
            build_zarr_info_json(&store, None, &sel, &group, &geo, &[], None, true, true)
                .await
                .expect("info json");
        assert_eq!(
            info["times"],
            json!(["2000-01-01T00:00:01", null, null, null])
        );

        let coord = build_zarr_coordinate_json(&store, &group, "time", true)
            .await
            .expect("coord json");
        assert_eq!(
            coord["data"],
            json!(["2000-01-01T00:00:01", null, null, null])
        );
    }
}
