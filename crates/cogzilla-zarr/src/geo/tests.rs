use super::*;
use cogzilla_proj::CrsModel;

fn geo_crs() -> ZarrCrs {
    ZarrCrs {
        model: cogzilla_proj::CrsModel::WGS84,
        epsg: Some(4326),
        description: "EPSG:4326".into(),
    }
}

#[test]
fn global_bbox_edges_seams_and_descending_bounds() {
    let grid = |xs: &[f64]| {
        derive_regular_geo(geo_crs(), "x".into(), xs, "y".into(), &[0., 1., 3.]).unwrap()
    };
    let g = grid(&[-135., -45., 45., 135.]);
    let bbox = |west, east| g.covering_pixel_bounds_for_crs_bbox(west, -0.5, east, 4.);
    assert_eq!(bbox(90., 180.), Some([3, 0, 4, 3]));
    assert_eq!(bbox(-180., 180.), Some([0, 0, 4, 3]));
    assert_eq!(bbox(170., -170.), Some([0, 0, 4, 3]));
    assert_eq!(
        grid(&[315., 225., 135., 45.]).wgs84_bounds(),
        [-180., -0.5, 180., 4.]
    );
}

#[test]
fn accumulated_f64_axis_drift_requires_rectilinear_lookup() {
    let mut xs = vec![0., 1.];
    xs.extend((1..=32768).map(|i| 1.0 + f64::from(i) * (1.0 + 2f64.powi(-14))));
    let crs = ZarrCrs {
        model: CrsModel::WEB_MERCATOR,
        epsg: Some(3857),
        description: "EPSG:3857".into(),
    };
    let geo = derive_regular_geo(crs, "x".into(), &xs, "y".into(), &[0., 1.]).unwrap();
    assert!(!geo.is_regular());
    assert_eq!(geo.pixel_to_crs(32769.5, 0.5).0, 32771.);
}

#[tokio::test]
async fn declared_cf_bounds_control_extent_and_pixel_lookup() {
    use serde_json::json;
    let store = crate::fixture::ZarrFixtureBuilder::v3()
        .consolidated(true)
        .array_meta(
            "band",
            &[2, 2],
            &[2, 2],
            "uint8",
            &["y", "x"],
            json!(0),
            json!({}),
        )
        .array_meta(
            "x",
            &[2],
            &[2],
            "uint8",
            &["x"],
            json!(0),
            json!({"bounds":"x_bounds"}),
        )
        .array_meta("y", &[2], &[2], "uint8", &["y"], json!(0), json!({}))
        .array_meta(
            "x_bounds",
            &[2, 2],
            &[1, 2],
            "uint8",
            &["x", "nv"],
            json!(0),
            json!({}),
        )
        .chunk("x", &[0], vec![1, 4])
        .chunk("y", &[0], vec![0, 1])
        .chunk("x_bounds", &[0, 0], vec![0, 2])
        .chunk("x_bounds", &[1, 0], vec![2, 6])
        .build_memory();
    let hierarchy = crate::ZarrHierarchy::open(&store).await.unwrap();
    let group = hierarchy.group(None).unwrap();
    let geo = resolve_geo(&store, &group, group.array("band").unwrap())
        .await
        .unwrap();
    assert_eq!(geo.bounds, [0., -0.5, 6., 1.5]);
    assert_eq!(geo.crs_to_pixel(2.25, 0.).unwrap().0.floor(), 1.);
    for (pixel, x) in [(0., 0.), (0.5, 1.), (1., 2.), (1.5, 4.), (2., 6.)] {
        assert_eq!(geo.pixel_to_crs(pixel, 0.5).0, x);
    }
}

#[tokio::test]
async fn coordinate_masking_and_exact_integer_selection() {
    use serde_json::json;
    let store = crate::fixture::ZarrFixtureBuilder::v3()
        .consolidated(true)
        .array_meta(
            "half",
            &[1],
            &[1],
            "float16",
            &["t"],
            json!(0),
            json!({"missing_value":0.1}),
        )
        .array_meta(
            "packed",
            &[1],
            &[1],
            "uint8",
            &["t"],
            json!(0),
            json!({"valid_range":[0,10],"scale_factor":2}),
        )
        .array_meta(
            "time",
            &[2],
            &[2],
            "int64",
            &["t"],
            json!(0),
            json!({"missing_value":99}),
        )
        .chunk("half", &[0], 0x2e66u16.to_le_bytes().to_vec())
        .chunk("packed", &[0], vec![11])
        .chunk(
            "time",
            &[0],
            [7i64, 99]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .build_memory();
    let h = crate::ZarrHierarchy::open(&store).await.unwrap();
    for name in ["half", "packed"] {
        assert!(
            read_coord_1d(&store, name, h.array(name).unwrap())
                .await
                .unwrap()[0]
                .is_nan()
        );
    }
    let axis = read_coord_1d_values(&store, "time", h.array("time").unwrap())
        .await
        .unwrap();
    let select = |label: &str| {
        let spec = crate::parse_sel_params(&[format!("t={label}")]).unwrap();
        crate::resolve_sel_indices_values(&spec[0], &axis, None)
    };
    assert!(select("99").is_err());
    assert_eq!(select("7").unwrap(), [0]);
    assert_eq!(axis.format_label(1, None), None);
}

#[tokio::test]
async fn sharded_axis_reads_two_inner_chunks() {
    use serde_json::json;
    let meta = ArrayMeta::from_v3_value(&json!({"zarr_format":3,"node_type":"array","shape":[2],
        "data_type":"uint8","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2]}},
        "fill_value":0,
        "codecs":[{"name":"sharding_indexed","configuration":{"chunk_shape":[1],"codecs":["bytes"],
        "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"index_location":"end"}}]}))
    .unwrap();
    let mut shard = vec![10, 20];
    shard.extend([0u64, 1, 1, 1].into_iter().flat_map(u64::to_le_bytes));
    let mut store = crate::MemoryStore::new();
    store.insert("x/c/0", shard);
    assert_eq!(read_coord_1d(&store, "x", &meta).await.unwrap(), [10., 20.]);
}

#[test]
fn half_cell_convention_round_trips_centers_for_desc_asc_and_nonsquare() {
    // Descending Y, non-square cells: dx = 0.5, dy = -0.25
    let x = [10.25, 10.75, 11.25, 11.75];
    let y = [50.875, 50.625, 50.375];
    let g = derive_regular_geo(geo_crs(), "x".into(), &x, "y".into(), &y).unwrap();
    assert_eq!(g.bounds, [10.0, 50.25, 12.0, 51.0]);
    for (c, &xc) in x.iter().enumerate() {
        for (r, &yc) in y.iter().enumerate() {
            let (fx, fy) = g.pixel_to_crs(c as f64 + 0.5, r as f64 + 0.5);
            assert!((fx - xc).abs() < 1e-12);
            assert!((fy - yc).abs() < 1e-12);
        }
    }

    // Ascending Y (south-up): dy > 0, handled by sign without sorting data
    let y_asc = [50.375, 50.625, 50.875];
    let ga = derive_regular_geo(geo_crs(), "x".into(), &x, "y".into(), &y_asc).unwrap();
    assert!(ga.regular_affine().unwrap().e > 0.0);
    assert_eq!(ga.bounds, [10.0, 50.25, 12.0, 51.0]);
    let (_, fy0) = ga.pixel_to_crs(0.5, 0.5);
    assert!((fy0 - 50.375).abs() < 1e-12);
}

#[test]
fn non_monotonic_spacing_names_dimension_and_offending_index_while_rectilinear_succeeds() {
    // Non-uniform but strictly monotonic -> Rectilinear1D succeeds
    let x_mono = [0.0, 1.0, 2.0, 4.5, 5.5];
    let y = [10.0, 9.0, 8.0];
    let g = derive_regular_geo(geo_crs(), "lon".into(), &x_mono, "lat".into(), &y).unwrap();
    assert_eq!(g.grid_type_label(), "rectilinear");
    assert!(!g.is_regular());

    // Non-monotonic reversal -> IrregularGrid naming dimension and offending index
    let x_bad = [0.0, 1.0, 2.0, 1.5, 5.5];
    let err = derive_regular_geo(geo_crs(), "lon".into(), &x_bad, "lat".into(), &y).unwrap_err();
    match err {
        ZarrError::IrregularGrid { dim, index, .. } => {
            assert_eq!(dim, "lon");
            assert_eq!(index, 3);
        }
        other => panic!("expected IrregularGrid, got {other:?}"),
    }

    // Duplicate coordinate stop -> IrregularGrid
    let x_dup = [0.0, 1.0, 1.0, 2.0];
    let err_dup =
        derive_regular_geo(geo_crs(), "lon".into(), &x_dup, "lat".into(), &y).unwrap_err();
    assert!(matches!(err_dup, ZarrError::IrregularGrid { ref dim, index: 2, .. } if dim == "lon"));
}

#[test]
fn lon_0_360_normalizes_global_and_regional() {
    // Global 0..360 with 5-degree cells (2.5 .. 357.5)
    let x: Vec<f64> = (0..72).map(|i| i as f64 * 5.0 + 2.5).collect();
    let y: Vec<f64> = (0..36).map(|i| 87.5 - i as f64 * 5.0).collect();
    let g = derive_regular_geo(geo_crs(), "x".into(), &x, "y".into(), &y).unwrap();
    assert!(g.lon_0_360);
    assert_eq!(g.lon_wrap_shift, 36);
    assert_eq!(g.bounds, [-180.0, -90.0, 180.0, 90.0]);

    // Regional 190..210 (Pacific)
    let xr = [190.5, 191.5, 192.5, 193.5];
    let yr = [20.5, 19.5];
    let gr = derive_regular_geo(geo_crs(), "x".into(), &xr, "y".into(), &yr).unwrap();
    assert!(gr.lon_0_360);
    assert_eq!(gr.lon_wrap_shift, 0);
    assert_eq!(gr.bounds, [-170.0, 19.0, -166.0, 21.0]);

    // RotatedPole CORDEX/ICON-EU with rlon in [331.75..398.25] wraps cleanly to [-28.25..38.25]
    let rot_crs = ZarrCrs {
        model: cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::RotatedPole(
            cogzilla_proj::RotatedPole::new(39.25, -162.0, 0.0),
        )),
        epsg: None,
        description: "CF:rotated_latitude_longitude".into(),
    };
    let rlon: Vec<f64> = (0..134).map(|i| 331.75 + i as f64 * 0.5).collect();
    let rlat: Vec<f64> = (0..21).map(|i| -5.0 + i as f64 * 0.5).collect();
    let grot = derive_regular_geo(rot_crs, "rlon".into(), &rlon, "rlat".into(), &rlat).unwrap();
    assert!(grot.lon_0_360);
    assert_eq!(grot.lon_wrap_shift, 0);
    assert!((grot.bounds[0] - (-28.5)).abs() < 1e-9);
    assert!((grot.bounds[2] - 38.5).abs() < 1e-9);
}

#[test]
fn float32_regular_coords_tolerate_f32_ulp_but_refuse_irregular() {
    // 0.01° grid quantized to f32 near -180° (MUR SST pattern)
    let x: Vec<f64> = (0..1000)
        .map(|i| (-179.99f32 + i as f32 * 0.01f32) as f64)
        .collect();
    let step = check_regular_axis_with_dtype("lon", &x, SampleType::Float32).unwrap();
    assert!((step - 0.01).abs() < 1e-6);

    // Genuine irregularity (0.05° jump) is still refused even in Float32
    let mut bad = x.clone();
    bad[500] += 0.05;
    assert!(check_regular_axis_with_dtype("lon", &bad, SampleType::Float32).is_err());
}

#[tokio::test]
async fn allows_non_spatial_2d_aux_coords_and_discovers_2d_curvilinear_pairs() {
    let store = crate::fixture::ZarrFixtureBuilder::v3()
        .consolidated(true)
        .array_meta(
            "latitude",
            &[2],
            &[2],
            "float64",
            &["latitude"],
            serde_json::json!("NaN"),
            serde_json::json!({"axis": "Y"}),
        )
        .array_meta(
            "longitude",
            &[2],
            &[2],
            "float64",
            &["longitude"],
            serde_json::json!("NaN"),
            serde_json::json!({"axis": "X"}),
        )
        .array_meta(
            "valid_time",
            &[2, 2],
            &[2, 2],
            "int64",
            &["init_time", "lead_time"],
            serde_json::json!(0),
            serde_json::json!({"standard_name": "time"}),
        )
        .array_meta(
            "curv_lat",
            &[2, 2],
            &[2, 2],
            "float64",
            &["latitude", "longitude"],
            serde_json::json!("NaN"),
            serde_json::json!({"standard_name": "latitude"}),
        )
        .array_meta(
            "curv_lon",
            &[2, 2],
            &[2, 2],
            "float64",
            &["latitude", "longitude"],
            serde_json::json!("NaN"),
            serde_json::json!({"standard_name": "longitude"}),
        )
        .array_meta(
            "temp",
            &[2, 2, 2, 2],
            &[1, 1, 2, 2],
            "float32",
            &["init_time", "lead_time", "latitude", "longitude"],
            serde_json::json!("NaN"),
            serde_json::json!({"coordinates": "valid_time"}),
        )
        .array_meta(
            "incomplete_curv",
            &[2, 2],
            &[2, 2],
            "float32",
            &["latitude", "longitude"],
            serde_json::json!("NaN"),
            serde_json::json!({"coordinates": "curv_lat"}),
        )
        .array_meta(
            "height",
            &[2, 2],
            &[2, 2],
            "float32",
            &["latitude", "longitude"],
            serde_json::json!(0),
            serde_json::json!({"standard_name":"height"}),
        )
        .array_meta(
            "curv_var",
            &[2, 2],
            &[2, 2],
            "float32",
            &["latitude", "longitude"],
            serde_json::json!("NaN"),
            serde_json::json!({"coordinates": "height curv_lat curv_lon"}),
        )
        .build_memory();
    let h = crate::ZarrHierarchy::open(&store).await.unwrap();
    let g = h.group(None).unwrap();
    let crs = geo_crs();

    let t = g.array("temp").unwrap();
    let dt = arrange_dims(t).unwrap();
    let (ty, tx) = discover_xy_coord_names(&g, &dt, t, &crs, 2, 2).unwrap();
    assert_eq!((ty.as_str(), tx.as_str()), ("latitude", "longitude"));

    let ic = g.array("incomplete_curv").unwrap();
    let dic = arrange_dims(ic).unwrap();
    let err = discover_xy_coord_names(&g, &dic, ic, &crs, 2, 2).unwrap_err();
    assert!(matches!(err, ZarrError::IrregularGrid { .. }), "{err}");

    let cv = g.array("curv_var").unwrap();
    let dcv = arrange_dims(cv).unwrap();
    let (cy, cx) = discover_xy_coord_names(&g, &dcv, cv, &crs, 2, 2).unwrap();
    assert_eq!((cy.as_str(), cx.as_str()), ("curv_lat", "curv_lon"));
}

#[test]
fn rectilinear_gaussian_ascending_and_descending_round_trips_under_1e4_px() {
    // Synthetic N64-like non-uniform cosine/Gaussian latitude spacing + stretched 0..360 lon
    let h = 64usize;
    let w = 48usize;
    let lats_desc: Vec<f64> = (0..h)
        .map(|i| {
            let u = ((i as f64) + 0.5) / (h as f64);
            let theta = std::f64::consts::PI * (u - 0.5);
            -(theta.sin() * 88.5)
        })
        .collect();
    let lons: Vec<f64> = (0..w)
        .map(|i| {
            let t = (i as f64) / ((w - 1) as f64);
            170.0 + 30.0 * (0.4 * t + 0.6 * t * t) // stretched across 170..200 (0..360° wrapping)
        })
        .collect();
    let g = derive_regular_geo(geo_crs(), "lon".into(), &lons, "lat".into(), &lats_desc).unwrap();
    assert_eq!(g.grid_type_label(), "rectilinear");
    assert!(g.lon_0_360);

    for &(col, row) in &[(0.5, 0.5), (11.25, 19.75), (27.8, 41.3), (47.5, 63.5)] {
        let (sx, sy) = g.pixel_to_crs(col, row);
        let (ic, ir) = g.crs_to_pixel_unwrapped(sx, sy).unwrap();
        let err = (ic - col).hypot(ir - row);
        assert!(
            err < 1e-4,
            "rectilinear desc error {err:.2e} px at ({col}, {row})"
        );
    }

    // Ascending Gaussian latitudes
    let mut lats_asc = lats_desc.clone();
    lats_asc.reverse();
    let ga = derive_regular_geo(geo_crs(), "lon".into(), &lons, "lat".into(), &lats_asc).unwrap();
    assert_eq!(ga.grid_type_label(), "rectilinear");
    for &(col, row) in &[(0.5, 0.5), (14.4, 22.9), (46.2, 61.1)] {
        let (sx, sy) = ga.pixel_to_crs(col, row);
        let (ic, ir) = ga.crs_to_pixel_unwrapped(sx, sy).unwrap();
        let err = (ic - col).hypot(ir - row);
        assert!(
            err < 1e-4,
            "rectilinear asc error {err:.2e} px at ({col}, {row})"
        );
    }

    // Out of bounds maps outside [0..w, 0..h]
    let (oc, or) = ga.crs_to_pixel(-10.0, 0.0).unwrap();
    assert!(oc < 0.0 || oc >= w as f64 || or < 0.0 || or >= h as f64);
    assert!(
        ga.crs_to_pixel(175.0, 90.0)
            .is_some_and(|(_, r)| r < 0.0 || r >= h as f64)
    );
}

#[tokio::test]
async fn curvilinear_cap_enforced_before_chunk_fetch_and_transposed_2d_coords() {
    // Transposed [x=3, y=2] 2D coords while data array is [y=2, x=3]
    let mut store = crate::fixture::ZarrFixtureBuilder::v3()
        .consolidated(true)
        .array_meta(
            "lon2d",
            &[3, 2],
            &[3, 2],
            "float64",
            &["x", "y"],
            serde_json::json!("NaN"),
            serde_json::json!({"standard_name": "longitude"}),
        )
        .array_meta(
            "lat2d",
            &[3, 2],
            &[3, 2],
            "float64",
            &["x", "y"],
            serde_json::json!("NaN"),
            serde_json::json!({"standard_name": "latitude"}),
        )
        .array_meta(
            "sst",
            &[2, 3],
            &[2, 3],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"coordinates": "lat2d lon2d"}),
        )
        .build_memory();
    let h = crate::ZarrHierarchy::open(&store).await.unwrap();
    let g = h.group(None).unwrap();
    // data_variables() must exclude lat2d & lon2d
    assert_eq!(g.data_variables(), vec!["sst".to_string()]);
    let meta = g.array("sst").unwrap();

    // With 16-byte cap (2 * 3*2*8 = 96 bytes), CapExceeded fires BEFORE any chunk read!
    let tiny_caps = ZarrCaps {
        max_curvilinear_coord_bytes: 16,
        ..ZarrCaps::default()
    };
    let err = resolve_geo_with_caps(&store, &g, meta, &tiny_caps)
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::CapExceeded {
                kind: "curvilinear coordinate bytes",
                computed: 96,
                cap: 16
            }
        ),
        "{err:?}"
    );

    // Now write transposed [x=3, y=2] chunks in row-major C order: (x0,y0),(x0,y1),(x1,y0),...
    let lon_vals = [10.0f64, 10.2, 11.0, 11.2, 12.0, 12.2];
    let lat_vals = [40.0f64, 41.0, 40.3, 41.3, 40.6, 41.6];
    let mut lon_bytes = Vec::new();
    for v in lon_vals {
        lon_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut lat_bytes = Vec::new();
    for v in lat_vals {
        lat_bytes.extend_from_slice(&v.to_le_bytes());
    }
    store.insert("lon2d/c/0/0", lon_bytes);
    store.insert("lat2d/c/0/0", lat_bytes);

    let geo = resolve_geo(&store, &g, meta).await.unwrap();
    assert_eq!(geo.grid_type_label(), "curvilinear");
    // col=2, row=1 corresponds to x=2, y=1 -> lon=12.2, lat=41.6
    let (lon, lat) = geo.pixel_to_crs(2.5, 1.5);
    assert!((lon - 12.2).abs() < 1e-12 && (lat - 41.6).abs() < 1e-12);
    let (ic, ir) = geo.crs_to_pixel(11.1, 40.8).unwrap();
    let (rlon, rlat) = geo.pixel_to_crs(ic, ir);
    assert!((rlon - 11.1).abs() < 1e-6 && (rlat - 40.8).abs() < 1e-6);
}

#[tokio::test]
async fn coord_1d_rejects_hostile_shape_and_chunk_count_before_allocating() {
    let store = crate::MemoryStore::new();

    // 1. Huge 1-D numeric shape in a single chunk -> hits byte cap before allocating.
    let hostile_bytes_json = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1_000_000_000_000u64],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1_000_000_000_000u64]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": "NaN",
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
    });
    let meta_bytes = ArrayMeta::from_v3_value(&hostile_bytes_json).unwrap();
    let err = read_coord_1d_values(&store, "x", &meta_bytes)
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::CapExceeded {
                kind: "1D coordinate bytes",
                ..
            }
        ),
        "expected CapExceeded for huge 1D coordinate shape, got {err:?}"
    );
    assert_eq!(store.get_count(), 0);

    // 2. Small byte size but too many chunks -> hits max_chunks_per_request before allocating keys.
    let hostile_chunks_json = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10_000u64],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1u64]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": "NaN",
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
    });
    let meta_chunks = ArrayMeta::from_v3_value(&hostile_chunks_json).unwrap();
    let err = read_coord_1d_values(&store, "x", &meta_chunks)
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::CapExceeded {
                kind: "1D coordinate chunks",
                ..
            }
        ),
        "expected CapExceeded for huge 1D chunk count, got {err:?}"
    );
    assert_eq!(store.get_count(), 0);

    // 3. Huge 1-D string shape -> hits byte cap before allocating Vec<String>.
    let hostile_str_json = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1_000_000_000_000u64],
        "data_type": "string",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1_000_000_000_000u64]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": "",
        "codecs": [{"name": "vlen-utf8"}]
    });
    let meta_str = ArrayMeta::from_v3_value(&hostile_str_json).unwrap();
    let err = read_coord_1d_values(&store, "labels", &meta_str)
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::CapExceeded {
                kind: "1D coordinate bytes",
                ..
            }
        ),
        "expected CapExceeded for huge 1D string shape, got {err:?}"
    );
    assert_eq!(store.get_count(), 0);
}

#[tokio::test]
async fn coord_1d_and_2d_apply_cf_scale_factor_and_add_offset_issue_1248() {
    let mut store = crate::MemoryStore::new();
    let i16_bytes =
        |vals: &[i16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let f64_bytes =
        |vals: &[f64]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

    // 1. Scale-only int16 [0, 2, 4] with scale_factor=0.4 (Zarr v3 with storage fill_value=0).
    // Storage fill_value=0 in Zarr v3 must NOT mask coordinate value 0.
    let scale_only_meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [3],
        "data_type": "int16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0,
        "attributes": {"scale_factor": 0.4}
    }))
    .unwrap();
    store.insert("lon_scale/c/0", i16_bytes(&[0, 2, 4]));
    let got = read_coord_1d(&store, "lon_scale", &scale_only_meta)
        .await
        .unwrap();
    assert_eq!(got.len(), 3);
    assert!((got[0] - 0.0).abs() < 1e-12);
    assert!((got[1] - 0.8).abs() < 1e-12);
    assert!((got[2] - 1.6).abs() < 1e-12);

    // 2. Offset-only int16 [0, 1, 2] with add_offset=10.0 (no scale_factor).
    let offset_only_meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [3],
        "data_type": "int16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0,
        "attributes": {"add_offset": 10.0}
    }))
    .unwrap();
    store.insert("lon_off/c/0", i16_bytes(&[0, 1, 2]));
    let got = read_coord_1d(&store, "lon_off", &offset_only_meta)
        .await
        .unwrap();
    assert_eq!(got, vec![10.0, 11.0, 12.0]);

    // 3. Combined scale_factor + add_offset with CF _FillValue sentinel and NaN handling.
    let combined_meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4],
        "data_type": "int16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": -9999,
        "attributes": {
            "scale_factor": 0.5,
            "add_offset": 100.0,
            "_FillValue": -9999
        }
    }))
    .unwrap();
    store.insert("combined/c/0", i16_bytes(&[0, 2, 4, -9999]));
    let got = read_coord_1d(&store, "combined", &combined_meta)
        .await
        .unwrap();
    assert_eq!(got[0], 100.0);
    assert_eq!(got[1], 101.0);
    assert_eq!(got[2], 102.0);
    assert!(
        got[3].is_nan(),
        "fill value must remain NaN, got {}",
        got[3]
    );

    // 4. Float64 NaN stays NaN even with non-zero add_offset / scale_factor.
    let nan_meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [3],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": "NaN",
        "attributes": {"scale_factor": 0.5, "add_offset": 10.0}
    }))
    .unwrap();
    store.insert("nan_coord/c/0", f64_bytes(&[2.0, f64::NAN, 6.0]));
    let got = read_coord_1d(&store, "nan_coord", &nan_meta).await.unwrap();
    assert_eq!(got[0], 11.0);
    assert!(got[1].is_nan(), "NaN must stay NaN, got {}", got[1]);
    assert_eq!(got[2], 13.0);

    // 5. 2D curvilinear packed int16 coordinates decode in full f64 precision (not f32).
    let coord_2d_meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "int16",
        "dimension_names": ["y", "x"],
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": -9999,
        "attributes": {
            "scale_factor": 0.4,
            "add_offset": 1000.0,
            "_FillValue": -9999
        }
    }))
    .unwrap();
    store.insert("lon2d_packed/c/0/0", i16_bytes(&[0, 2, 4, -9999]));
    let (w, h, vals) = read_coord_2d(&store, "lon2d_packed", &coord_2d_meta, &ZarrCaps::default())
        .await
        .unwrap();
    assert_eq!((w, h), (2, 2));
    assert_eq!(vals[0], 1000.0);
    assert!(
        (vals[1] - 1000.8).abs() < 1e-12,
        "expected f64 1000.8, got {}",
        vals[1]
    );
    assert!(
        (vals[2] - 1001.6).abs() < 1e-12,
        "expected f64 1001.6, got {}",
        vals[2]
    );
    assert!(
        vals[3].is_nan(),
        "2D fill value must remain NaN, got {}",
        vals[3]
    );
}

#[test]
fn rectilinear_cf_bounds_accept_pole_centers_and_ulp_edge_noise() {
    let axis = RectilinearAxis::from_centers("lat", &[-90.0, 0.0, 90.0])
        .unwrap()
        .with_bounds("lat", &[-90.0, -45.0, -45.0 + 1e-13, 45.0, 45.0, 90.0])
        .unwrap();
    assert_eq!(axis.coord_to_pixel(-90.0), 0.5);
    assert!(axis.coord_to_pixel(90.0).is_finite());
    assert!(axis.coord_to_pixel(-90.5).is_finite());
}

#[test]
fn rectilinear_cf_bounds_reject_large_coordinate_gap() {
    let base = 1_000_000_000.0;
    let err = RectilinearAxis::from_centers("x", &[base + 0.05, base + 0.95])
        .unwrap()
        .with_bounds("x", &[base, base + 0.1, base + 0.9, base + 1.0])
        .unwrap_err();
    assert!(
        matches!(err, ZarrError::IrregularGrid { index: 1, .. }),
        "unexpected err: {err:?}"
    );

    // Genuine ULP-level rounding noise at 1e9 with 0.1-wide cells is still accepted.
    let ok = RectilinearAxis::from_centers("x", &[base + 0.05, base + 0.15])
        .unwrap()
        .with_bounds("x", &[base, base + 0.1, base + 0.1 + 5e-7, base + 0.2]);
    assert!(
        ok.is_ok(),
        "expected ULP-level rounding noise to pass: {ok:?}"
    );

    // Float32 bounds sharing an edge differing by 1 f32 ULP are accepted while real gaps fail.
    let edge_f32 = 0.0001_f32;
    let next_f32 = f32::from_bits(edge_f32.to_bits() + 1);
    let ok_f32 = RectilinearAxis::from_centers("x", &[0.00005, 0.00015])
        .unwrap()
        .with_bounds_with_dtype(
            "x",
            &[0.0, edge_f32 as f64, next_f32 as f64, 0.0002],
            SampleType::Float32,
        );
    assert!(
        ok_f32.is_ok(),
        "expected 1-ULP f32 bounds noise to pass: {ok_f32:?}"
    );

    // Float16 bounds sharing an edge at zero differing by 1 f16 subnormal ULP are accepted.
    let sub_f16 = half::f16::from_bits(1).to_f64();
    let ok_f16 = RectilinearAxis::from_centers("x", &[-0.0005, 0.0005])
        .unwrap()
        .with_bounds_with_dtype("x", &[-0.001, 0.0, sub_f16, 0.001], SampleType::Float16);
    assert!(
        ok_f16.is_ok(),
        "expected 1-ULP f16 subnormal bounds noise to pass: {ok_f16:?}"
    );
}

#[tokio::test]
async fn spatial_convention_transform_skips_1d_coordinate_reads() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FailOnReadStore(AtomicUsize);
    impl crate::ZarrStore for FailOnReadStore {
        fn get<'a>(
            &'a self,
            key: &'a str,
        ) -> crate::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.0.fetch_add(1, Ordering::Relaxed);
            let k = key.to_string();
            Box::pin(async move {
                Err(ZarrError::Io {
                    key: k,
                    message: "should not fetch coordinate arrays when spatial:transform is present"
                        .into(),
                })
            })
        }
    }

    let mut nodes = std::collections::BTreeMap::new();
    nodes.insert(
        String::new(),
        crate::ZarrNode::Group(crate::GroupMeta {
            attributes: serde_json::json!({
                "proj:code": "EPSG:4326",
                "spatial:dimensions": ["y", "x"],
                "spatial:shape": [100, 200],
                "spatial:transform_type": "affine",
                "spatial:transform": [0.01, 0.0, -105.0, 0.0, -0.01, 41.0],
                "spatial:registration": "pixel"
            })
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
        }),
    );
    let arr_meta = ArrayMeta::from_v3_value(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1, 64, 100, 200],
        "data_type": "int8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 64, 100, 200]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes"}],
        "fill_value": 0,
        "dimension_names": ["time", "band", "y", "x"]
    }))
    .unwrap();
    nodes.insert(
        "embeddings".into(),
        crate::ZarrNode::Array(arr_meta.clone()),
    );
    let h = crate::ZarrHierarchy::from_v3_nodes(nodes);
    let grp = h.group(None).unwrap();
    let store = FailOnReadStore(AtomicUsize::new(0));
    let geo = resolve_geo(&store, &grp, &arr_meta).await.unwrap();
    assert_eq!(store.0.load(Ordering::Relaxed), 0);
    assert_eq!(geo.crs.epsg, Some(4326));
    assert_eq!((geo.width, geo.height), (200, 100));
    assert!((geo.bounds[0] - (-105.0)).abs() < 1e-12);
    assert!((geo.bounds[1] - 40.0).abs() < 1e-12);
    assert!((geo.bounds[2] - (-103.0)).abs() < 1e-12);
    assert!((geo.bounds[3] - 41.0).abs() < 1e-12);
}

#[tokio::test]
async fn missing_string_chunks_use_declared_storage_fill() {
    let mut store = crate::MemoryStore::new();
    store.insert("color/0", b"tanblu".to_vec());
    let meta = |fill: Option<&str>| {
        ArrayMeta::from_v2_value(
            &serde_json::json!({
                "zarr_format": 2, "shape": [5], "chunks": [2],
                "dtype": "|S3", "fill_value": fill
            }),
            None,
        )
        .unwrap()
    };
    let labels = read_coord_1d_values(&store, "color", &meta(Some("cmVk")))
        .await
        .unwrap();
    let CoordValues::String(labels) = labels else {
        panic!("expected string labels")
    };
    assert_eq!(labels, ["tan", "blu", "red", "red", "red"]);
    assert!(matches!(
        read_coord_1d_values(&store, "color", &meta(None)).await,
        Err(ZarrError::MissingChunk { .. })
    ));
}

#[test]
fn float32_spacing_tolerance_cannot_hide_reversed_or_duplicate_steps() {
    let mut x = [
        128.0,
        128.000_045_776_367_2,
        128.000_030_517_578_13,
        128.000_091_552_734_38,
    ];
    for mid in [x[2], x[1]] {
        x[2] = mid;
        assert!(matches!(
            check_regular_axis_with_dtype("x", &x, SampleType::Float32),
            Err(ZarrError::IrregularGrid { index: 2, .. })
        ));
    }
}

#[tokio::test]
async fn cf_axis_order_controls_geo_selection_and_window_extraction() {
    use cogzilla_raster::{PixelWindow, SampleValue};
    use serde_json::json;
    let store = crate::fixture::ZarrFixtureBuilder::v3()
        .consolidated(true)
        .array_meta(
            "temperature",
            &[3, 2],
            &[3, 2],
            "uint8",
            &["i", "j"],
            json!(0),
            json!({}),
        )
        .array_meta(
            "i",
            &[3],
            &[3],
            "uint8",
            &["i"],
            json!(0),
            json!({"axis":"X"}),
        )
        .array_meta(
            "j",
            &[2],
            &[2],
            "uint8",
            &["j"],
            json!(0),
            json!({"axis":"Y"}),
        )
        .chunk("i", &[0], vec![10, 11, 12])
        .chunk("j", &[0], vec![20, 21])
        .chunk("temperature", &[0, 0], vec![1, 4, 2, 5, 3, 6])
        .build_memory();
    let h = crate::ZarrHierarchy::open(&store).await.unwrap();
    let var = crate::select_variable(&h, None, Some("temperature")).unwrap();
    assert_eq!((var.dims.x_axis, var.dims.y_axis), (0, 1));
    let geo = resolve_geo(&store, &h.group(None).unwrap(), var.meta)
        .await
        .unwrap();
    assert_eq!(geo.bounds, [9.5, 19.5, 12.5, 21.5]);
    let array = crate::ZarrArray::open(&store, "temperature").await.unwrap();
    let window = array
        .read_window(PixelWindow::new(0..3, 0..2).unwrap())
        .await
        .unwrap();
    assert_eq!(window.value(2, 0), Some(SampleValue::U8(3)));
    assert_eq!(window.value(0, 1), Some(SampleValue::U8(4)));
}

#[tokio::test]
async fn coordinates_string_and_array_both_override_spatial_transform() {
    let (h, w) = (60u32, 80u32);
    let (mut lat, mut lon, mut val) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..h {
        for i in 0..w {
            let (i, j) = (f64::from(i), f64::from(j));
            lat.extend((40.0 - 0.05 * j + 0.01 * i).to_le_bytes());
            lon.extend((-110.0 + 0.05 * i + 0.02 * j).to_le_bytes());
            val.extend((i + 100.0 * j).to_le_bytes());
        }
    }
    let shape = [u64::from(h), u64::from(w)];

    for coordinates in [
        serde_json::json!("lat lon"),
        serde_json::json!(["lat", "lon"]),
    ] {
        let mut builder = crate::fixture::ZarrFixtureBuilder::v3().consolidated(true);
        for (name, attrs) in [
            ("lat", serde_json::json!({"standard_name": "latitude"})),
            ("lon", serde_json::json!({"standard_name": "longitude"})),
            (
                "data",
                serde_json::json!({
                    "coordinates": coordinates,
                    "spatial:transform": [0.05, 0, -110, 0, -0.05, 40],
                    "proj:code": "EPSG:4326",
                }),
            ),
        ] {
            builder = builder.array_meta(
                name,
                &shape,
                &shape,
                "float64",
                &["y", "x"],
                serde_json::json!("NaN"),
                attrs,
            );
        }
        let store = builder
            .chunk("lat", &[0, 0], lat.clone())
            .chunk("lon", &[0, 0], lon.clone())
            .chunk("data", &[0, 0], val.clone())
            .build_memory();
        let hierarchy = crate::ZarrHierarchy::open(&store).await.unwrap();
        let group = hierarchy.group(None).unwrap();
        let meta = group.array("data").unwrap();
        let geo = resolve_geo(&store, &group, meta).await.unwrap();

        assert_eq!(geo.grid_type_label(), "curvilinear", "{coordinates}");
        let bounds = geo.wgs84_bounds();
        for (got, want) in bounds.iter().zip([-110.035, 37.02, -104.835, 40.82]) {
            assert!((got - want).abs() < 1e-9, "{coordinates}: {bounds:?}");
        }
        let (col, row) = geo.crs_to_pixel(-107.4, 38.9).unwrap();
        let window = crate::reader::read_chunk_window(&store, "data", meta, 0, 0, w, h)
            .await
            .unwrap();
        let value = window.sample_f64_checked(col as u32, row as u32);
        assert_eq!(value, 3040.0, "{coordinates}");
    }
}

const UNEVEN_0_360: [f64; 9] = [5., 25., 60., 100., 150., 200., 250., 300., 350.];

fn lon_geo(xs: &[f64], x_bounds: Option<Vec<f64>>) -> ZarrGeo {
    let axis = |name: &str, centers, bounds: Option<Vec<f64>>| AxisCoordinates {
        name: name.into(),
        centers,
        dtype: SampleType::Float64,
        bounds: bounds.map(|b| (b, SampleType::Float64)),
    };
    derive_1d_geo(
        geo_crs(),
        axis("x", xs, x_bounds),
        axis("y", &[-10., 0., 15.], None),
    )
    .unwrap()
}

fn x_axis(geo: &ZarrGeo) -> &RectilinearAxis {
    match &geo.grid {
        ZarrGrid::Rectilinear1D(rect) => &rect.x,
        other => panic!("expected a rectilinear grid, got {other:?}"),
    }
}

/// CF bounds as `cf_xarray` and similar tools guess them: extrapolated from the end spacings.
fn guessed_bounds(xs: &[f64]) -> Vec<f64> {
    let axis = RectilinearAxis::from_centers("x", xs).unwrap();
    (0..xs.len())
        .flat_map(|i| [axis.edge(i), axis.edge(i + 1)])
        .collect()
}

#[test]
fn uneven_global_longitudes_meet_at_the_circular_midpoint_3281() {
    let reversed = |xs: &[f64]| xs.iter().rev().copied().collect::<Vec<_>>();
    let shifted = [-180., -165., -140., -90., -20., 40., 100., 150., 168.];
    let mut axes: Vec<Vec<f64>> = vec![UNEVEN_0_360.to_vec(), shifted.to_vec()];
    axes.extend([reversed(&UNEVEN_0_360), reversed(&shifted)]);
    // Evenly spaced, but one more step does not close the turn.
    axes.push((0..8).map(|i| f64::from(i) * 50.).collect());
    for xs in &axes {
        for bounds in [None, Some(guessed_bounds(xs))] {
            let geo = lon_geo(xs, bounds.clone());
            let axis = x_axis(&geo);
            assert!(axis.is_periodic(), "{xs:?}");
            assert_eq!(axis.max_val - axis.min_val, 360., "{xs:?}");
            let (lo, hi) = if axis.ascending {
                (xs[0], xs[xs.len() - 1])
            } else {
                (xs[xs.len() - 1], xs[0])
            };
            assert_eq!(axis.min_val, 0.5 * (lo + hi - 360.), "{xs:?}");
            assert_eq!(geo.bounds, [-180., -15., 180., 22.5]);

            // Nearest matches the smallest circular distance, whichever turn is requested.
            for i in 0..7200 {
                let lon = -180. + 0.05 * (f64::from(i) + 0.37);
                let distance = |x: f64| {
                    let d = (x - lon).rem_euclid(360.);
                    d.min(360. - d)
                };
                let nearest = (0..xs.len())
                    .min_by(|&a, &b| distance(xs[a]).total_cmp(&distance(xs[b])))
                    .unwrap();
                for turn in [0., 360.] {
                    let col = geo.crs_to_pixel(lon + turn, 0.).unwrap().0;
                    assert_eq!(col.floor(), nearest as f64, "{lon}+{turn} on {xs:?}");
                }
            }
        }
    }
}

#[test]
fn seam_interpolation_is_linear_between_last_and_first_center_3281() {
    for descending in [false, true] {
        let mut xs = UNEVEN_0_360.to_vec();
        if descending {
            xs.reverse();
        }
        let geo = lon_geo(&xs, None);
        let n = xs.len() as f64;
        let topology = geo.x_topology();
        assert_eq!(topology.unique_samples(), Some(xs.len()));
        for (lon, t) in [(-10., 0.), (-7., 0.2), (-2.5, 0.5), (-1., 0.6), (5., 1.)] {
            // `t` runs from the center at 350° to the one at 5°.
            let from_350 = if descending { 0.5 - t } else { n - 0.5 + t };
            let got = geo.crs_to_pixel(lon, 0.).unwrap().0;
            let delta = topology.local_delta(from_350.rem_euclid(n), got);
            assert!(
                delta.abs() < 1e-12 || (delta.abs() - n).abs() < 1e-12,
                "{lon}: {got}"
            );
        }
    }
}

#[test]
fn regional_and_antimeridian_centred_axes_stay_bounded_3281() {
    for xs in [
        &[150., 170., 210.][..],
        &[150., 180., 220.],
        &[10., 40., 100., 200.],
    ] {
        let mut xs = xs.to_vec();
        for _ in 0..2 {
            let plain = RectilinearAxis::from_centers("x", &xs).unwrap();
            let geo = lon_geo(&xs, None);
            assert!(!x_axis(&geo).is_periodic(), "{xs:?}");
            assert_eq!(geo.x_topology(), AxisTopology::Bounded, "{xs:?}");
            assert_eq!(
                (x_axis(&geo).edge_lo, x_axis(&geo).edge_hi),
                (plain.edge_lo, plain.edge_hi)
            );
            xs.reverse();
        }
    }
    // Longitudes outside a Pacific grid must not reach its opposite end.
    let geo = lon_geo(&[150., 170., 210.], None);
    assert!(geo.crs_to_pixel(0., 0.).unwrap().0 > 3.);
    assert_eq!(geo.crs_to_pixel(-150., 0.).unwrap().0, 2.5);

    // Declared bounds that leave a gap are authoritative.
    let bounds = vec![0., 100., 100., 200., 200., 340.];
    assert!(!x_axis(&lon_geo(&[60., 120., 330.], Some(bounds))).is_periodic());

    // An even global axis centred on ±180° keeps the half-cell clamp (#862), here next to uneven
    // latitudes that make the grid rectilinear.
    let even: Vec<f64> = (0..36).map(|i| -180. + 10. * f64::from(i)).collect();
    let geo = lon_geo(&even, None);
    assert!(!x_axis(&geo).is_periodic());
    assert_eq!(geo.crs_to_pixel(178., 0.).unwrap().0.floor(), 35.);
}

#[test]
fn duplicate_longitude_endpoint_counts_once_3281() {
    let xs = [0., 60., 100., 200., 340., 360.];
    for bounds in [None, Some(guessed_bounds(&xs))] {
        let geo = lon_geo(&xs, bounds);
        let axis = x_axis(&geo);
        assert_eq!((axis.min_val, axis.max_val), (-10., 350.));
        assert_eq!(axis.cell_count(), 5);
        assert_eq!(geo.x_topology().unique_samples(), Some(5));
        for (lon, col) in [(-25., 4.), (-9., 0.), (0., 0.), (355., 0.), (345., 4.)] {
            assert_eq!(geo.crs_to_pixel(lon, 0.).unwrap().0.floor(), col, "{lon}");
        }
    }
}

#[test]
fn cell_coordinates_are_linear_between_edges_3281() {
    // Centers sit off the middle of their declared cells.
    let xs = [1., 4., 7., 20.];
    let declared = vec![0., 2., 2., 6., 6., 16., 16., 21.];
    for descending in [false, true] {
        for bounds in [None, Some(declared.clone())] {
            let (mut xs, mut bounds) = (xs.to_vec(), bounds);
            if descending {
                xs.reverse();
                bounds.iter_mut().for_each(|b| b.reverse());
            }
            let mut axis = RectilinearAxis::from_centers("x", &xs).unwrap();
            if let Some(bounds) = &bounds {
                axis = axis.with_bounds("x", bounds).unwrap();
            }
            for i in 0..4 {
                let (a, b) = (axis.edge(i), axis.edge(i + 1));
                for t in [0., 0.02, 0.5, 0.75] {
                    let (x, pos) = (a + t * (b - a), i as f64 + t);
                    assert!((axis.coord_to_cell(x) - pos).abs() < 1e-12, "{x}");
                    assert!((axis.cell_to_coord(pos) - x).abs() < 1e-12, "{pos}");
                }
                // Resampling still addresses sample centers.
                assert_eq!(axis.coord_to_pixel(xs[i]), i as f64 + 0.5);
            }
        }
    }
    // One turn is a whole number of cells, in either direction.
    for (descending, sign) in [(false, 1.), (true, -1.)] {
        let mut xs = UNEVEN_0_360.to_vec();
        if descending {
            xs.reverse();
        }
        let geo = lon_geo(&xs, None);
        let axis = x_axis(&geo);
        for lon in [-6., -2.5, 0., 100., 357.] {
            let turn = axis.coord_to_cell(lon + 360.) - axis.coord_to_cell(lon);
            assert!((turn - 9. * sign).abs() < 1e-12, "{lon}");
            let back = axis.cell_to_coord(axis.coord_to_cell(lon));
            assert!((back - lon).abs() < 1e-12, "{lon}: {back}");
        }
    }
}

#[test]
fn coarse_end_spacing_does_not_close_a_regional_axis_3281() {
    // The last spacing extrapolates to 390°, yet nothing says that 270° and 0° are neighbours.
    let xs = [0., 10., 20., 30., 270.];
    for descending in [false, true] {
        let mut xs = xs.to_vec();
        if descending {
            xs.reverse();
        }
        let geo = lon_geo(&xs, None);
        let axis = x_axis(&geo);
        assert!(!axis.is_periodic());
        assert_eq!(geo.x_topology(), AxisTopology::Bounded);
        // The last cell stops at the circular midpoint instead of overlapping the first.
        assert_eq!((axis.min_val, axis.max_val), (-5., 315.));
        let inside = |lon: f64| {
            let col = geo.crs_to_pixel(lon, 0.).unwrap().0;
            (0. ..5.).contains(&col).then(|| xs[col.floor() as usize])
        };
        for (lon, want) in [
            (-4., Some(0.)),
            (4., Some(0.)),
            (270., Some(270.)),
            (-90., Some(270.)),
            (-46., Some(270.)),
            (-44., None),
            (-6., None),
            (340., None),
        ] {
            assert_eq!(inside(lon), want, "{lon}");
        }
        for pos in [0., 0.25, 0.5, 2., 4.75, 5.] {
            let back = axis.coord_to_pixel(axis.pixel_to_coord(pos));
            assert!((back - pos).abs() < 1e-12, "{pos}: {back}");
        }
        // Bounds that declare the overlap do close the turn.
        let bounds = guessed_bounds(&xs);
        assert!(x_axis(&lon_geo(&xs, Some(bounds))).is_periodic());
    }
    // Finely spaced ends with a gap like the typical spacing are global.
    let xs = [1., 3., 20., 80., 140., 200., 260., 320., 340., 355.];
    assert!(x_axis(&lon_geo(&xs, None)).is_periodic());
}

/// `UNEVEN_0_360`-like centers whose declared bounds start at 0° and overlap by 15°.
const DECLARED: [f64; 9] = [5., 15., 60., 100., 150., 200., 250., 300., 350.];
const DECLARED_EDGES: [f64; 10] = [0., 10., 37.5, 80., 125., 175., 225., 275., 325., 375.];

#[test]
fn declared_bounds_own_their_cells_across_the_seam_3281() {
    for descending in [false, true] {
        let (mut xs, mut edges) = (DECLARED.to_vec(), DECLARED_EDGES.to_vec());
        if descending {
            xs.reverse();
            edges.reverse();
        }
        let bounds = edges.windows(2).flatten().copied().collect();
        let geo = lon_geo(&xs, Some(bounds));
        let axis = x_axis(&geo);
        assert!(axis.is_periodic());
        // The seam stays at the declared 0° instead of the midpoint at -2.5°.
        assert_eq!((axis.min_val, axis.max_val), (0., 360.));
        // -1° is nearer to 5° but declared as part of the 350° cell.
        for (lon, want) in [(-1., 350.), (359., 350.), (0.5, 5.), (360.5, 5.)] {
            let col = geo.crs_to_pixel(lon, 0.).unwrap().0.floor() as usize;
            assert_eq!(xs[col], want, "{lon}");
            let cell = axis.coord_to_cell(lon).rem_euclid(9.).floor() as usize;
            assert_eq!(xs[cell], want, "{lon}");
        }
        // Pixel and cell coordinates agree on edges, across the seam and a turn away.
        edges.retain(|&edge| edge < 360.);
        edges.extend([-360., 360., 720.]);
        for &edge in &edges {
            let (pixel, cell) = (axis.coord_to_pixel(edge), axis.coord_to_cell(edge));
            assert!((pixel - cell).abs() < 1e-12, "{edge}: {pixel} vs {cell}");
        }
        for lon in [-10., -1., -1e-9, 0., 1e-9, 3., 200., 359.5, 365.] {
            let pos = axis.coord_to_pixel(lon);
            let step = axis.coord_to_pixel(lon + 1e-6) - pos;
            assert!(step.abs() < 1e-6, "{lon}: jump of {step}");
            assert!((axis.pixel_to_coord(pos) - lon).abs() < 1e-9, "{lon}");
            let turn = (axis.coord_to_pixel(lon + 360.) - pos).abs();
            assert!((turn - 9.).abs() < 1e-9, "{lon}");
        }
    }
}

#[test]
fn duplicate_endpoint_with_full_width_bounds_counts_once_3281() {
    let xs = [0., 90., 270., 360.];
    let edges = [0., 45., 180., 315., 360.];
    for descending in [false, true] {
        let (mut xs, mut edges) = (xs.to_vec(), edges.to_vec());
        if descending {
            xs.reverse();
            edges.reverse();
        }
        let bounds = edges.windows(2).flatten().copied().collect();
        let geo = lon_geo(&xs, Some(bounds));
        let axis = x_axis(&geo);
        assert_eq!(axis.max_val - axis.min_val, 360.);
        assert_eq!(axis.cell_count(), 3);
        assert_eq!(geo.x_topology().unique_samples(), Some(3));
        for lon in [350., -10., 0., 10., 100., 300., 320.] {
            let sample = geo.crs_to_pixel(lon, 0.).unwrap().0.floor();
            let cell = axis.coord_to_cell(lon).rem_euclid(3.).floor();
            assert_eq!(sample, cell, "{lon}");
            let want = if (45. ..315.).contains(&lon) {
                f64::from(u8::from((lon < 180.) == descending)) + 1.
            } else {
                0.
            };
            assert_eq!(sample, want, "{lon}");
        }
    }
}

#[test]
fn two_sample_duplicate_endpoint_is_one_global_cell_3281() {
    for xs in [[0., 360.], [360., 0.], [-180., 180.]] {
        for bounds in [None, Some(guessed_bounds(&xs))] {
            let geo = lon_geo(&xs, bounds);
            let axis = x_axis(&geo);
            assert_eq!(axis.max_val - axis.min_val, 360., "{xs:?}");
            assert_eq!(axis.cell_count(), 1);
            assert_eq!(geo.x_topology().unique_samples(), Some(1));
            assert!(axis.uneven_edges().is_empty());
            for lon in [-180., -90., 0., 90., 179., 180., 270., 360.] {
                let col = geo.crs_to_pixel(lon, 0.).unwrap().0;
                assert!((0. ..1.).contains(&col), "{xs:?} {lon}: {col}");
            }
        }
    }
}

#[test]
fn declared_longitude_gap_rejects_samples_in_gap_and_near_duplicate_keeps_sample_3281() {
    // P1: declared edges [0, 100, 200, 340] leave a 20 deg gap [340, 360]; lon_domain must not
    // classify the axis as global or clamp -10 deg (350 deg) onto the last column.
    let mut x_gap = RectilinearAxis::from_centers("lon", &[60.0, 120.0, 330.0])
        .unwrap()
        .with_bounds("lon", &[0.0, 100.0, 100.0, 200.0, 200.0, 340.0])
        .unwrap();
    x_gap.close_longitude_seam();
    assert!(!x_gap.is_periodic());
    let y = RectilinearAxis::from_centers("lat", &[-10.0, 10.0]).unwrap();
    let geo_gap = ZarrGeo {
        crs: geo_crs(),
        grid: ZarrGrid::Rectilinear1D(RectilinearGrid { x: x_gap, y }),
        width: 3,
        height: 2,
        bounds: [0.0, -20.0, 340.0, 20.0],
        x_dim: "lon".into(),
        y_dim: "lat".into(),
        lon_0_360: true,
        lon_wrap_shift: 0,
    };
    assert!(
        geo_gap.lon_domain().global_extent().is_none(),
        "declared gap must not be classified as global: {:?}",
        geo_gap.lon_domain()
    );
    let (col_gap, _) = geo_gap.lonlat_to_pixel(-10.0, 0.0).unwrap();
    assert!(
        !(0.0..3.0).contains(&col_gap),
        "lon -10 deg lies in declared gap [340, 360], got col {col_gap}"
    );

    // Small declared gap [0, 100, 200, 359.95] (0.05 deg gap > float32 roundoff): stays non-periodic
    // and rejects -0.025 deg in the gap.
    let mut x_small_gap = RectilinearAxis::from_centers("lon", &[60.0, 120.0, 330.0])
        .unwrap()
        .with_bounds("lon", &[0.0, 100.0, 100.0, 200.0, 200.0, 359.95])
        .unwrap();
    x_small_gap.close_longitude_seam();
    assert!(!x_small_gap.is_periodic());
    let y2 = RectilinearAxis::from_centers("lat", &[-10.0, 10.0]).unwrap();
    let geo_small_gap = ZarrGeo {
        crs: geo_crs(),
        grid: ZarrGrid::Rectilinear1D(RectilinearGrid {
            x: x_small_gap,
            y: y2,
        }),
        width: 3,
        height: 2,
        bounds: [0.0, -20.0, 359.95, 20.0],
        x_dim: "lon".into(),
        y_dim: "lat".into(),
        lon_0_360: true,
        lon_wrap_shift: 0,
    };
    assert!(geo_small_gap.lon_domain().global_extent().is_none());
    let (col_small_gap, _) = geo_small_gap.lonlat_to_pixel(-0.025, 0.0).unwrap();
    assert!(
        !(0.0..3.0).contains(&col_small_gap),
        "lon -0.025 deg lies in declared gap [359.95, 360], got col {col_small_gap}"
    );

    // Slightly oversized declared extent whose final cell sits past 360 must not collapse to zero width.
    let mut x_tiny_end = RectilinearAxis::from_centers("lon", &[60.0, 120.0, 360.000_05])
        .unwrap()
        .with_bounds("lon", &[0.0, 100.0, 100.0, 360.0, 360.0, 360.000_1])
        .unwrap();
    x_tiny_end.close_longitude_seam();
    assert!(!x_tiny_end.is_periodic());
    assert!((x_tiny_end.edge(3) - 360.000_1).abs() < 1e-12);
    let geo_tiny_end = ZarrGeo {
        crs: geo_crs(),
        grid: ZarrGrid::Rectilinear1D(RectilinearGrid {
            x: x_tiny_end,
            y: RectilinearAxis::from_centers("lat", &[-10.0, 10.0]).unwrap(),
        }),
        width: 3,
        height: 2,
        bounds: [0.0, -20.0, 360.000_1, 20.0],
        x_dim: "lon".into(),
        y_dim: "lat".into(),
        lon_0_360: true,
        lon_wrap_shift: 0,
    };
    assert_eq!(geo_tiny_end.x_topology(), AxisTopology::Bounded);

    // P2: near-duplicate [0, 90, 180, 359.99] must keep all 4 distinct samples (not merge 359.99 into 0).
    let mut x_near = RectilinearAxis::from_centers("lon", &[0.0, 90.0, 180.0, 359.99]).unwrap();
    x_near.close_longitude_seam();
    assert!(x_near.is_periodic());
    assert_eq!(x_near.cell_count(), 4);
}

fn rotated_crs(pole_lat: f64, pole_lon: f64, grid_lon: f64) -> ZarrCrs {
    ZarrCrs {
        model: CrsModel::new(cogzilla_proj::Projection::RotatedPole(
            cogzilla_proj::RotatedPole::new(pole_lat, pole_lon, grid_lon),
        )),
        epsg: None,
        description: "CF:rotated_latitude_longitude".into(),
    }
}

/// Regular (`uneven = false`) or rectilinear 4×4 grid whose outer edges are `x` and `y`.
fn rotated_geo(crs: ZarrCrs, x: [f64; 2], y: [f64; 2], uneven: bool) -> ZarrGeo {
    let t: [f64; 4] = if uneven {
        [0.1, 0.25, 0.6, 0.9]
    } else {
        [0.125, 0.375, 0.625, 0.875]
    };
    let centers = |[a, b]: [f64; 2]| t.map(|t| a + (b - a) * t);
    let bounds = |[a, b]: [f64; 2]| {
        let e = if uneven {
            [0.0, 0.2, 0.4, 0.75, 1.0]
        } else {
            [0.0, 0.25, 0.5, 0.75, 1.0]
        };
        e.windows(2)
            .flat_map(|e| [a + (b - a) * e[0], a + (b - a) * e[1]])
            .collect::<Vec<_>>()
    };
    let (xs, ys) = (centers(x), centers(y));
    let axis = |name: &str, centers, edges: Option<Vec<f64>>| AxisCoordinates {
        name: name.into(),
        centers,
        dtype: SampleType::Float64,
        bounds: edges.map(|e| (e, SampleType::Float64)),
    };
    let geo = derive_1d_geo(
        crs,
        axis("rlon", &xs, uneven.then(|| bounds(x))),
        axis("rlat", &ys, uneven.then(|| bounds(y))),
    )
    .unwrap();
    assert_eq!(geo.is_regular(), !uneven);
    geo
}

fn assert_close(got: [f64; 4], want: [f64; 4]) {
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-9, "{got:?} != {want:?}");
    }
}

#[test]
fn rotated_native_bounds_stay_rotated_across_180_3278() {
    let geo = derive_regular_geo(
        rotated_crs(45.0, 0.0, 0.0),
        "rlon".into(),
        &[179.0, 181.0],
        "rlat".into(),
        &[-1.0, 1.0],
    )
    .unwrap();
    assert!(geo.lon_0_360);
    assert_close(geo.bounds, [178.0, -2.0, 182.0, 2.0]);
    let rect = rotated_geo(
        rotated_crs(45.0, 0.0, 0.0),
        [178.0, 182.0],
        [-2.0, 2.0],
        true,
    );
    assert_close(rect.bounds, [178.0, -2.0, 182.0, 2.0]);
}

#[tokio::test]
async fn spatial_transform_rotated_bounds_stay_rotated_across_180_3278() {
    let store = crate::fixture::ZarrFixtureBuilder::v3()
        .array_meta(
            "data",
            &[2, 2],
            &[2, 2],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({
                "spatial:transform": [2.0, 0.0, 178.0, 0.0, 2.0, -2.0],
                "grid_mapping": "crs",
            }),
        )
        .array_meta(
            "crs",
            &[1],
            &[1],
            "int32",
            &["c"],
            serde_json::json!(0),
            serde_json::json!({
                "grid_mapping_name": "rotated_latitude_longitude",
                "grid_north_pole_latitude": 45.0,
                "grid_north_pole_longitude": 0.0,
                "north_pole_grid_longitude": 0.0,
            }),
        )
        .build_memory();
    let hierarchy = crate::ZarrHierarchy::open(&store).await.unwrap();
    let group = hierarchy.group(None).unwrap();
    let meta = group.array("data").unwrap();
    let geo = resolve_geo(&store, &group, meta).await.unwrap();
    assert!(geo.lon_0_360 && geo.lon_wrap_shift > 0);
    assert_close(geo.bounds, [178.0, -2.0, 182.0, 2.0]);
}

#[test]
fn rotated_grids_enclose_poles_across_longitude_turns_3278() {
    for (pole_lat, pole_lon, grid_lon) in [
        (45.0, 0.0, 0.0),
        (39.25, -162.0, 0.0),
        (30.0, 70.0, 115.0),
        (-35.0, 10.0, -180.0),
    ] {
        for (geo_pole, sign) in [(90.0, 1.0), (-90.0, -1.0)] {
            let crs = rotated_crs(pole_lat, pole_lon, grid_lon);
            let (rx, ry) = crs.model.from_lonlat_deg_raw(0.0, geo_pole);
            for turn in [-360.0, 0.0, 360.0] {
                for uneven in [false, true] {
                    let x = [rx + turn - 1.5, rx + turn + 0.5];
                    let geo = rotated_geo(crs.clone(), x, [ry - 0.5, ry + 1.0], uneven);
                    let [w, s, e, n] = geo.wgs84_bounds();
                    let case = format!("{pole_lat} {pole_lon} {grid_lon} {x:?} {uneven}");
                    assert_eq!([w, e], [-180.0, 180.0], "{case}");
                    assert_eq!(if sign > 0.0 { n } else { s }, geo_pole, "{case}");
                }
            }
        }
    }
}

#[test]
fn rotated_grid_across_antimeridian_without_pole_stays_regional_3278() {
    for uneven in [false, true] {
        let geo = rotated_geo(
            rotated_crs(45.0, 0.0, 0.0),
            [178.0, 182.0],
            [-2.0, 2.0],
            uneven,
        );
        let [_, s, _, n] = geo.wgs84_bounds();
        assert!((s - -47.0).abs() < 1e-6, "{s}");
        assert!(n < -42.0, "{n}");
    }
}

#[test]
fn issue_3278_south_pole_repro() {
    let geo = derive_regular_geo(
        rotated_crs(45.0, 0.0, 0.0),
        "rlon".into(),
        &[179.0, 180.0],
        "rlat".into(),
        &[-44.99, -44.0],
    )
    .unwrap();
    let [w, s, e, _] = geo.wgs84_bounds();
    assert_eq!([w, s, e], [-180.0, -90.0, 180.0]);
}

#[tokio::test]
async fn curvilinear_rotated_grid_encloses_pole_across_turns_3278() {
    let (w, h) = (4usize, 4usize);
    for turn in [-360.0, 0.0, 360.0] {
        // The south pole of this grid is at rotated (±180°, -45°).
        let (mut lon, mut lat) = (Vec::new(), Vec::new());
        for row in 0..h {
            for col in 0..w {
                lon.push(turn + 178.5 + col as f64);
                lat.push(-46.5 + row as f64);
            }
        }
        let mut builder = crate::fixture::ZarrFixtureBuilder::v3().array_meta(
            "crs",
            &[1],
            &[1],
            "int32",
            &["c"],
            serde_json::json!(0),
            serde_json::json!({
                "grid_mapping_name": "rotated_latitude_longitude",
                "grid_north_pole_latitude": 45.0,
                "grid_north_pole_longitude": 0.0,
                "north_pole_grid_longitude": 0.0,
            }),
        );
        for (name, attrs) in [
            ("lon", serde_json::json!({})),
            ("lat", serde_json::json!({})),
            (
                "data",
                serde_json::json!({"coordinates": "lat lon", "grid_mapping": "crs"}),
            ),
        ] {
            builder = builder.array_meta(
                name,
                &[h as u64, w as u64],
                &[h as u64, w as u64],
                "float64",
                &["y", "x"],
                serde_json::json!("NaN"),
                attrs,
            );
        }
        let store = builder
            .chunk(
                "lon",
                &[0, 0],
                lon.iter()
                    .flat_map(|v| f64::to_le_bytes(*v))
                    .collect::<Vec<_>>(),
            )
            .chunk(
                "lat",
                &[0, 0],
                lat.iter()
                    .flat_map(|v| f64::to_le_bytes(*v))
                    .collect::<Vec<_>>(),
            )
            .build_memory();
        let hierarchy = crate::ZarrHierarchy::open(&store).await.unwrap();
        let group = hierarchy.group(None).unwrap();
        let geo = resolve_geo(&store, &group, group.array("data").unwrap())
            .await
            .unwrap();
        assert_eq!(geo.grid_type_label(), "curvilinear");
        let [w, s, e, _] = geo.wgs84_bounds();
        assert_eq!([w, s, e], [-180.0, -90.0, 180.0], "{turn}");
    }
}

#[test]
fn rotated_pole_on_geographic_pole_is_not_enclosed_by_a_wedge_3278() {
    let geo = rotated_geo(
        rotated_crs(90.0, 0.0, 0.0),
        [10.0, 20.0],
        [80.0, 90.0],
        false,
    );
    let [w, _, e, n] = geo.wgs84_bounds();
    assert!(e - w < 180.0, "{w} {e}");
    assert_eq!(n, 90.0);
}

/// Resolve a `w`×`h` curvilinear grid with rotated-pole coordinates `lon`/`lat`.
async fn curvilinear_rotated_geo(
    pole: (f64, f64),
    (w, h): (usize, usize),
    lon: impl Fn(usize) -> f64,
    lat: impl Fn(usize) -> f64,
) -> ZarrGeo {
    let mut builder = crate::fixture::ZarrFixtureBuilder::v3().array_meta(
        "crs",
        &[1],
        &[1],
        "int32",
        &["c"],
        serde_json::json!(0),
        serde_json::json!({
            "grid_mapping_name": "rotated_latitude_longitude",
            "grid_north_pole_latitude": pole.0,
            "grid_north_pole_longitude": pole.1,
            "north_pole_grid_longitude": 0.0,
        }),
    );
    for (name, attrs) in [
        ("lon", serde_json::json!({})),
        ("lat", serde_json::json!({})),
        (
            "data",
            serde_json::json!({"coordinates": "lat lon", "grid_mapping": "crs"}),
        ),
    ] {
        builder = builder.array_meta(
            name,
            &[h as u64, w as u64],
            &[h as u64, w as u64],
            "float64",
            &["y", "x"],
            serde_json::json!("NaN"),
            attrs,
        );
    }
    let bytes = |f: &dyn Fn(usize) -> f64| {
        (0..w * h)
            .flat_map(|i| f(i).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let store = builder
        .chunk("lon", &[0, 0], bytes(&|i| lon(i % w)))
        .chunk("lat", &[0, 0], bytes(&|i| lat(i / w)))
        .build_memory();
    let hierarchy = crate::ZarrHierarchy::open(&store).await.unwrap();
    let group = hierarchy.group(None).unwrap();
    let geo = resolve_geo(&store, &group, group.array("data").unwrap())
        .await
        .unwrap();
    assert_eq!(geo.grid_type_label(), "curvilinear");
    geo
}

#[tokio::test]
async fn curvilinear_rotated_pole_search_is_bounded_for_huge_longitudes_3278() {
    // Adding 360 to 1e20 does not change it; the second grid spans millions of degrees.
    for (origin, step) in [(1e20, 0.0), (1e20, 65536.0), (0.0, 1e7)] {
        let geo = curvilinear_rotated_geo(
            (45.0, 0.0),
            (4, 4),
            |col| origin + step * col as f64,
            |row| -46.5 + row as f64,
        )
        .await;
        let _ = geo.wgs84_bounds();
    }
}

#[tokio::test]
async fn curvilinear_rotated_pole_on_the_edge_keeps_longitudes_3278() {
    // Cell edges [180, 184] × [-45, -41], with the south pole on the corner.
    let geo = curvilinear_rotated_geo(
        (45.0, 90.0),
        (4, 4),
        |col| 180.5 + col as f64,
        |row| -44.5 + row as f64,
    )
    .await;
    let [w, s, e, _] = geo.wgs84_bounds();
    assert_eq!(s, -90.0);
    assert!(e - w < 180.0, "{w} {e}");
}

#[tokio::test]
async fn coincident_pole_wedges_keep_their_longitude_span_3278() {
    for (pole, y, want) in [
        ((90.0, -180.0), [80.0, 90.0], [-5.0, 80.0, 5.0, 90.0]),
        ((90.0, -180.0), [-90.0, -80.0], [-5.0, -90.0, 5.0, -80.0]),
    ] {
        for uneven in [false, true] {
            let geo = rotated_geo(rotated_crs(pole.0, pole.1, 0.0), [-5.0, 5.0], y, uneven);
            let got = geo.wgs84_bounds();
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-6, "{got:?} != {want:?}");
            }
        }
        let curv = curvilinear_rotated_geo(
            pole,
            (5, 5),
            |col| -4.0 + 2.0 * col as f64,
            |row| y[0] + 1.0 + 2.0 * row as f64,
        )
        .await;
        let got = curv.wgs84_bounds();
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "curvilinear {got:?} != {want:?}");
        }
    }
}

#[test]
fn rotated_pole_on_a_corner_extends_latitude_only_3278() {
    for uneven in [false, true] {
        let geo = rotated_geo(
            rotated_crs(45.0, 0.0, 0.0),
            [180.0, 181.0],
            [-45.0, -44.0],
            uneven,
        );
        let [w, s, e, _] = geo.wgs84_bounds();
        assert_eq!(s, -90.0);
        assert!(e - w < 180.0, "{w} {e}");
    }
}

#[tokio::test]
async fn curvilinear_huge_longitude_stride_subdivision_is_bounded_3278() {
    let geo = curvilinear_rotated_geo(
        (90.0, -180.0),
        (4, 4),
        |col| 515_396_101_769.805_1 * col as f64,
        |row| 86.5 + row as f64,
    )
    .await;
    let [w, s, e, n] = geo.wgs84_bounds();
    assert_eq!([w, e], [-180.0, 180.0]);
    assert!(s.is_finite() && n == 90.0, "{s}..{n}");
}

#[test]
fn float32_tight_nonuniform_coords_are_not_classified_as_regular_3092() {
    let step_ulp = 2.0_f32.powi(-17);
    let asc: Vec<f64> = [0.0_f32, 1.0, 5.0]
        .into_iter()
        .map(|k| (-100.0_f32 + k * step_ulp) as f64)
        .collect();
    let mut desc = asc.clone();
    desc.reverse();

    assert!(
        check_regular_axis_with_dtype("x", &asc, SampleType::Float32).is_err(),
        "non-uniform Float32 ascending coords must not pass regularity check"
    );
    assert!(
        check_regular_axis_with_dtype("x", &desc, SampleType::Float32).is_err(),
        "non-uniform Float32 descending coords must not pass regularity check"
    );

    // Same guard for tight Float64 spacing below the 1e-9 absolute term.
    let f64_nonuniform = [0.0_f64, 1e-10, 5e-10];
    assert!(
        check_regular_axis_with_dtype("x", &f64_nonuniform, SampleType::Float64).is_err(),
        "non-uniform tight Float64 coords must not pass regularity check"
    );
}
