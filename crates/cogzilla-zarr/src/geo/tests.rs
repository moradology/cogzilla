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
