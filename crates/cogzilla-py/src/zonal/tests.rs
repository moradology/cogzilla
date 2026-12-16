use pyo3::types::{PyBytes, PyString};

use super::*;
use crate::readers::open_cog;

/// Build a valid uncompressed single-band uint8 EPSG:4326 GeoTIFF covering `[0, 0, w, h]`.
fn make_geotiff(width: u32, height: u32, fill: u8) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(width, height)
        .bounds([0.0, 0.0, width as f64, height as f64])
        .build_u8_planes(&[vec![fill; (width * height) as usize]])
}

#[test]
fn zonal_stats_uses_reader_runtime_unless_overridden() {
    Python::initialize();
    Python::attach(|py| {
        let context = || PyContext {
            inner: crate::context::ContextInner::new(8, None, 0, false).unwrap(),
        };
        let inherited = context();
        let other = context();
        let bytes = PyBytes::new(py, &make_geotiff(8, 8, 42));
        let ds = open_cog(py, bytes.as_any(), Some(&inherited)).unwrap();
        let zones = r#"{"type":"Polygon","coordinates":[[[1,1],[4,1],[4,4],[1,4],[1,1]]]}"#;
        let free = pyo3::wrap_pyfunction!(zonal_stats, py).unwrap();

        // Only the runtime selected for the call will refresh its simulated stale PID.
        inherited.inner.simulate_fork_pid();
        free.call1((ds.bind(py), zones)).unwrap();
        assert_eq!(inherited.inner.runtime.owner_pid(), std::process::id());

        inherited.inner.simulate_fork_pid();
        other.inner.simulate_fork_pid();
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs
            .set_item("ctx", Py::new(py, other.clone()).unwrap())
            .unwrap();
        ds.bind(py)
            .call_method("zonal_stats", (zones,), Some(&kwargs))
            .unwrap();
        assert_eq!(other.inner.runtime.owner_pid(), std::process::id());
        assert_ne!(inherited.inner.runtime.owner_pid(), std::process::id());

        ds.bind(py).call_method1("zonal_stats", (zones,)).unwrap();
        assert_eq!(inherited.inner.runtime.owner_pid(), std::process::id());
    });
}

#[test]
fn zonal_stats_honours_exact_and_resample() {
    Python::initialize();
    let raw_tif = make_geotiff(16, 16, 50);
    // Right trapezoid covering [0, 0, 16, 16] with top edge [10.3, 16.0]:
    // exact area = 0.5 * (16.0 + 5.7) * 16.0 = 173.6 px (strictly fractional),
    // while pixel-center containment returns an integer count.
    let geojson = r#"{
            "type": "Feature",
            "id": "tri",
            "properties": {},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [16.0, 0.0], [16.0, 16.0], [10.3, 16.0], [0.0, 0.0]]]
            }
        }"#;

    Python::attach(|py| {
        let bytes = PyBytes::new(py, &raw_tif);
        let ds = open_cog(py, bytes.as_any(), None).unwrap();
        let zones = PyString::new(py, geojson);

        let exact_tbl = zonal_stats(
            py,
            ds.bind(py).as_any(),
            zones.as_any(),
            Some(vec!["count".to_string(), "mean".to_string()]),
            true,
            None,
            None,
            false,
            None,
            16,
            None,
            None,
            Some("nearest"),
            None,
            None,
        )
        .unwrap();
        let approx_tbl = zonal_stats(
            py,
            ds.bind(py).as_any(),
            zones.as_any(),
            Some(vec!["count".to_string(), "mean".to_string()]),
            false,
            None,
            None,
            false,
            None,
            16,
            None,
            None,
            Some("bilinear"),
            None,
            None,
        )
        .unwrap();

        let exact_count = exact_tbl.rows[0]["count"].as_f64().unwrap();
        let approx_count = approx_tbl.rows[0]["count"].as_f64().unwrap();
        // Exact coverage on a skewed triangle has fractional area; pixel-center count is an integer.
        assert!(
            (exact_count - approx_count).abs() > 0.1,
            "expected exact ({exact_count}) and non-exact ({approx_count}) counts to differ"
        );
        assert!(
            (approx_count - approx_count.round()).abs() < 1e-9,
            "non-exact pixel-center count should be an integer, got {approx_count}"
        );

        // Invalid resample mode must raise ValueError rather than being silently ignored.
        let bad_resample = zonal_stats(
            py,
            ds.bind(py).as_any(),
            zones.as_any(),
            None,
            true,
            None,
            None,
            false,
            None,
            16,
            None,
            None,
            Some("not_a_resample_mode"),
            None,
            None,
        );
        assert!(bad_resample.is_err());
        assert!(
            bad_resample
                .err()
                .unwrap()
                .is_instance_of::<PyValueError>(py)
        );
    });
}

#[test]
fn build_stats_options_canonicalizes_percentiles_and_rejects_unknown_selectors() {
    let (default_opts, keys) = build_stats_options(None).unwrap();
    assert!(keys.is_none());
    assert_eq!(
        default_opts.percentiles,
        StatsOptions::default().percentiles
    );

    let requested = vec![
        "mean".to_string(),
        "p5".to_string(),
        "P50".to_string(),
        "p95.5".to_string(),
        "p50.0".to_string(),
        "percentile_75".to_string(),
    ];
    let (parsed, keys) = build_stats_options(Some(&requested)).unwrap();
    assert_eq!(parsed.percentiles, vec![5.0, 50.0, 95.5, 75.0]);
    assert_eq!(
        keys.unwrap()[..3],
        ["mean", "percentile_5", "percentile_50"]
    );

    Python::initialize();
    Python::attach(|py| {
        let invalid = [
            "meen",
            "p101",
            "p-1",
            "pabc",
            "percentile_101",
            "pNaN",
            "histogram",
        ];
        let mut names = requested;
        names.extend(invalid.map(String::from));
        let err = build_stats_options(Some(&names)).unwrap_err();
        assert!(err.is_instance_of::<PyValueError>(py));
        let msg = err.to_string();
        for key in invalid.iter().chain(SCALAR_STATS) {
            assert!(msg.contains(key), "{key} missing from {msg}");
        }
    });
}

#[test]
fn flatten_zone_record_handles_single_and_multi_band_and_filters_stats() {
    let mut props = serde_json::Map::new();
    props.insert("name".to_string(), serde_json::json!("parcel-1"));

    let single_rec = ZoneStatsRecord {
        id: serde_json::json!(7),
        properties: props.clone(),
        statistics: serde_json::json!({
            "b1": { "mean": 12.5, "count": 4, "histogram": [1, 2, 1] }
        }),
        geometry: None,
    };
    let flat_single =
        flatten_zone_record(single_rec, Some(&["MEAN".to_string(), "count".to_string()]));
    assert_eq!(flat_single.get("id"), Some(&serde_json::json!(7)));
    assert_eq!(
        flat_single.get("name"),
        Some(&serde_json::json!("parcel-1"))
    );
    assert_eq!(flat_single.get("mean"), Some(&serde_json::json!(12.5)));
    assert_eq!(flat_single.get("count"), Some(&serde_json::json!(4)));
    assert!(!flat_single.contains_key("histogram"));

    let multi_rec = ZoneStatsRecord {
        id: serde_json::Value::Null,
        properties: props,
        statistics: serde_json::json!({
            "b1": { "mean": 1.0, "nested": { "a": 1 } },
            "b2": { "mean": 2.0, "std": 0.5 }
        }),
        geometry: None,
    };
    let flat_multi = flatten_zone_record(multi_rec, None);
    assert!(!flat_multi.contains_key("id"));
    assert_eq!(flat_multi.get("b1_mean"), Some(&serde_json::json!(1.0)));
    assert_eq!(flat_multi.get("b2_mean"), Some(&serde_json::json!(2.0)));
    assert_eq!(flat_multi.get("b2_std"), Some(&serde_json::json!(0.5)));
    assert!(!flat_multi.contains_key("b1_nested"));
}

/// Independent oracle for the zonal engine's quantile definition: the inverse empirical CDF of
/// the sorted samples (a step function, not NumPy's linear interpolation). Only valid away from
/// the jumps between distinct values, where the engine takes a midpoint.
fn percentile_oracle(sorted: &[f64], p: f64) -> f64 {
    let rank = p / 100.0 * sorted.len() as f64;
    let k = (rank as usize).min(sorted.len() - 1);
    assert!(k == 0 || rank.fract() != 0.0 || sorted[k - 1] == sorted[k]);
    sorted[k]
}

/// Regression for #2821: every percentile spelling `build_stats_options` computes must reach
/// the output table, and unrequested stats must still be filtered out.
#[test]
fn zonal_stats_returns_requested_percentiles() {
    Python::initialize();
    // Every row holds the same 16 values (rotated), so the engine's per-latitude ground-area
    // weights cancel and each pixel value carries the mass of its multiplicity.
    const ROW: [u8; 16] = [
        7, 20, 20, 33, 33, 46, 46, 59, 59, 72, 72, 85, 85, 98, 98, 98,
    ];
    let side = 16u32;
    let pixels: Vec<u8> = (0..side * side)
        .map(|i| ROW[((i % side + 3 * (i / side)) % side) as usize])
        .collect();
    let raw_tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(side, side)
        .bounds([0.0, 0.0, side as f64, side as f64])
        .build_u8_planes(std::slice::from_ref(&pixels));
    let mut sorted: Vec<f64> = pixels.iter().map(|&v| f64::from(v)).collect();
    sorted.sort_by(f64::total_cmp);

    let geojson = r#"{
            "type": "Feature",
            "id": "all",
            "properties": {},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [16.0, 0.0], [16.0, 16.0], [0.0, 16.0], [0.0, 0.0]]]
            }
        }"#;
    let stats: Vec<String> = [
        "mean",
        "count",
        "p0",
        "p25",
        "p50",
        "p95",
        "p95.0",
        "P99.5",
        "p100",
        "percentile_75",
        "Percentile_12.5",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();

    Python::attach(|py| {
        let bytes = PyBytes::new(py, &raw_tif);
        let ds = open_cog(py, bytes.as_any(), None).unwrap();
        let zones = PyString::new(py, geojson);
        for exact in [false, true] {
            let tbl = zonal_stats(
                py,
                ds.bind(py).as_any(),
                zones.as_any(),
                Some(stats.clone()),
                exact,
                None,
                None,
                false,
                None,
                side,
                None,
                None,
                Some("nearest"),
                None,
                None,
            )
            .unwrap();
            let row = &tbl.rows[0];

            for (key, p) in [
                ("percentile_0", 0.0),
                ("percentile_12.5", 12.5),
                ("percentile_25", 25.0),
                ("percentile_50", 50.0),
                ("percentile_75", 75.0),
                ("percentile_95", 95.0),
                ("percentile_99.5", 99.5),
                ("percentile_100", 100.0),
            ] {
                let got = row
                    .get(key)
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or_else(|| panic!("exact={exact}: missing {key} in {row:?}"));
                let want = percentile_oracle(&sorted, p);
                assert!(
                    (got - want).abs() < 1e-9,
                    "exact={exact}: {key} = {got}, oracle {want}"
                );
            }
            let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
            assert!((row["mean"].as_f64().unwrap() - mean).abs() < 1e-9);
            assert_eq!(row["count"].as_f64(), Some(sorted.len() as f64));

            let mut keys: Vec<&str> = row.keys().map(String::as_str).collect();
            keys.sort_unstable();
            assert_eq!(
                keys,
                [
                    "count",
                    "id",
                    "mean",
                    "percentile_0",
                    "percentile_100",
                    "percentile_12.5",
                    "percentile_25",
                    "percentile_50",
                    "percentile_75",
                    "percentile_95",
                    "percentile_99.5",
                ],
                "exact={exact}"
            );
        }
    });
}

/// Expected `"id"` column, derived independently from the zone-id contract: the `id_field`
/// property, else the GeoJSON feature id, else the row index. A property named `"id"` only
/// wins when it is the explicitly selected `id_field`.
fn expected_zone_id(
    id_field: Option<&str>,
    feature_id: Option<&serde_json::Value>,
    props: &serde_json::Map<String, serde_json::Value>,
    row_idx: u64,
) -> serde_json::Value {
    if let Some(v) = id_field.and_then(|f| props.get(f)) {
        return v.clone();
    }
    feature_id
        .cloned()
        .unwrap_or_else(|| serde_json::json!(row_idx))
}

#[test]
fn zonal_stats_resolved_id_is_not_overwritten_by_id_property() {
    use serde_json::json;
    Python::initialize();
    let raw_tif = make_geotiff(8, 8, 50);

    let feature_ids = [None, Some(json!("feat-A")), Some(json!(42))];
    let id_props = [None, Some(json!(17)), Some(json!("prop-id"))];
    let id_fields = [None, Some("parcel_id"), Some("id"), Some("missing")];

    Python::attach(|py| {
        let bytes = PyBytes::new(py, &raw_tif);
        let ds = open_cog(py, bytes.as_any(), None).unwrap();
        for feature_id in &feature_ids {
            for id_prop in &id_props {
                for &id_field in &id_fields {
                    let mut props = serde_json::Map::new();
                    props.insert("parcel_id".into(), json!(9001));
                    props.insert("name".into(), json!("alpha"));
                    if let Some(v) = id_prop {
                        props.insert("id".into(), v.clone());
                    }
                    let mut feat = json!({
                        "type": "Feature",
                        "properties": props.clone(),
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[1.0, 1.0], [7.0, 1.0], [7.0, 7.0], [1.0, 7.0], [1.0, 1.0]]]
                        }
                    });
                    if let Some(fid) = feature_id {
                        feat["id"] = fid.clone();
                    }
                    let zones = PyString::new(py, &feat.to_string());
                    let tbl = zonal_stats(
                        py,
                        ds.bind(py).as_any(),
                        zones.as_any(),
                        Some(vec!["mean".to_string()]),
                        true,
                        None,
                        None,
                        false,
                        None,
                        8,
                        id_field.map(str::to_string),
                        None,
                        None,
                        None,
                        None,
                    )
                    .unwrap();

                    let ctx = format!(
                        "feature_id={feature_id:?} id_prop={id_prop:?} id_field={id_field:?}"
                    );
                    let row = &tbl.rows[0];
                    assert_eq!(
                        row["id"],
                        expected_zone_id(id_field, feature_id.as_ref(), &props, 0),
                        "{ctx}"
                    );
                    // Every other property passes through untouched.
                    for (k, v) in props.iter().filter(|(k, _)| k.as_str() != "id") {
                        assert_eq!(&row[k], v, "{ctx} key={k}");
                    }
                    assert_eq!(row["mean"], json!(50.0), "{ctx}");
                    let keys: Vec<&String> = row.keys().collect();
                    assert!(keys.is_sorted(), "{ctx} columns not sorted: {keys:?}");
                }
            }
        }
    });

    // Without a resolved id, an `"id"` property is kept as-is.
    let mut props = serde_json::Map::new();
    props.insert("id".into(), json!(17));
    let rec = ZoneStatsRecord {
        id: serde_json::Value::Null,
        properties: props,
        statistics: json!({ "b1": { "mean": 1.0 } }),
        geometry: None,
    };
    assert_eq!(flatten_zone_record(rec, None).get("id"), Some(&json!(17)));
}

#[test]
fn fractional_class_map_preserves_indices() {
    assert_eq!(
        parse_fractional_class_map(HashMap::new()).unwrap(),
        HashMap::new()
    );
    let large = i64::from(i32::MAX) + 1;
    let map = HashMap::from([("zero".into(), 0), ("large".into(), large)]);
    assert_eq!(
        parse_fractional_class_map(map).unwrap(),
        HashMap::from([("zero".into(), 0), ("large".into(), 2_147_483_648)])
    );
}

#[test]
fn fractional_class_map_rejects_negative_indices() {
    for value in [-1, i64::MIN] {
        for map in [
            HashMap::from([("water".into(), value)]),
            HashMap::from([("water".into(), value), ("land".into(), 0)]),
        ] {
            let error = parse_fractional_class_map(map).unwrap_err();
            assert!(error.contains("water") && error.contains(&value.to_string()));
        }
    }
}

#[test]
fn zonal_stats_preserves_native_cell_coverage() {
    Python::initialize();
    Python::attach(|py| {
        let tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 2)
            .bounds([0., 0., 2., 2.])
            .build_u8_planes(&[vec![1, 7, 1, 7]]);
        let ds = open_cog(py, PyBytes::new(py, &tif).as_any(), None).unwrap();
        for (x, expected) in [(1.25, [2.5, 5.5, 2.2]), (2., [4., 16., 4.])] {
            let zone = serde_json::json!({"type":"Polygon","coordinates":[[[0,0],[x,0],[x,2],[0,2],[0,0]]]}).to_string();
            for cap in [Some(0), None] {
                let kwargs = pyo3::types::PyDict::new(py);
                kwargs.set_item("stats", ["count", "sum", "mean"]).unwrap();
                if let Some(size) = cap {
                    kwargs.set_item("max_size", size).unwrap();
                }
                let table = ds
                    .bind(py)
                    .call_method("zonal_stats", (&zone,), Some(&kwargs))
                    .unwrap();
                let table = table.cast::<PyTable>().unwrap().borrow();
                for (key, value) in ["count", "sum", "mean"].into_iter().zip(expected) {
                    assert!(
                        (table.rows[0][key].as_f64().unwrap() - value).abs() < 1e-6,
                        "{key} {x} {cap:?}"
                    );
                }
            }
        }
    });
}

#[test]
fn zonal_stats_keeps_disjoint_rows_and_multiband_columns() {
    Python::initialize();
    Python::attach(|py| {
        let tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 2)
            .bounds([10., 10., 12., 12.])
            .build_u8_planes(&[vec![1, 7, 1, 7], vec![3; 4]]);
        let ds = open_cog(py, PyBytes::new(py, &tif).as_any(), None).unwrap();
        let features = [13, 10].map(|x| serde_json::json!({
            "type":"Feature","id":x,"properties":{},
            "geometry":{"type":"Polygon","coordinates":[[[x,10],[x+2,10],[x+2,12],[x,12],[x,10]]]}
        }));
        let zones = serde_json::json!({"type":"FeatureCollection","features":features}).to_string();
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("stats", ["count", "sum", "mean"]).unwrap();
        kwargs.set_item("bands", [2, 1]).unwrap();
        let table = ds
            .bind(py)
            .call_method("zonal_stats", (zones,), Some(&kwargs))
            .unwrap();
        let table = table.cast::<PyTable>().unwrap().borrow();
        let [empty, inside] = table.rows.as_slice() else {
            panic!("expected two zones")
        };
        assert_eq!(empty["id"], 13);
        assert_eq!(inside["id"], 10);
        assert!(empty.keys().eq(inside.keys()));
        for (band, sum) in [("b1", 12.), ("b2", 16.)] {
            assert_eq!(empty[&format!("{band}_count")].as_f64(), Some(0.));
            assert!(empty[&format!("{band}_mean")].is_null());
            assert_eq!(inside[&format!("{band}_count")].as_f64(), Some(4.));
            assert_eq!(inside[&format!("{band}_sum")].as_f64(), Some(sum));
        }
    });
}
