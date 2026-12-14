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
fn zonal_stats_honours_exact_and_resample() {
    Python::initialize();
    let raw_tif = make_geotiff(16, 16, 50);
    // Right triangle covering half of [0, 0, 16, 16]: exact area = 128.0 px on 16x16 grid,
    // while pixel-center containment excludes the 16 diagonal boundary pixels (or includes a
    // strictly integer count different from the fractional triangle area when slightly skewed).
    let geojson = r#"{
            "type": "Feature",
            "id": "tri",
            "properties": {},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [16.0, 0.0], [16.0, 15.6], [0.0, 0.0]]]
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
fn build_stats_options_parses_valid_percentiles_and_ignores_invalid() {
    let default_opts = build_stats_options(None);
    assert_eq!(
        default_opts.percentiles,
        StatsOptions::default().percentiles
    );

    let requested = vec![
        "mean".to_string(),
        "p5".to_string(),
        "P50".to_string(),
        "p95.5".to_string(),
        "p101".to_string(),
        "p-1".to_string(),
        "pabc".to_string(),
    ];
    let parsed = build_stats_options(Some(&requested));
    assert_eq!(parsed.percentiles, vec![5.0, 50.0, 95.5]);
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
