//! Integration tests for GitHub issues #1170 and #1171:
//! - #1170: Exact `sel=` numeric matching uses a relative round-off tolerance (never axis span or
//!   absolute `1e-6`), handles small-magnitude and wide-span coordinate axes, and rejects absent
//!   in-range values with HTTP 400.
//! - #1171: CF time `units` and `sel=time=` parse and apply UTC offsets, accept `Z`/`UTC`
//!   suffixes, and reject unparsable datetime fields with HTTP 400 instead of defaulting to zero.

use crate::common;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use common::{TempDir, get, get_ok_json as get_json, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};
use std::path::Path;

/// Build a 3D `(dim_name, lat, lon)` Zarr v2 store where each slice `k` has constant `f32` value `slice_vals[k]`.
fn write_3d_numeric_store(
    dir: &Path,
    dim_name: &str,
    coords: &[f64],
    dim_attrs: Value,
    slice_vals: &[f32],
) {
    assert_eq!(coords.len(), slice_vals.len());
    let n = coords.len() as u64;
    let data: Vec<u8> = slice_vals
        .iter()
        .flat_map(|&sv| [sv; 4])
        .flat_map(f32::to_le_bytes)
        .collect();
    ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64(dim_name, coords, dim_attrs)
        .coord_f64(
            "lat",
            &[1.5, 0.5],
            json!({"standard_name": "latitude", "units": "degrees_north"}),
        )
        .coord_f64(
            "lon",
            &[0.5, 1.5],
            json!({"standard_name": "longitude", "units": "degrees_east"}),
        )
        .array_meta(
            "v",
            &[n, 2, 2],
            &[n, 2, 2],
            "<f4",
            &[dim_name, "lat", "lon"],
            json!("NaN"),
            json!({}),
        )
        .chunk("v", &[0, 0, 0], data)
        .write_to_dir(dir);
}

#[tokio::test]
async fn issue_1170_small_magnitude_and_wide_span_sel() {
    let tmp = TempDir::new("zarr_1170_sel");
    let engine = test_engine();

    // 1. Small-magnitude wavelength axis: [4.5e-7, 5.5e-7, 6.5e-7]
    let wl_dir = tmp.path().join("wavelength.zarr");
    write_3d_numeric_store(
        &wl_dir,
        "wavelength",
        &[4.5e-7, 5.5e-7, 6.5e-7],
        json!({ "units": "m" }),
        &[100.0, 200.0, 300.0],
    );
    let wl_url = wl_dir.to_string_lossy();

    let mid = get_json(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={wl_url}&variable=v&sel=wavelength=5.5e-7"),
    )
    .await;
    assert_eq!(mid["values"], json!([200.0]));

    let hi = get_json(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={wl_url}&variable=v&sel=wavelength=6.5e-7"),
    )
    .await;
    assert_eq!(hi["values"], json!([300.0]));

    // Absent in-range value must return HTTP 400 (not silently match index 0)
    let absent_wl = get(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={wl_url}&variable=v&sel=wavelength=5.0e-7"),
    )
    .await;
    assert_eq!(absent_wl.status, StatusCode::BAD_REQUEST);

    // Explicit nearest works on small-magnitude coordinates
    let nearest_wl = get_json(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={wl_url}&variable=v&sel=wavelength=nearest::5.4e-7"),
    )
    .await;
    assert_eq!(nearest_wl["values"], json!([200.0]));

    // 2. Wide-span axis: [0.0, 1.0, 1_000_000_000.0]
    let wide_dir = tmp.path().join("wide.zarr");
    write_3d_numeric_store(
        &wide_dir,
        "level",
        &[0.0, 1.0, 1_000_000_000.0],
        json!({}),
        &[10.0, 20.0, 30.0],
    );
    let wide_url = wide_dir.to_string_lossy();

    let exact_one = get_json(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={wide_url}&variable=v&sel=level=1"),
    )
    .await;
    assert_eq!(exact_one["values"], json!([20.0]));

    let absent_half = get(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={wide_url}&variable=v&sel=level=0.5"),
    )
    .await;
    assert_eq!(absent_half.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn issue_1171_cf_time_units_utc_offsets_and_360_day() {
    let tmp = TempDir::new("zarr_1171_units");
    let engine = test_engine();

    type CfTimeCase<'a> = (&'a str, &'a str, Option<&'a str>, &'a [f64], &'a [&'a str]);
    let cases: &[CfTimeCase<'_>] = &[
        (
            "minus_06",
            "hours since 2000-01-01 00:00:00 -06:00",
            Some("standard"),
            &[0.0, 6.0, 12.0, 18.0],
            &[
                "2000-01-01T06:00:00",
                "2000-01-01T12:00:00",
                "2000-01-01T18:00:00",
                "2000-01-02T00:00:00",
            ],
        ),
        (
            "plus_0530",
            "hours since 2000-01-01T00:00:00+05:30",
            Some("standard"),
            &[0.0, 6.0],
            &["1999-12-31T18:30:00", "2000-01-01T00:30:00"],
        ),
        (
            "minutes_utc",
            "minutes since 2000-01-01 12:30 UTC",
            Some("standard"),
            &[0.0, 60.0],
            &["2000-01-01T12:30:00", "2000-01-01T13:30:00"],
        ),
        (
            "minutes_bare",
            "minutes since 2000-01-01 12:30",
            Some("standard"),
            &[0.0, 60.0],
            &["2000-01-01T12:30:00", "2000-01-01T13:30:00"],
        ),
        (
            "cal_360_day_plus_02",
            "hours since 2000-01-01 00:00:00 +02:00",
            Some("360_day"),
            &[0.0, 6.0],
            &["1999-12-30T22:00:00", "2000-01-01T04:00:00"],
        ),
    ];

    for &(name, units, calendar, coords, expected_times) in cases {
        let dir = tmp.path().join(format!("{name}.zarr"));
        let mut attrs = json!({ "units": units });
        if let Some(cal) = calendar {
            attrs["calendar"] = json!(cal);
        }
        let slice_vals: Vec<f32> = (0..coords.len()).map(|i| (i + 1) as f32 * 100.0).collect();
        write_3d_numeric_store(&dir, "time", coords, attrs, &slice_vals);
        let zurl = dir.to_string_lossy();

        let info = get_json(
            &engine,
            &format!("/zarr/info?url={zurl}&variable=v&show_times=true"),
        )
        .await;
        let expected: Vec<Value> = expected_times.iter().map(|s| json!(s)).collect();
        assert_eq!(
            info["times"],
            Value::Array(expected),
            "decoded times mismatch for {name} ({units})"
        );
    }
}

#[tokio::test]
async fn issue_1171_sel_time_utc_offsets_and_invalid_fields() {
    let tmp = TempDir::new("zarr_1171_sel_time");
    let dir = tmp.path().join("utc_steps.zarr");
    write_3d_numeric_store(
        &dir,
        "time",
        &[0.0, 6.0, 12.0, 18.0],
        json!({ "units": "hours since 2000-01-01 00:00:00", "calendar": "standard" }),
        &[100.0, 200.0, 300.0, 400.0],
    );
    let zurl = dir.to_string_lossy();
    let engine = test_engine();

    // 11:00+05:00 == 06:00Z -> step 6 -> 200.0
    let ok_plus5 = get_json(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={zurl}&variable=v&sel=time=2000-01-01T11:00:00%2B05:00"),
    )
    .await;
    assert_eq!(ok_plus5["values"], json!([200.0]));

    // 06:00+05:00 == 01:00Z -> not in axis -> 400
    let miss_plus5 = get(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={zurl}&variable=v&sel=time=2000-01-01T06:00:00%2B05:00"),
    )
    .await;
    assert_eq!(miss_plus5.status, StatusCode::BAD_REQUEST);

    // 06:00-06:00 == 12:00Z -> step 12 -> 300.0
    let ok_minus6 = get_json(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={zurl}&variable=v&sel=time=2000-01-01T06:00:00-06:00"),
    )
    .await;
    assert_eq!(ok_minus6["values"], json!([300.0]));

    // Invalid minute field `xx` -> 400 (never silently turned into 00!)
    let bad_min = get(
        &engine,
        &format!("/zarr/point/0.5,1.5?url={zurl}&variable=v&sel=time=2000-01-01T06:xx:00"),
    )
    .await;
    assert_eq!(bad_min.status, StatusCode::BAD_REQUEST);
}
