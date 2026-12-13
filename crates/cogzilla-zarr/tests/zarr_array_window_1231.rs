//! Acceptance and regression tests for GitHub issue #1231:
//! - Opening `ZarrArray`, selecting non-spatial dimensions by index or exact coordinate label,
//!   and reading exact half-open `PixelWindow`s with native stored dtypes and storage fill.
//! - Explicit CF interpreted read policy (`read_cf_window`) for Zarr v2 and v3.
//! - Preserving native 64-bit integer coordinate labels above `2^53` through `read_coord_1d_values`,
//!   `resolve_sel_indices_values`, and `ZarrArray::select_coord`.

use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use serde_json::json;

#[tokio::test]
async fn read_an_exact_raw_zarr_window_with_an_explicit_cf_policy() {
    use cogzilla_raster::{PixelWindow, Size};
    use cogzilla_zarr::ZarrArray;

    let store = zarr_fixture(false);
    let window = PixelWindow::new(1..4, 0..2).unwrap();
    let array = ZarrArray::open(&store, "/").await.unwrap();
    assert!(array.read_window(window.clone()).await.is_err());
    let plane = array.select_index("time", 1).unwrap();
    let raw = plane.read_window(window.clone()).await.unwrap();
    assert_eq!(raw.origin(), (1, 0));
    assert_eq!(raw.size(), Size::new(3, 2));
    assert_eq!(raw.as_f32_slice().unwrap(), &[0., 0., 0., 4., 0., 0.]);

    let cf_store = zarr_fixture(true);
    let cf_plane = ZarrArray::open(&cf_store, "/")
        .await
        .unwrap()
        .select_index("time", 1)
        .unwrap();
    let raw = cf_plane.read_window(window.clone()).await.unwrap();
    assert_eq!(raw.as_f32_slice().unwrap()[0], -9999.);
    let cf = cf_plane.read_cf_window(window).await.unwrap();
    assert_eq!(cf.is_valid(0, 0), Some(false));
    assert_eq!(cf.is_valid(1, 0), Some(true));
}

#[tokio::test]
async fn coordinate_and_index_select_the_same_plane() {
    use cogzilla_raster::PixelWindow;
    use cogzilla_zarr::ZarrArray;

    let store = labeled_zarr_fixture();
    let window = PixelWindow::new(1..4, 0..2).unwrap();
    let by_index = ZarrArray::open(&store, "/signal")
        .await
        .unwrap()
        .select_index("time", 1)
        .unwrap()
        .read_window(window.clone())
        .await
        .unwrap();
    let by_label = ZarrArray::open(&store, "/signal")
        .await
        .unwrap()
        .select_coord("time", "10")
        .await
        .unwrap()
        .read_window(window)
        .await
        .unwrap();
    assert_eq!(by_label.as_f32_slice().unwrap(), &[0., 0., 0., 4., 0., 0.]);
    assert_eq!(by_index.as_f32_slice(), by_label.as_f32_slice());

    let missing = ZarrArray::open(&store, "/signal")
        .await
        .unwrap()
        .select_coord("time", "12")
        .await;
    assert!(missing.is_err());
}

#[tokio::test]
async fn exact_labels_preserve_adjacent_uint64_values() {
    use cogzilla_zarr::{
        SelDimSpec, SelMethod, ZarrHierarchy, read_coord_1d_values, resolve_sel_indices_values,
    };

    let stored = [9_007_199_254_740_992_u64, 9_007_199_254_740_993];
    let store = ZarrFixtureBuilder::v3()
        .array_meta("", &[2], &[2], "uint64", &["time"], json!(0), json!({}))
        .chunk(
            "",
            &[0],
            stored
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .build_memory();
    let tree = ZarrHierarchy::open(&store).await.unwrap();
    let coordinates = read_coord_1d_values(&store, "", tree.root_array().unwrap())
        .await
        .unwrap();
    let selection = SelDimSpec {
        dim: "time".into(),
        method: SelMethod::Exact,
        values: stored.into_iter().map(|label| label.to_string()).collect(),
    };
    assert_eq!(
        resolve_sel_indices_values(&selection, &coordinates, None).unwrap(),
        [0, 1]
    );
}

#[tokio::test]
async fn select_coord_distinguishes_adjacent_uint64_planes_and_exposes_resolved_slice() {
    use cogzilla_raster::PixelWindow;
    use cogzilla_zarr::ZarrArray;

    let plane0 = [10.0_f32, 11.0, 12.0, 13.0];
    let plane1 = [20.0_f32, 21.0, 22.0, 23.0];
    let stored = [9_007_199_254_740_992_u64, 9_007_199_254_740_993];
    let store = ZarrFixtureBuilder::v3()
        .array_meta(
            "signal",
            &[2, 2, 2],
            &[1, 2, 2],
            "float32",
            &["time", "y", "x"],
            json!(0.0),
            json!({}),
        )
        .chunk(
            "signal",
            &[0, 0, 0],
            plane0
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .chunk(
            "signal",
            &[1, 0, 0],
            plane1
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .array_meta("time", &[2], &[2], "uint64", &["time"], json!(0), json!({}))
        .chunk(
            "time",
            &[0],
            stored
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .build_memory();

    let array = ZarrArray::open(&store, "/signal").await.unwrap();
    let window = PixelWindow::new(0..2, 0..2).unwrap();

    let p0 = array
        .select_coord("time", "9007199254740992")
        .await
        .unwrap();
    assert_eq!(p0.selected_index("time"), Some(0));
    assert_eq!(p0.selected_label("time"), Some("9007199254740992"));
    assert_eq!(
        p0.read_window(window.clone())
            .await
            .unwrap()
            .as_f32_slice()
            .unwrap(),
        &plane0
    );

    let p1 = array
        .select_coord("time", "9007199254740993")
        .await
        .unwrap();
    assert_eq!(p1.selected_index("time"), Some(1));
    assert_eq!(p1.selected_label("time"), Some("9007199254740993"));
    assert_eq!(
        p1.read_window(window)
            .await
            .unwrap()
            .as_f32_slice()
            .unwrap(),
        &plane1
    );
}

#[tokio::test]
async fn raw_read_preserves_nonzero_fill_and_adjacent_uint64_samples() {
    use cogzilla_raster::{PixelWindow, SampleType, SampleValue};
    use cogzilla_zarr::ZarrArray;

    let fill_u64 = 9_007_199_254_740_993_u64;
    let written_a = 9_007_199_254_740_992_u64;
    let written_b = 9_007_199_254_740_994_u64;

    let chunk = [written_a, fill_u64, written_b, 0_u64];
    let store = ZarrFixtureBuilder::v3()
        .array_meta(
            "",
            &[2, 4],
            &[2, 2],
            "uint64",
            &["y", "x"],
            json!(fill_u64),
            json!({"_FillValue": written_b}),
        )
        .chunk(
            "",
            &[0, 0],
            chunk
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .build_memory();

    let array = ZarrArray::open(&store, "/").await.unwrap();
    let window = PixelWindow::new(0..4, 0..2).unwrap();
    let raw = array.read_window(window.clone()).await.unwrap();
    assert_eq!(raw.dtype(), SampleType::Uint64);
    assert_eq!(
        raw.as_u64_slice().unwrap(),
        &[
            written_a, fill_u64, fill_u64, fill_u64, written_b, 0, fill_u64, fill_u64,
        ]
    );
    assert_eq!(raw.value(1, 0), Some(SampleValue::U64(fill_u64)));
    assert_eq!(raw.is_valid(0, 1), Some(true));

    // Explicit CF read masks _FillValue (written_b) while leaving storage fill_u64 valid in v3.
    let cf = array.read_cf_window(window).await.unwrap();
    assert_eq!(cf.is_valid(0, 0), Some(true));
    assert_eq!(cf.is_valid(1, 0), Some(true));
    assert_eq!(cf.is_valid(2, 0), Some(true));
    assert_eq!(cf.is_valid(0, 1), Some(false));
    assert_eq!(cf.is_valid(1, 1), Some(true));
}

#[tokio::test]
async fn v2_cf_policy_masks_storage_fill_and_v3_cf_policy_scales_valid_samples() {
    use cogzilla_raster::{PixelWindow, SampleType};
    use cogzilla_zarr::ZarrArray;

    // Zarr v2: storage fill_value = -9999.0 is treated as CF nodata in read_cf_window,
    // while read_window keeps it as an ordinary raw value.
    let written = [0.0_f32, -9999.0, 5.0, 6.0];
    let v2_store = ZarrFixtureBuilder::v2()
        .array_meta(
            "",
            &[2, 4],
            &[2, 2],
            "<f4",
            &["y", "x"],
            json!(-9999.0),
            json!({}),
        )
        .chunk(
            "",
            &[0, 0],
            written
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .build_memory();
    let window = PixelWindow::new(0..4, 0..2).unwrap();
    let v2_arr = ZarrArray::open(&v2_store, "/").await.unwrap();
    let v2_raw = v2_arr.read_window(window.clone()).await.unwrap();
    assert_eq!(
        v2_raw.as_f32_slice().unwrap(),
        &[0.0, -9999.0, -9999.0, -9999.0, 5.0, 6.0, -9999.0, -9999.0]
    );
    let v2_cf = v2_arr.read_cf_window(window).await.unwrap();
    assert_eq!(v2_cf.is_valid(0, 0), Some(true));
    assert_eq!(v2_cf.is_valid(1, 0), Some(false));
    assert_eq!(v2_cf.is_valid(2, 0), Some(false));

    // Zarr v3 with scale_factor + add_offset + _FillValue:
    let chunk_i16 = [20_i16, -9999];
    let v3_store = ZarrFixtureBuilder::v3()
        .array_meta(
            "",
            &[1, 4],
            &[1, 2],
            "int16",
            &["y", "x"],
            json!(10),
            json!({"_FillValue": -9999, "scale_factor": 0.5, "add_offset": 100.0}),
        )
        .chunk(
            "",
            &[0, 0],
            chunk_i16
                .into_iter()
                .flat_map(i16::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .build_memory();
    let win = PixelWindow::new(0..4, 0..1).unwrap();
    let v3_arr = ZarrArray::open(&v3_store, "/").await.unwrap();
    let v3_raw = v3_arr.read_window(win.clone()).await.unwrap();
    assert_eq!(v3_raw.dtype(), SampleType::Int16);
    assert_eq!(v3_raw.as_i16_slice().unwrap(), &[20, -9999, 10, 10]);

    let v3_cf = v3_arr.read_cf_window(win).await.unwrap();
    assert_eq!(v3_cf.dtype(), SampleType::Float64);
    assert_eq!(v3_cf.is_valid(0, 0), Some(true));
    assert_eq!(v3_cf.is_valid(1, 0), Some(false));
    assert_eq!(v3_cf.is_valid(2, 0), Some(true));
    let vals = v3_cf.as_f64_slice().unwrap();
    assert!((vals[0] - 110.0).abs() < 1e-9);
    assert!(vals[1].is_nan());
    assert!((vals[2] - 105.0).abs() < 1e-9);
    assert!((vals[3] - 105.0).abs() < 1e-9);
}

#[tokio::test]
async fn out_of_bounds_window_is_rejected() {
    use cogzilla_raster::PixelWindow;
    use cogzilla_zarr::ZarrArray;

    let store = zarr_fixture(false);
    let plane = ZarrArray::open(&store, "/")
        .await
        .unwrap()
        .select_index("time", 1)
        .unwrap();
    let oob = PixelWindow::new(0..5, 0..2).unwrap();
    assert!(plane.read_window(oob).await.is_err());
}

fn with_data_array(b: ZarrFixtureBuilder, path: &str, cf_nodata: bool) -> ZarrFixtureBuilder {
    let attrs = if cf_nodata {
        json!({"_FillValue": -9999.0})
    } else {
        json!({})
    };
    let value = if cf_nodata { -9999.0 } else { 0.0 };
    let written = [9.0_f32, value, 3.0, 4.0];
    b.array_meta(
        path,
        &[2, 2, 4],
        &[1, 2, 2],
        "float32",
        &["time", "y", "x"],
        json!(0.0),
        attrs,
    )
    .chunk(
        path,
        &[1, 0, 0],
        written
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
}

fn zarr_fixture(cf_nodata: bool) -> cogzilla_zarr::MemoryStore {
    with_data_array(ZarrFixtureBuilder::v3(), "", cf_nodata).build_memory()
}

fn labeled_zarr_fixture() -> cogzilla_zarr::MemoryStore {
    with_data_array(ZarrFixtureBuilder::v3(), "signal", false)
        .coord_f64("time", &[20.0, 10.0], json!({}))
        .build_memory()
}
