use super::*;
use crate::MemoryStore;

#[tokio::test]
async fn open_uses_global_caps() {
    // Isolate the process-wide OnceLock and environment from other tests.
    let key = crate::reader::ZARR_MAX_CHUNKS_PER_REQUEST_ENV;
    if std::env::var(key).as_deref() != Ok("1") {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "array::tests::open_uses_global_caps"])
            .env(key, "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    let mut store = MemoryStore::new();
    store.insert(
        ".zarray",
        br#"{"zarr_format":2,"shape":[1,2],"chunks":[1,1],"dtype":"|u1","fill_value":0}"#,
    );
    let array = ZarrArray::open(&store, "/").await.unwrap();
    assert_eq!(array.caps, ZarrCaps::global());
    let window = PixelWindow::new(0..2, 0..1).unwrap();
    assert!(matches!(
        array.read_window(window.clone()).await,
        Err(ZarrError::CapExceeded {
            computed: 2,
            cap: 1,
            ..
        })
    ));
    array
        .with_caps(ZarrCaps::default())
        .read_window(window)
        .await
        .unwrap();
}

#[tokio::test]
async fn padded_edge_chunk_ends_exceed_u32() {
    use serde_json::json;
    for (shape, chunk, key, window) in [
        (
            [u32::MAX as u64, 1],
            [2, 1],
            [u32::MAX as usize / 2, 0],
            PixelWindow::new(0..1, u32::MAX - 1..u32::MAX),
        ),
        (
            [1, u32::MAX as u64],
            [1, 2],
            [0, u32::MAX as usize / 2],
            PixelWindow::new(u32::MAX - 1..u32::MAX, 0..1),
        ),
    ] {
        let store = crate::fixture::ZarrFixtureBuilder::v3()
            .array_meta(
                "a",
                &shape,
                &chunk,
                "uint8",
                &["y", "x"],
                json!(0),
                json!({}),
            )
            .chunk("a", &key, vec![7, 0])
            .build_memory();
        let array = ZarrArray::open(&store, "a").await.unwrap();
        assert_eq!(
            array
                .read_window(window.unwrap())
                .await
                .unwrap()
                .as_u8_slice(),
            Some(&[7][..])
        );
    }
}

#[tokio::test]
async fn exact_integer_unpacking_and_single_round_half_fill() {
    use serde_json::json;
    let base = 1i64 << 53;
    let fill = 1.0 + 2f64.powi(-11) + 2f64.powi(-40);
    let store = crate::fixture::ZarrFixtureBuilder::v3()
        .array_meta(
            "wide",
            &[1, 1],
            &[1, 1],
            "int64",
            &["y", "x"],
            json!(0),
            json!({"add_offset":-base}),
        )
        .array_meta(
            "offset",
            &[1, 1],
            &[1, 1],
            "int64",
            &["y", "x"],
            json!(-base),
            json!({"add_offset":[base+1]}),
        )
        .array_meta(
            "half",
            &[1, 3],
            &[1, 1],
            "float16",
            &["y", "x"],
            json!(fill),
            json!({"_FillValue":fill}),
        )
        .chunk("wide", &[0, 0], (base + 1).to_le_bytes().to_vec())
        .chunk("half", &[0, 0], 0x3c00u16.to_le_bytes().to_vec())
        .chunk("half", &[0, 1], 0x3c01u16.to_le_bytes().to_vec())
        .build_memory();
    for name in ["wide", "offset"] {
        let a = ZarrArray::open(&store, name).await.unwrap();
        assert_eq!(
            a.read_cf_window(PixelWindow::new(0..1, 0..1).unwrap())
                .await
                .unwrap()
                .as_f64_slice(),
            Some(&[1.][..])
        );
    }
    let a = ZarrArray::open(&store, "half").await.unwrap();
    let w = a
        .read_cf_window(PixelWindow::new(0..3, 0..1).unwrap())
        .await
        .unwrap();
    assert_eq!(w.validity().unwrap(), [true, false, false]);
    assert_eq!(w.as_f32_slice().unwrap(), [1., 1.0009766, 1.0009766]);
}

#[test]
fn parent_group_path_splits_nested_and_root_paths() {
    assert_eq!(parent_group_path(""), "");
    assert_eq!(parent_group_path("temp"), "");
    assert_eq!(parent_group_path("g/temp"), "g");
    assert_eq!(parent_group_path("a/b/c/temp"), "a/b/c");
}

#[test]
fn window_data_and_window_accessors_cover_all_variants_and_bounds() {
    let win = PixelWindow::new(2..4, 3..4).unwrap();

    let cases: Vec<(SampleType, ZarrWindowData, SampleValue)> = vec![
        (
            SampleType::Uint8,
            ZarrWindowData::U8(vec![1, 2]),
            SampleValue::U8(2),
        ),
        (
            SampleType::Int8,
            ZarrWindowData::I8(vec![-1, 2]),
            SampleValue::I8(2),
        ),
        (
            SampleType::Uint16,
            ZarrWindowData::U16(vec![1, 2]),
            SampleValue::U16(2),
        ),
        (
            SampleType::Int16,
            ZarrWindowData::I16(vec![-1, 2]),
            SampleValue::I16(2),
        ),
        (
            SampleType::Uint32,
            ZarrWindowData::U32(vec![1, 2]),
            SampleValue::U32(2),
        ),
        (
            SampleType::Int32,
            ZarrWindowData::I32(vec![-1, 2]),
            SampleValue::I32(2),
        ),
        (
            SampleType::Uint64,
            ZarrWindowData::U64(vec![1, 2]),
            SampleValue::U64(2),
        ),
        (
            SampleType::Int64,
            ZarrWindowData::I64(vec![-1, 2]),
            SampleValue::I64(2),
        ),
        (
            SampleType::Float32,
            ZarrWindowData::F32(vec![1.0, 2.5]),
            SampleValue::F32(2.5),
        ),
        (
            SampleType::Float64,
            ZarrWindowData::F64(vec![1.0, 2.5]),
            SampleValue::F64(2.5),
        ),
        (
            SampleType::CFloat32,
            ZarrWindowData::ComplexF32(vec![(1.0, 0.0), (3.0, 4.0)]),
            SampleValue::ComplexF32(3.0, 4.0),
        ),
        (
            SampleType::CFloat64,
            ZarrWindowData::ComplexF64(vec![(1.0, 0.0), (3.0, 4.0)]),
            SampleValue::ComplexF64(3.0, 4.0),
        ),
    ];

    for (dtype, data, expected_second) in cases {
        assert_eq!(data.len(), 2);
        assert!(!data.is_empty());
        assert_eq!(data.value(1), Some(expected_second));
        assert_eq!(data.value(2), None);

        let zw = ZarrWindow {
            window: win.clone(),
            dtype,
            data,
            valid: Some(vec![true, false]),
        };
        assert_eq!(zw.origin(), (2, 3));
        assert_eq!(zw.window(), &win);
        assert_eq!(zw.size(), Size::new(2, 1));
        assert_eq!((zw.width(), zw.height()), (2, 1));
        assert_eq!(zw.dtype(), dtype);
        assert_eq!(zw.len(), 2);
        assert!(!zw.is_empty());
        assert_eq!(zw.validity(), Some(&[true, false][..]));
        assert_eq!(zw.is_valid(0, 0), Some(true));
        assert_eq!(zw.is_valid(1, 0), Some(false));
        assert_eq!(zw.is_valid(2, 0), None);
        assert_eq!(zw.is_valid(0, 1), None);
        assert_eq!(zw.value(1, 0), Some(expected_second));
        assert_eq!(zw.value(2, 0), None);
        assert_eq!(
            zw.sample(1, 0),
            Some(Sample {
                value: expected_second,
                valid: false,
            })
        );
        assert_eq!(zw.sample(2, 0), None);
    }

    // Typed slice accessors match only their own variant
    let u8_win = ZarrWindow {
        window: win,
        dtype: SampleType::Uint8,
        data: ZarrWindowData::U8(vec![7, 8]),
        valid: None,
    };
    assert_eq!(u8_win.as_u8_slice(), Some(&[7_u8, 8][..]));
    assert!(u8_win.as_i8_slice().is_none());
    assert!(u8_win.as_u16_slice().is_none());
    assert!(u8_win.as_i16_slice().is_none());
    assert!(u8_win.as_u32_slice().is_none());
    assert!(u8_win.as_i32_slice().is_none());
    assert!(u8_win.as_u64_slice().is_none());
    assert!(u8_win.as_i64_slice().is_none());
    assert!(u8_win.as_f32_slice().is_none());
    assert!(u8_win.as_f64_slice().is_none());
    assert!(u8_win.as_complex_f32_slice().is_none());
    assert!(u8_win.as_complex_f64_slice().is_none());
    // Raw read (valid: None) treats all in-bounds pixels as valid
    assert_eq!(u8_win.is_valid(0, 0), Some(true));
    assert_eq!(u8_win.is_valid(1, 0), Some(true));
}

#[test]
fn cf_validity_and_scaling_handle_nodata_valid_range_exact_int64_and_complex() {
    let values = ZarrWindowData::F64(vec![f64::NAN, -9999.0, 0.0, 10.0, -0.1, 10.1]);
    let meta = ArrayMeta::from_v2(
        br#"{"zarr_format":2,"shape":[1,6],"chunks":[1,6],"dtype":"<f8","fill_value":null}"#,
        Some(br#"{"valid_range":[0,10],"missing_value":-9999}"#),
    )
    .unwrap();
    assert_eq!(
        cf_validity(&meta, &values),
        [false, false, true, true, false, false]
    );

    // Exact i64 nodata distinguishes values above 2^53
    let big_nd: i64 = (1_i64 << 55) + 1;
    let big_ok: i64 = (1_i64 << 55) + 2;
    let data_i64 = ZarrWindowData::I64(vec![big_nd, big_ok]);
    let cf_meta = |dtype: &str, missing: serde_json::Value| {
        ArrayMeta::from_v2(
            format!(
                r#"{{"zarr_format":2,"shape":[1,2],"chunks":[1,2],"dtype":"{dtype}","fill_value":null}}"#
            )
            .as_bytes(),
            Some(&serde_json::to_vec(&serde_json::json!({"missing_value": missing})).unwrap()),
        )
        .unwrap()
    };
    let valid_i64 = cf_validity(&cf_meta("<i8", big_nd.into()), &data_i64);
    assert_eq!(valid_i64, vec![false, true]);

    // Exact u64 nodata
    let ubig_nd: u64 = (1_u64 << 55) + 3;
    let ubig_ok: u64 = (1_u64 << 55) + 4;
    let data_u64 = ZarrWindowData::U64(vec![ubig_nd, ubig_ok]);
    let valid_u64 = cf_validity(&cf_meta("<u8", ubig_nd.into()), &data_u64);
    assert_eq!(valid_u64, vec![false, true]);

    // Complex validity checks finiteness and scaling uses hypot magnitude
    let data_c =
        ZarrWindowData::ComplexF32(vec![(3.0, 4.0), (f32::NAN, 1.0), (1.0, f32::INFINITY)]);
    let valid_c = cf_validity(&cf_meta("<c8", serde_json::Value::Null), &data_c);
    assert_eq!(valid_c, vec![true, false, false]);
    let scaled_c = scale_window_to_f64(
        &data_c,
        &valid_c,
        CfPacking {
            scale: 2.0,
            offset: 1.0,
            integers: Some((2, 1)),
        },
    );
    assert_eq!(scaled_c[0], 11.0);
    assert!(scaled_c[1].is_nan());
    assert!(scaled_c[2].is_nan());
}

#[tokio::test]
async fn open_select_and_read_window_and_cf_window_end_to_end() {
    let mut store = MemoryStore::new();
    // 3-D array [time=2, y=4, x=4] chunked [1, 2, 2], i16 with fill_value = -100,
    // CF _FillValue = -999, valid_range = [0, 100], scale_factor = 0.5, add_offset = 10.0.
    let root = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {},
        "consolidated_metadata": {
            "kind": "inline",
            "metadata": {
                "time": {
                    "zarr_format": 3, "node_type": "array", "shape": [2],
                    "data_type": "int64",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "fill_value": 0,
                    "dimension_names": ["time"],
                    "attributes": {}
                },
                "temp": {
                    "zarr_format": 3, "node_type": "array", "shape": [2, 4, 4],
                    "data_type": "int16",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "fill_value": -100,
                    "dimension_names": ["time", "y", "x"],
                    "attributes": {
                        "_FillValue": -999,
                        "valid_range": [-200, 100],
                        "scale_factor": 0.5,
                        "add_offset": 10.0
                    }
                }
            }
        }
    });
    store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
    // Descending time coords [200, 100]
    let time_bytes: Vec<u8> = [200_i64, 100_i64]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    store.insert("time/c/0", time_bytes);

    // Write only chunk (t=1, ty=0, tx=0): [[10, -999], [200, 20]]
    // Leave chunk (t=1, ty=0, tx=1) unwritten -> materialized as storage fill_value (-100)
    let chunk_100: Vec<u8> = [10_i16, -999_i16, 200_i16, 20_i16]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    store.insert("temp/c/1/0/0", chunk_100);

    // Missing array path lists available arrays
    let miss = ZarrArray::open(&store, "/nope").await.unwrap_err();
    assert!(matches!(
        miss,
        ZarrError::VariableNotFound { ref requested, ref available }
            if requested == "/nope" && available.contains(&"/temp".to_string())
    ));

    let arr = ZarrArray::open(&store, "/temp").await.unwrap();
    assert_eq!(arr.path(), "temp");
    assert_eq!(arr.shape(), &[2, 4, 4]);
    assert_eq!(arr.dtype(), SampleType::Int16);
    assert!(arr.selected_dims().is_empty());

    // Reading before pinning non-spatial dim fails
    let win = PixelWindow::new(0..3, 0..2).unwrap();
    assert!(matches!(
        arr.read_window(win.clone()).await,
        Err(ZarrError::InvalidSelection { .. })
    ));

    // Out-of-range index and unknown dim fail
    assert!(arr.select_index("time", 2).is_err());
    assert!(arr.select_index("band", 0).is_err());

    // select_index and replacing an existing selection
    let p0 = arr.select_index("time", 0).unwrap();
    assert_eq!(p0.selected_index("time"), Some(0));
    assert_eq!(p0.selected_label("time"), None);
    let p1_idx = p0.select_index("time", 1).unwrap();
    assert_eq!(p1_idx.selected_dims().len(), 1);
    assert_eq!(p1_idx.selected_index("time"), Some(1));

    // select_coord resolves descending coordinate "100" -> index 1
    let plane = arr.select_coord("time", "100").await.unwrap();
    assert_eq!(plane.selected_index("time"), Some(1));
    assert_eq!(plane.selected_label("time"), Some("100"));

    // Out-of-bounds window fails
    let oob = PixelWindow::new(2..5, 0..2).unwrap();
    assert!(matches!(
        plane.read_window(oob).await,
        Err(ZarrError::InvalidSelection { .. })
    ));

    // Raw read_window spans written chunk (tx=0) and unwritten chunk (tx=1 -> fill -100)
    let raw = plane.read_window(win.clone()).await.unwrap();
    assert_eq!(raw.dtype(), SampleType::Int16);
    assert_eq!(raw.validity(), None);
    assert_eq!(
        raw.as_i16_slice(),
        Some(&[10, -999, -100, 200, 20, -100][..])
    );

    // CF read_cf_window:
    // -999 -> invalid (_FillValue), 200 -> invalid (> valid_max 100),
    // -100 -> valid (Zarr v3 storage fill is NOT nodata, and inside valid_range [-200, 100])
    // valid samples scaled by * 0.5 + 10.0; invalid samples become NaN
    let cf = plane.read_cf_window(win).await.unwrap();
    assert_eq!(cf.dtype(), SampleType::Float64);
    assert_eq!(
        cf.validity(),
        Some(&[true, false, true, false, true, true][..])
    );
    let vals = cf.as_f64_slice().unwrap();
    assert_eq!(vals[0], 15.0);
    assert!(vals[1].is_nan());
    assert_eq!(vals[2], -40.0);
    assert!(vals[3].is_nan());
    assert_eq!(vals[4], 20.0);
    assert_eq!(vals[5], -40.0);
}

#[tokio::test]
async fn root_v2_array_read_cf_window_treats_storage_fill_value_as_nodata() {
    let mut store = MemoryStore::new();
    let zarray = serde_json::json!({
        "zarr_format": 2,
        "shape": [2, 2],
        "chunks": [2, 2],
        "dtype": "<f4",
        "compressor": null,
        "fill_value": -9999.0,
        "order": "C",
        "filters": null
    });
    store.insert(".zarray", serde_json::to_vec(&zarray).unwrap());
    let chunk: Vec<u8> = [1.0_f32, -9999.0, f32::NAN, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    store.insert("0.0", chunk);

    let arr = ZarrArray::open(&store, "/").await.unwrap();
    assert_eq!(arr.path(), "");
    let win = PixelWindow::new(0..2, 0..2).unwrap();

    let raw = arr.read_window(win.clone()).await.unwrap();
    assert_eq!(raw.validity(), None);
    assert_eq!(raw.as_f32_slice().unwrap()[1], -9999.0);

    let cf = arr.read_cf_window(win).await.unwrap();
    assert_eq!(cf.dtype(), SampleType::Float32);
    assert_eq!(cf.validity(), Some(&[true, false, false, true][..]));
}

#[tokio::test]
async fn read_cf_window_float32_packed_precision_bounds_and_sentinels_1882() {
    let make_store = |attrs: serde_json::Value, row: [f32; 4]| {
        let chunk: Vec<u8> = row
            .into_iter()
            .chain(row)
            .flat_map(f32::to_le_bytes)
            .collect();
        crate::fixture::ZarrFixtureBuilder::v3()
            .array_meta(
                "elev",
                &[2, 4],
                &[2, 4],
                "float32",
                &["y", "x"],
                serde_json::json!(0),
                attrs,
            )
            .chunk("elev", &[0, 0], chunk)
            .build_memory()
    };

    let row = [0.1_f32, 0.1_f32.next_up(), 0.05_f32, 0.09_f32];
    let win = PixelWindow::new(0..4, 0..2).unwrap();

    // Issue #1882 reproducer: inclusive valid_max = 0.1 accepts 0.1_f32 and rejects next_up()
    let store = make_store(serde_json::json!({"valid_max": 0.1}), row);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let raw = arr.read_window(win.clone()).await.unwrap();
    assert_eq!(raw.dtype(), SampleType::Float32);
    assert_eq!(raw.validity(), None);
    assert_eq!(
        raw.as_f32_slice(),
        Some(
            &[
                row[0], row[1], row[2], row[3], row[0], row[1], row[2], row[3]
            ][..]
        )
    );
    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(cf.dtype(), SampleType::Float32);
    assert_eq!(
        cf.validity(),
        Some(&[true, false, true, true, true, false, true, true][..])
    );

    // Issue #1882 reproducer: _FillValue = 0.1 masks 0.1_f32 and keeps next_up()
    let store = make_store(serde_json::json!({"_FillValue": 0.1}), row);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(
        cf.validity(),
        Some(&[false, true, true, true, false, true, true, true][..])
    );

    // missing_value = 0.1 also matches in packed f32 precision
    let store = make_store(serde_json::json!({"missing_value": 0.1}), row);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(
        cf.validity(),
        Some(&[false, true, true, true, false, true, true, true][..])
    );

    // Inclusive valid_min = 0.7 (where 0.7_f32 < 0.7_f64) accepts 0.7_f32 and rejects next_down()
    let min_row = [0.7_f32, 0.7_f32.next_up(), 0.7_f32.next_down(), 0.9_f32];
    let store = make_store(serde_json::json!({"valid_min": 0.7}), min_row);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(
        cf.validity(),
        Some(&[true, true, false, true, true, true, false, true][..])
    );

    // Finite sentinel overflowing f32 range (1e39) must not spuriously mask stored ±Inf
    let inf_row = [f32::INFINITY, f32::NEG_INFINITY, 0.0_f32, 1.0_f32];
    let store = make_store(serde_json::json!({"_FillValue": 1e39}), inf_row);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(
        cf.validity(),
        Some(&[true, true, true, true, true, true, true, true][..])
    );

    // Bounds & sentinels are evaluated in packed f32 precision BEFORE scale_factor / add_offset
    let store = make_store(
        serde_json::json!({
            "valid_max": 0.1,
            "_FillValue": 0.05,
            "scale_factor": 10.0,
            "add_offset": 1.0
        }),
        row,
    );
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(win).await.unwrap();
    assert_eq!(cf.dtype(), SampleType::Float64);
    assert_eq!(
        cf.validity(),
        Some(&[true, false, false, true, true, false, false, true][..])
    );
    let vals = cf.as_f64_slice().unwrap();
    assert_eq!(vals[0], f64::from(0.1_f32) * 10.0 + 1.0);
    assert!(vals[1].is_nan());
    assert!(vals[2].is_nan());
    assert_eq!(vals[3], f64::from(0.09_f32) * 10.0 + 1.0);
}

#[tokio::test]
async fn read_cf_window_float16_packed_precision_bounds_and_sentinels_1882() {
    let make_store = |attrs: serde_json::Value, row: [half::f16; 4]| {
        let chunk: Vec<u8> = row
            .into_iter()
            .chain(row)
            .flat_map(half::f16::to_le_bytes)
            .collect();
        crate::fixture::ZarrFixtureBuilder::v3()
            .array_meta(
                "elev",
                &[2, 4],
                &[2, 4],
                "float16",
                &["y", "x"],
                serde_json::json!(0),
                attrs,
            )
            .chunk("elev", &[0, 0], chunk)
            .build_memory()
    };

    let win = PixelWindow::new(0..4, 0..2).unwrap();

    // 0.3 rounds UP in f16 (0.300048828125 > 0.3), exercising the valid_max boundary
    let f16_03 = half::f16::from_f64(0.3);
    let f16_03_above = half::f16::from_bits(f16_03.to_bits() + 1);
    let f16_03_below = half::f16::from_bits(f16_03.to_bits() - 1);
    let f16_01 = half::f16::from_f64(0.1);
    let row_03 = [f16_03, f16_03_above, f16_03_below, f16_01];

    let store = make_store(serde_json::json!({"valid_max": 0.3}), row_03);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let raw = arr.read_window(win.clone()).await.unwrap();
    assert_eq!(raw.dtype(), SampleType::Float16);
    assert_eq!(raw.validity(), None);
    let expected_raw: Vec<f32> = row_03
        .into_iter()
        .chain(row_03)
        .map(half::f16::to_f32)
        .collect();
    assert_eq!(raw.as_f32_slice(), Some(expected_raw.as_slice()));

    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(cf.dtype(), SampleType::Float16);
    assert_eq!(
        cf.validity(),
        Some(&[true, false, true, true, true, false, true, true][..])
    );

    let store = make_store(serde_json::json!({"_FillValue": 0.3}), row_03);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(
        cf.validity(),
        Some(&[false, true, true, true, false, true, true, true][..])
    );

    let store = make_store(serde_json::json!({"missing_value": 0.3}), row_03);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(
        cf.validity(),
        Some(&[false, true, true, true, false, true, true, true][..])
    );

    // 0.1 rounds DOWN in f16 (0.0999755859375 < 0.1), exercising the valid_min boundary
    let f16_01_above = half::f16::from_bits(f16_01.to_bits() + 1);
    let f16_01_below = half::f16::from_bits(f16_01.to_bits() - 1);
    let row_01 = [f16_01, f16_01_above, f16_01_below, f16_03];

    let store = make_store(serde_json::json!({"valid_min": 0.1}), row_01);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(
        cf.validity(),
        Some(&[true, true, false, true, true, true, false, true][..])
    );

    // valid_max = 0.1 also accepts f16(0.1) and rejects immediately-above f16_01_above
    let store = make_store(serde_json::json!({"valid_max": 0.1}), row_01);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(
        cf.validity(),
        Some(&[true, false, true, false, true, false, true, false][..])
    );

    // Finite sentinel overflowing f16 range (65520.0) must not spuriously mask stored ±Inf
    let inf_row = [
        half::f16::INFINITY,
        half::f16::NEG_INFINITY,
        half::f16::from_f64(0.0),
        f16_01,
    ];
    let store = make_store(serde_json::json!({"_FillValue": 65520.0}), inf_row);
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(win.clone()).await.unwrap();
    assert_eq!(
        cf.validity(),
        Some(&[true, true, true, true, true, true, true, true][..])
    );

    // Unwritten Float16 chunk with storage fill_value = 0.3 materializes at f16 precision,
    // stays valid without CF _FillValue, and is masked when CF _FillValue = 0.3 is set
    let make_unwritten_f16_store = |attrs: serde_json::Value| {
        crate::fixture::ZarrFixtureBuilder::v3()
            .array_meta(
                "elev",
                &[2, 2],
                &[2, 2],
                "float16",
                &["y", "x"],
                serde_json::json!(0.3),
                attrs,
            )
            .build_memory()
    };
    let hole_win = PixelWindow::new(0..2, 0..2).unwrap();
    let expected_fill = f16_03.to_f32();
    assert_eq!(f64::from(expected_fill), 0.300_048_828_125_f64);

    let store = make_unwritten_f16_store(serde_json::json!({}));
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let raw = arr.read_window(hole_win.clone()).await.unwrap();
    assert_eq!(raw.as_f32_slice(), Some(&[expected_fill; 4][..]));
    let cf = arr.read_cf_window(hole_win.clone()).await.unwrap();
    assert_eq!(cf.as_f32_slice(), Some(&[expected_fill; 4][..]));
    assert_eq!(cf.validity(), Some(&[true, true, true, true][..]));

    let store = make_unwritten_f16_store(serde_json::json!({"_FillValue": 0.3}));
    let arr = ZarrArray::open(&store, "elev").await.unwrap();
    let cf = arr.read_cf_window(hole_win).await.unwrap();
    assert_eq!(cf.validity(), Some(&[false, false, false, false][..]));
}
