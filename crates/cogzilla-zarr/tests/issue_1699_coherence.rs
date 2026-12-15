//! Regression tests for GitHub issue #1699:
//! 1. Unsupported v3 `chunk_grid.name` & `chunk_key_encoding.name` mark arrays unreadable.
//! 2. Complex `[re, im]` storage fill values (unwritten chunk + missing shard) & malformed fill errors.
//! 3. Invalid v3 `bytes` endianness & unsupported outer codecs around `sharding_indexed`.
//! 4. Rank-checked `dimension_names` / `_ARRAY_DIMENSIONS`.
//! 5. Unlistable Zarr group explicit state vs genuinely empty listed groups (v2 & v3).

use cogzilla_raster::PixelWindow;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use cogzilla_zarr::{
    ArrayMeta, BoxFuture, ChunkKeyEncoding, CodecSpec, CoordValues, Endianness, MemoryStore,
    OpenMode, SampleType, ShardingConfig, StorageFillValue, ZarrArray, ZarrError, ZarrErrorKind,
    ZarrHierarchy, ZarrStore, ZarrVersion, arrange_dims, decode_chunk_bytes, read_coord_1d_values,
    select_variable, select_variables,
};
use serde_json::{Value, json};

fn v3_arr_meta(shape: &[u64], dtype: &str, fill: Value, codecs: Value) -> Value {
    json!({
        "zarr_format": 3, "node_type": "array", "shape": shape, "data_type": dtype,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": shape}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": fill, "codecs": codecs, "attributes": {}
    })
}

fn sharding_codec(inner_codecs: Value, index_codecs: Value) -> Value {
    json!({
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [2, 2],
            "codecs": inner_codecs,
            "index_codecs": index_codecs,
            "index_location": "end"
        }
    })
}

/// Wrapper around [`MemoryStore`] that serves `get` / `get_range` normally but returns `Ok(None)`
/// from `list_dir` (modeling a plain HTTP origin without directory listing).
#[derive(Debug)]
struct NonListingStore(MemoryStore);

impl ZarrStore for NonListingStore {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.0.get(key)
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.0.get_range(key, start, end)
    }

    fn list_dir<'a>(
        &'a self,
        _prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        Box::pin(async { Ok(None) })
    }
}

#[tokio::test]
async fn unsupported_v3_chunk_key_encoding_and_chunk_grid_list_but_fail_reads() {
    let mut custom_key = v3_arr_meta(
        &[2, 2],
        "float32",
        json!(42.0),
        json!([{"name": "bytes", "configuration": {"endian": "little"}}]),
    );
    custom_key["chunk_key_encoding"] =
        json!({"name": "custom_prefix", "configuration": {"separator": "/"}});
    let mut custom_grid = v3_arr_meta(
        &[2, 2],
        "float32",
        json!(42.0),
        json!([{"name": "bytes", "configuration": {"endian": "little"}}]),
    );
    custom_grid["chunk_grid"] =
        json!({"name": "rectilinear", "configuration": {"chunk_shapes": [[2], [2]]}});
    let non_fill: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let store = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .meta_file("custom_key/zarr.json", custom_key)
        .meta_file("custom_grid/zarr.json", custom_grid)
        .array_meta(
            "good",
            &[2, 2],
            &[2, 2],
            "float32",
            &["y", "x"],
            json!(7.0),
            json!({}),
        )
        .raw_file("custom_key/custom/0/0", non_fill)
        .build_memory();

    // Listing succeeds and exposes all three arrays.
    let h = ZarrHierarchy::open(&store).await.unwrap();
    let custom_key_meta = h.array("custom_key").unwrap();
    let custom_grid_meta = h.array("custom_grid").unwrap();
    assert!(custom_key_meta.unreadable.is_some());
    assert!(custom_grid_meta.unreadable.is_some());

    // Selecting or opening either unsupported array returns an explicit unsupported error.
    let err_key = select_variable(&h, None, Some("custom_key")).unwrap_err();
    assert_eq!(err_key.kind(), ZarrErrorKind::Unsupported, "{err_key}");
    assert!(
        err_key.to_string().contains("custom_prefix"),
        "expected encoding name in error: {err_key}"
    );

    let err_grid = select_variable(&h, None, Some("custom_grid")).unwrap_err();
    assert_eq!(err_grid.kind(), ZarrErrorKind::Unsupported, "{err_grid}");
    assert!(
        err_grid.to_string().contains("rectilinear"),
        "expected grid name in error: {err_grid}"
    );

    let err_open_key = ZarrArray::open(&store, "/custom_key").await.unwrap_err();
    assert_eq!(
        err_open_key.kind(),
        ZarrErrorKind::Unsupported,
        "{err_open_key}"
    );

    let err_open_grid = ZarrArray::open(&store, "/custom_grid").await.unwrap_err();
    assert_eq!(
        err_open_grid.kind(),
        ZarrErrorKind::Unsupported,
        "{err_open_grid}"
    );

    // The valid sibling array in the same store remains readable.
    let good = ZarrArray::open(&store, "/good").await.unwrap();
    let win = good
        .read_window(PixelWindow::new(0..2, 0..2).unwrap())
        .await
        .unwrap();
    assert_eq!(win.as_f32_slice(), Some([7.0, 7.0, 7.0, 7.0].as_slice()));
}

#[tokio::test]
async fn complex64_fill_propagates_through_unwritten_chunk_and_missing_shard_and_rejects_malformed()
{
    // 1. Unsharded complex64 with fill_value [2, 3] and no written chunks.
    let store = ZarrFixtureBuilder::v3()
        .array_meta(
            "",
            &[2, 2],
            &[2, 2],
            "complex64",
            &["y", "x"],
            json!([2, 3]),
            json!({}),
        )
        .build_memory();

    let arr = ZarrArray::open(&store, "/").await.unwrap();
    assert_eq!(
        arr.meta().fill_value_typed,
        Some(StorageFillValue::Complex(2.0, 3.0))
    );
    assert!(arr.meta().has_fill_value());
    let win = arr
        .read_window(PixelWindow::new(0..2, 0..2).unwrap())
        .await
        .unwrap();
    assert_eq!(win.as_complex_f32_slice(), Some([(2.0, 3.0); 4].as_slice()));

    // 2. Sharded complex64 with fill_value [2, 3] and missing shard.
    let le_bytes = json!([{"name": "bytes", "configuration": {"endian": "little"}}]);
    let sharded_store = ZarrFixtureBuilder::v3()
        .meta_file(
            "zarr.json",
            v3_arr_meta(
                &[4, 4],
                "complex64",
                json!([2, 3]),
                json!([sharding_codec(le_bytes.clone(), le_bytes.clone())]),
            ),
        )
        .build_memory();

    let sharded_arr = ZarrArray::open(&sharded_store, "/").await.unwrap();
    let sharded_win = sharded_arr
        .read_window(PixelWindow::new(0..2, 0..2).unwrap())
        .await
        .unwrap();
    assert_eq!(
        sharded_win.as_complex_f32_slice(),
        Some([(2.0, 3.0); 4].as_slice())
    );

    // 3. Special float strings inside complex [re, im].
    let special_meta = ArrayMeta::from_v3_value(&v3_arr_meta(
        &[2, 2],
        "complex128",
        json!(["NaN", "-Infinity"]),
        le_bytes.clone(),
    ))
    .unwrap();
    match special_meta.storage_fill_complex() {
        Some((re, im)) => {
            assert!(re.is_nan());
            assert_eq!(im, f64::NEG_INFINITY);
        }
        other => panic!("expected Some((NaN, -inf)), got {other:?}"),
    }

    // 4. Malformed scalar fill on complex64 returns BadField naming `fill_value`.
    let err = ArrayMeta::from_v3_value(&v3_arr_meta(
        &[2, 2],
        "complex64",
        json!(2.0),
        le_bytes.clone(),
    ))
    .unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::BadField {
                field: "fill_value",
                ..
            }
        ),
        "expected BadField(fill_value), got {err:?}"
    );

    // 5. Malformed scalar fill on float32 also returns BadField naming `fill_value`.
    let err_scalar = ArrayMeta::from_v3_value(&v3_arr_meta(
        &[2, 2],
        "float32",
        json!("not-a-float"),
        le_bytes,
    ))
    .unwrap_err();
    assert!(
        matches!(
            err_scalar,
            ZarrError::BadField {
                field: "fill_value",
                ..
            }
        ),
        "expected BadField(fill_value), got {err_scalar:?}"
    );
}

#[test]
fn invalid_bytes_endianness_and_outer_sharding_codecs_are_rejected() {
    // 1. Invalid endianness string in v3 bytes codec fails at metadata parse.
    let bad_endian = v3_arr_meta(
        &[2, 2],
        "float32",
        json!(0.0),
        json!([{"name": "bytes", "configuration": {"endian": "middle"}}]),
    );
    let err = ArrayMeta::from_v3_value(&bad_endian).unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::BadField {
                field: "codecs[].configuration.endian",
                ..
            }
        ),
        "expected BadField for endian, got {err:?}"
    );

    // 2. Invalid endianness in manually constructed ArrayMeta fails in decode_chunk_bytes.
    let manual_bad_endian = ArrayMeta {
        version: ZarrVersion::V3,
        shape: vec![2, 2],
        chunk_shape: vec![2, 2],
        dtype: SampleType::Float32,
        string_dtype: None,
        endianness: Endianness::Little,
        fill_value: Some(0.0),
        fill_value_typed: Some(StorageFillValue::Float(0.0)),
        codecs: vec![CodecSpec {
            name: "bytes".into(),
            configuration: serde_json::json!({"endian": "pdp11"}),
        }],
        chunk_key: ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: None,
        attributes: Default::default(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    };
    let err_decode = decode_chunk_bytes(&manual_bad_endian, &[0u8; 16], "c/0/0").unwrap_err();
    assert!(
        matches!(
            err_decode,
            ZarrError::BadField {
                field: "codecs[].configuration.endian",
                ..
            }
        ),
        "expected BadField from decode_chunk_bytes, got {err_decode:?}"
    );

    // 3. Unsupported outer codec around sharding_indexed is rejected (both after and before).
    let le = json!([{"name": "bytes", "configuration": {"endian": "little"}}]);
    let be = json!([{"name": "bytes", "configuration": {"endian": "big"}}]);
    for codecs in [
        json!([sharding_codec(le.clone(), le.clone()), {"name": "gzip", "configuration": {"level": 1}}]),
        json!([{"name": "transpose", "configuration": {"order": [1, 0]}}, sharding_codec(be.clone(), le.clone())]),
    ] {
        let meta =
            ArrayMeta::from_v3_value(&v3_arr_meta(&[4, 4], "float32", json!(0.0), codecs)).unwrap();
        let err = ShardingConfig::from_meta(&meta).unwrap_err();
        assert_eq!(err.kind(), ZarrErrorKind::Unsupported, "{err}");
    }

    // 4. Valid big-endian inner `bytes` inside `sharding_indexed` continues to succeed.
    let meta = ArrayMeta::from_v3_value(&v3_arr_meta(
        &[4, 4],
        "float32",
        json!(0.0),
        json!([sharding_codec(be, le)]),
    ))
    .unwrap();
    assert!(ShardingConfig::from_meta(&meta).unwrap().is_some());
}

#[tokio::test]
async fn overlong_dimension_names_fails_cleanly_at_open() {
    // v3 overlong dimension_names
    let store = ZarrFixtureBuilder::v3()
        .array_meta(
            "",
            &[2, 2],
            &[2, 2],
            "float32",
            &["extra0", "extra1", "y", "x"],
            json!(0.0),
            json!({}),
        )
        .build_memory();
    let err = ZarrArray::open(&store, "/").await.unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::BadField {
                field: "dimension_names",
                ..
            }
        ),
        "expected BadField(dimension_names), got {err:?}"
    );

    // v2 overlong _ARRAY_DIMENSIONS
    let store_v2 = ZarrFixtureBuilder::v2()
        .array_meta(
            "",
            &[2, 2],
            &[2, 2],
            "<f4",
            &["extra0", "y", "x"],
            json!(0.0),
            json!({}),
        )
        .build_memory();
    let err_v2 = ZarrArray::open(&store_v2, "/").await.unwrap_err();
    assert!(
        matches!(
            err_v2,
            ZarrError::BadField {
                field: "_ARRAY_DIMENSIONS",
                ..
            }
        ),
        "expected BadField(_ARRAY_DIMENSIONS), got {err_v2:?}"
    );

    // Defense-in-depth in arrange_dims for manually constructed ArrayMeta
    let manual = ArrayMeta {
        version: ZarrVersion::V3,
        shape: vec![2, 2],
        chunk_shape: vec![2, 2],
        dtype: SampleType::Float32,
        string_dtype: None,
        endianness: Endianness::Little,
        fill_value: Some(0.0),
        fill_value_typed: Some(StorageFillValue::Float(0.0)),
        codecs: vec![],
        chunk_key: ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: Some(vec![
            Some("a".into()),
            Some("b".into()),
            Some("y".into()),
            Some("x".into()),
        ]),
        attributes: Default::default(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    };
    let err_arrange = arrange_dims(&manual).unwrap_err();
    assert!(
        matches!(
            err_arrange,
            ZarrError::BadField {
                field: "dimension_names",
                ..
            }
        ),
        "expected BadField(dimension_names) from arrange_dims, got {err_arrange:?}"
    );
}

#[tokio::test]
async fn unlistable_group_is_distinguished_from_genuinely_empty_group_in_v2_and_v3() {
    // --- V3 ---
    let v3_empty_listed = ZarrFixtureBuilder::v3().build_memory();
    let h_v3_empty = ZarrHierarchy::open(&v3_empty_listed).await.unwrap();
    assert_eq!(h_v3_empty.open_mode, OpenMode::V3Walked);
    assert!(!h_v3_empty.is_unlistable());

    let v3_non_listing = NonListingStore(
        ZarrFixtureBuilder::v3()
            .array_meta(
                "temp",
                &[2, 2],
                &[2, 2],
                "float32",
                &["y", "x"],
                json!(1.0),
                json!({}),
            )
            .build_memory(),
    );
    let h_v3_unlistable = ZarrHierarchy::open(&v3_non_listing).await.unwrap();
    assert_eq!(h_v3_unlistable.open_mode, OpenMode::V3Unlistable);
    assert!(h_v3_unlistable.is_unlistable());

    // Selecting or opening on an unlistable group reports UnsupportedOperation (not empty group).
    let err_v3_sel = select_variable(&h_v3_unlistable, None, Some("temp")).unwrap_err();
    assert_eq!(
        err_v3_sel.kind(),
        ZarrErrorKind::Unsupported,
        "{err_v3_sel}"
    );
    let err_v3_open = ZarrArray::open(&v3_non_listing, "/temp").await.unwrap_err();
    assert_eq!(
        err_v3_open.kind(),
        ZarrErrorKind::Unsupported,
        "{err_v3_open}"
    );

    // --- V2 ---
    let v2_empty_listed = ZarrFixtureBuilder::v2().build_memory();
    let h_v2_empty = ZarrHierarchy::open(&v2_empty_listed).await.unwrap();
    assert_eq!(h_v2_empty.open_mode, OpenMode::V2Walked);
    assert!(!h_v2_empty.is_unlistable());

    let v2_non_listing = NonListingStore(
        ZarrFixtureBuilder::v2()
            .array_meta(
                "temp",
                &[2, 2],
                &[2, 2],
                "<f4",
                &["y", "x"],
                json!(1.0),
                json!({}),
            )
            .build_memory(),
    );
    let h_v2_unlistable = ZarrHierarchy::open(&v2_non_listing).await.unwrap();
    assert_eq!(h_v2_unlistable.open_mode, OpenMode::V2Unlistable);
    assert!(h_v2_unlistable.is_unlistable());

    let err_v2_sel = select_variable(&h_v2_unlistable, None, Some("temp")).unwrap_err();
    assert_eq!(
        err_v2_sel.kind(),
        ZarrErrorKind::Unsupported,
        "{err_v2_sel}"
    );

    // Consolidated store and root array on NonListingStore still succeed normally.
    let root_arr_store = NonListingStore(
        ZarrFixtureBuilder::v3()
            .array_meta(
                "",
                &[2, 2],
                &[2, 2],
                "float32",
                &["y", "x"],
                json!(5.0),
                json!({}),
            )
            .build_memory(),
    );
    let h_root = ZarrHierarchy::open(&root_arr_store).await.unwrap();
    assert_eq!(h_root.open_mode, OpenMode::V3RootArray);
    assert!(!h_root.is_unlistable());
}

/// Store that lists the root directory normally but returns `Ok(None)` when listing a specific
/// subgroup prefix (modeling partial directory listing / per-group unlistability).
#[derive(Debug)]
struct PartiallyListingStore {
    inner: MemoryStore,
    unlistable_prefix: String,
}

impl ZarrStore for PartiallyListingStore {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get(key)
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get_range(key, start, end)
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        let norm = prefix.trim_matches('/').to_string();
        if norm == self.unlistable_prefix {
            Box::pin(async { Ok(None) })
        } else {
            self.inner.list_dir(prefix)
        }
    }
}

#[tokio::test]
async fn per_group_unlistable_preserves_known_siblings_and_reports_unlistable_in_single_and_multi_select()
 {
    let backing = ZarrFixtureBuilder::v3()
        .array_meta(
            "known",
            &[2, 2],
            &[2, 2],
            "float32",
            &["y", "x"],
            json!(3.5),
            json!({}),
        )
        .group("opaque", json!({}))
        .array_meta(
            "opaque/hidden",
            &[2, 2],
            &[2, 2],
            "float32",
            &["y", "x"],
            json!(9.0),
            json!({}),
        )
        .build_memory();

    let store = PartiallyListingStore {
        inner: backing,
        unlistable_prefix: "opaque".into(),
    };
    let h = ZarrHierarchy::open(&store).await.unwrap();
    assert!(h.is_unlistable());
    assert!(!h.is_group_unlistable(None));
    assert!(h.is_group_unlistable(Some("opaque")));

    // Known sibling array in the listable root succeeds in single-, multi-variable, and ZarrArray::open.
    let single = select_variable(&h, None, Some("known")).unwrap();
    assert_eq!(single.name, "known");
    let multi = select_variables(&h, None, &["known".to_string()]).unwrap();
    assert_eq!(multi.len(), 1);
    assert_eq!(multi[0].name, "known");
    let arr = ZarrArray::open(&store, "/known").await.unwrap();
    let win = arr
        .read_window(PixelWindow::new(0..2, 0..2).unwrap())
        .await
        .unwrap();
    assert_eq!(win.as_f32_slice(), Some([3.5; 4].as_slice()));

    // Missing name in the listable root still reports VariableNotFound.
    let err_missing = select_variable(&h, None, Some("does_not_exist")).unwrap_err();
    assert!(
        matches!(err_missing, ZarrError::VariableNotFound { .. }),
        "expected VariableNotFound in listable root, got {err_missing:?}"
    );

    // Unknown name under the unlistable subgroup reports UnsupportedOperation in both selectors.
    let err_single = select_variable(&h, Some("opaque"), Some("hidden")).unwrap_err();
    assert_eq!(
        err_single.kind(),
        ZarrErrorKind::Unsupported,
        "{err_single}"
    );
    let err_multi = select_variables(&h, Some("opaque"), &["hidden".to_string()]).unwrap_err();
    assert_eq!(err_multi.kind(), ZarrErrorKind::Unsupported, "{err_multi}");
    let err_open = ZarrArray::open(&store, "/opaque/hidden").await.unwrap_err();
    assert_eq!(err_open.kind(), ZarrErrorKind::Unsupported, "{err_open}");
}

#[tokio::test]
async fn complex_fill_cf_validity_distinguishes_v2_v3_cf_and_v3_storage_only() {
    let written_chunk: Vec<u8> = [(2.0f32, 3.0f32), (2.0f32, 4.0f32)]
        .into_iter()
        .flat_map(|(re, im)| [re.to_le_bytes(), im.to_le_bytes()].concat())
        .collect();

    // 1. Zarr v2 with storage fill_value = [2, 3]:
    //    - chunk 0 (written): (2, 3) invalid, (2, 4) valid
    //    - chunk 1 (unwritten): materializes (2, 3) -> both invalid
    let v2_store = ZarrFixtureBuilder::v2()
        .array_meta(
            "",
            &[2, 2],
            &[1, 2],
            "<c8",
            &["y", "x"],
            json!([2, 3]),
            json!({}),
        )
        .chunk("", &[0, 0], written_chunk.clone())
        .build_memory();

    let v2_arr = ZarrArray::open(&v2_store, "/").await.unwrap();
    let v2_win = v2_arr
        .read_cf_window(PixelWindow::new(0..2, 0..2).unwrap())
        .await
        .unwrap();
    assert_eq!(
        v2_win.as_complex_f32_slice(),
        Some([(2.0, 3.0), (2.0, 4.0), (2.0, 3.0), (2.0, 3.0)].as_slice())
    );
    assert_eq!(v2_win.is_valid(0, 0), Some(false));
    assert_eq!(v2_win.is_valid(1, 0), Some(true));
    assert_eq!(v2_win.is_valid(0, 1), Some(false));
    assert_eq!(v2_win.is_valid(1, 1), Some(false));

    // 2. Zarr v3 with explicit CF _FillValue = [2, 3]:
    //    (2, 3) is invalid (both written and unwritten), (2, 4) is valid.
    let v3_cf_store = ZarrFixtureBuilder::v3()
        .array_meta(
            "",
            &[2, 2],
            &[1, 2],
            "complex64",
            &["y", "x"],
            json!([2, 3]),
            json!({"_FillValue": [2, 3]}),
        )
        .chunk("", &[0, 0], written_chunk.clone())
        .build_memory();

    let v3_cf_arr = ZarrArray::open(&v3_cf_store, "/").await.unwrap();
    let v3_cf_win = v3_cf_arr
        .read_cf_window(PixelWindow::new(0..2, 0..2).unwrap())
        .await
        .unwrap();
    assert_eq!(v3_cf_win.is_valid(0, 0), Some(false));
    assert_eq!(v3_cf_win.is_valid(1, 0), Some(true));
    assert_eq!(v3_cf_win.is_valid(0, 1), Some(false));
    assert_eq!(v3_cf_win.is_valid(1, 1), Some(false));

    // 3. Zarr v3 with storage-only fill_value = [2, 3] and NO CF _FillValue:
    //    both (2, 3) and (2, 4) — written and unwritten — remain valid.
    let v3_storage_store = ZarrFixtureBuilder::v3()
        .array_meta(
            "",
            &[2, 2],
            &[1, 2],
            "complex64",
            &["y", "x"],
            json!([2, 3]),
            json!({}),
        )
        .chunk("", &[0, 0], written_chunk)
        .build_memory();

    let v3_storage_arr = ZarrArray::open(&v3_storage_store, "/").await.unwrap();
    let v3_storage_win = v3_storage_arr
        .read_cf_window(PixelWindow::new(0..2, 0..2).unwrap())
        .await
        .unwrap();
    assert_eq!(v3_storage_win.is_valid(0, 0), Some(true));
    assert_eq!(v3_storage_win.is_valid(0, 1), Some(true));
    assert_eq!(v3_storage_win.is_valid(1, 0), Some(true));
    assert_eq!(v3_storage_win.is_valid(1, 1), Some(true));
}

#[tokio::test]
async fn consolidated_only_int64_coordinate_preserves_exact_fill_above_2_to_53() {
    // Consolidated-only store: NO loose `time/zarr.json` key in the store, and NO written chunks.
    let exact_fill: i64 = 9_007_199_254_740_993; // 2^53 + 1 (rounds to 9007199254740992 in f64)
    let mut store = MemoryStore::new();
    let root = json!({
        "zarr_format": 3, "node_type": "group", "attributes": {},
        "consolidated_metadata": {
            "kind": "inline",
            "metadata": {
                "time": v3_arr_meta(&[2], "int64", json!(exact_fill), json!([{"name": "bytes", "configuration": {"endian": "little"}}]))
            }
        }
    });
    store.insert("zarr.json", serde_json::to_vec(&root).unwrap());

    let h = ZarrHierarchy::open(&store).await.unwrap();
    let coord_meta = h.array("time").unwrap();
    assert_eq!(coord_meta.storage_fill_i64(), Some(exact_fill));

    let values = read_coord_1d_values(&store, "time", coord_meta)
        .await
        .unwrap();
    assert_eq!(values, CoordValues::Int64(vec![exact_fill, exact_fill]));
}

#[test]
fn malformed_v3_separator_and_missing_or_null_endian_are_rejected() {
    // 1. Multi-character separator "//" and empty separator "" are rejected.
    for bad_sep in ["//", "", "..", "-"] {
        let mut meta = v3_arr_meta(&[2, 2], "uint8", json!(0), json!([{"name": "bytes"}]));
        meta["chunk_key_encoding"] =
            json!({"name": "default", "configuration": {"separator": bad_sep}});
        let err = ArrayMeta::from_v3_value(&meta).unwrap_err();
        assert!(
            matches!(
                err,
                ZarrError::BadField {
                    field: "chunk_key_encoding.configuration.separator",
                    ..
                }
            ),
            "expected BadField(separator) for {bad_sep:?}, got {err:?}"
        );
    }

    // 2. Omitted or null `endian` on uint16 (multi-byte dtype) is rejected.
    for bad_bytes_codec in [
        json!({"name": "bytes", "configuration": {"endian": null}}),
        json!({"name": "bytes", "configuration": {}}),
        json!({"name": "bytes"}),
    ] {
        let err = ArrayMeta::from_v3_value(&v3_arr_meta(
            &[2, 2],
            "uint16",
            json!(0),
            json!([bad_bytes_codec]),
        ))
        .unwrap_err();
        assert!(
            matches!(
                err,
                ZarrError::BadField {
                    field: "codecs[].configuration.endian",
                    ..
                }
            ),
            "expected BadField(endian) for uint16 bytes codec, got {err:?}"
        );
    }

    // 3. Omitted `endian` on 1-byte uint8 is allowed per Zarr v3 spec.
    assert!(
        ArrayMeta::from_v3_value(&v3_arr_meta(
            &[2, 2],
            "uint8",
            json!(0),
            json!([{"name": "bytes", "configuration": {}}])
        ))
        .is_ok()
    );

    // 4. Omitted or null `endian` on shard index `bytes` codec (always uint64) is rejected,
    //    even when the array itself is 1-byte uint8.
    for bad_idx_codec in [
        json!({"name": "bytes", "configuration": {"endian": null}}),
        json!({"name": "bytes", "configuration": {}}),
    ] {
        let meta = ArrayMeta::from_v3_value(&v3_arr_meta(
            &[4, 4],
            "uint8",
            json!(0),
            json!([sharding_codec(
                json!([{"name": "bytes", "configuration": {}}]),
                json!([bad_idx_codec])
            )]),
        ))
        .unwrap();
        let err = ShardingConfig::from_meta(&meta).unwrap_err();
        assert!(
            matches!(
                err,
                ZarrError::BadField {
                    field: "sharding_indexed.index_codecs[].configuration.endian",
                    ..
                }
            ),
            "expected BadField(index endian), got {err:?}"
        );
    }
}

#[test]
fn unrepresentable_integer_fill_values_are_rejected_at_parse() {
    for bad_fill in [json!(256), json!(-1), json!(1.5)] {
        let err = ArrayMeta::from_v3_value(&v3_arr_meta(
            &[2, 2],
            "uint8",
            bad_fill.clone(),
            json!([{"name": "bytes"}]),
        ))
        .unwrap_err();
        assert!(
            matches!(
                err,
                ZarrError::BadField {
                    field: "fill_value",
                    ..
                }
            ),
            "expected BadField(fill_value) for uint8 fill {bad_fill}, got {err:?}"
        );
    }

    // Valid uint8 boundary values still parse cleanly.
    for ok_fill in [json!(0), json!(255)] {
        assert!(
            ArrayMeta::from_v3_value(&v3_arr_meta(
                &[2, 2],
                "uint8",
                ok_fill,
                json!([{"name": "bytes"}])
            ))
            .is_ok()
        );
    }
}
