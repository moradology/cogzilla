//! Regression tests for GitHub issue #1699:
//! 1. Unsupported v3 `chunk_grid.name` & `chunk_key_encoding.name` mark arrays unreadable.
//! 2. Complex `[re, im]` storage fill values (unwritten chunk + missing shard) & malformed fill errors.
//! 3. Invalid v3 `bytes` endianness & unsupported outer codecs around `sharding_indexed`.
//! 4. Rank-checked `dimension_names` / `_ARRAY_DIMENSIONS`.
//! 5. Unlistable Zarr group explicit state vs genuinely empty listed groups (v2 & v3).

use cogzilla_raster::PixelWindow;
use cogzilla_zarr::{
    ArrayMeta, BoxFuture, ChunkKeyEncoding, CodecSpec, CoordValues, Endianness, MemoryStore,
    OpenMode, SampleType, ShardingConfig, StorageFillValue, ZarrArray, ZarrError, ZarrErrorKind,
    ZarrHierarchy, ZarrStore, ZarrVersion, arrange_dims, decode_chunk_bytes, read_coord_1d_values,
    select_variable, select_variables,
};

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
    let mut store = MemoryStore::new();
    let root = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {},
        "consolidated_metadata": {
            "kind": "inline",
            "metadata": {
                "custom_key": {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [2, 2],
                    "data_type": "float32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
                    "chunk_key_encoding": {"name": "custom_prefix", "configuration": {"separator": "/"}},
                    "fill_value": 42.0,
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "dimension_names": ["y", "x"],
                    "attributes": {}
                },
                "custom_grid": {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [2, 2],
                    "data_type": "float32",
                    "chunk_grid": {"name": "rectilinear", "configuration": {"chunk_shapes": [[2], [2]]}},
                    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                    "fill_value": 42.0,
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "dimension_names": ["y", "x"],
                    "attributes": {}
                },
                "good": {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [2, 2],
                    "data_type": "float32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
                    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                    "fill_value": 7.0,
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "dimension_names": ["y", "x"],
                    "attributes": {}
                }
            }
        }
    });
    store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
    // Store non-fill data under the custom key to prove reads don't silently return fill_value=42.0
    let non_fill: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    store.insert("custom_key/custom/0/0", non_fill);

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
    assert_eq!(err_open_key.kind(), ZarrErrorKind::Unsupported, "{err_open_key}");

    let err_open_grid = ZarrArray::open(&store, "/custom_grid").await.unwrap_err();
    assert_eq!(err_open_grid.kind(), ZarrErrorKind::Unsupported, "{err_open_grid}");

    // The valid sibling array in the same store remains readable.
    let good = ZarrArray::open(&store, "/good").await.unwrap();
    let win = good
        .read_window(PixelWindow::new(0..2, 0..2).unwrap())
        .await
        .unwrap();
    assert_eq!(win.as_f32_slice(), Some([7.0, 7.0, 7.0, 7.0].as_slice()));
}

#[tokio::test]
async fn complex64_fill_propagates_through_unwritten_chunk_and_missing_shard_and_rejects_malformed() {
    // 1. Unsharded complex64 with fill_value [2, 3] and no written chunks.
    let mut store = MemoryStore::new();
    let unsharded = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "complex64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": [2, 3],
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y", "x"],
        "attributes": {}
    });
    store.insert("zarr.json", serde_json::to_vec(&unsharded).unwrap());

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
    assert_eq!(
        win.as_complex_f32_slice(),
        Some([(2.0, 3.0); 4].as_slice())
    );

    // 2. Sharded complex64 with fill_value [2, 3] and missing shard.
    let mut sharded_store = MemoryStore::new();
    let sharded = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "complex64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": [2, 3],
        "codecs": [{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [2, 2],
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "index_location": "end"
            }
        }],
        "dimension_names": ["y", "x"],
        "attributes": {}
    });
    sharded_store.insert("zarr.json", serde_json::to_vec(&sharded).unwrap());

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
    let special = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "complex128",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "fill_value": ["NaN", "-Infinity"],
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
    });
    let special_meta = ArrayMeta::from_v3_value(&special).unwrap();
    match special_meta.storage_fill_complex() {
        Some((re, im)) => {
            assert!(re.is_nan());
            assert_eq!(im, f64::NEG_INFINITY);
        }
        other => panic!("expected Some((NaN, -inf)), got {other:?}"),
    }

    // 4. Malformed scalar fill on complex64 returns BadField naming `fill_value`.
    let bad_complex = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "complex64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "fill_value": 2.0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
    });
    let err = ArrayMeta::from_v3_value(&bad_complex).unwrap_err();
    assert!(
        matches!(err, ZarrError::BadField { field: "fill_value", .. }),
        "expected BadField(fill_value), got {err:?}"
    );

    // 5. Malformed scalar fill on float32 also returns BadField naming `fill_value`.
    let bad_scalar = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "fill_value": "not-a-float",
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
    });
    let err_scalar = ArrayMeta::from_v3_value(&bad_scalar).unwrap_err();
    assert!(
        matches!(err_scalar, ZarrError::BadField { field: "fill_value", .. }),
        "expected BadField(fill_value), got {err_scalar:?}"
    );
}

#[test]
fn invalid_bytes_endianness_and_outer_sharding_codecs_are_rejected() {
    // 1. Invalid endianness string in v3 bytes codec fails at metadata parse.
    let bad_endian = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "fill_value": 0.0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "middle"}}]
    });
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
    for codecs in [
        serde_json::json!([
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_location": "end"
                }
            },
            {"name": "gzip", "configuration": {"level": 1}}
        ]),
        serde_json::json!([
            {"name": "transpose", "configuration": {"order": [1, 0]}},
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "big"}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_location": "end"
                }
            }
        ]),
    ] {
        let meta_val = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "fill_value": 0.0,
            "codecs": codecs
        });
        let meta = ArrayMeta::from_v3_value(&meta_val).unwrap();
        let err = ShardingConfig::from_meta(&meta).unwrap_err();
        assert_eq!(err.kind(), ZarrErrorKind::Unsupported, "{err}");
    }

    // 4. Valid big-endian inner `bytes` inside `sharding_indexed` continues to succeed.
    let valid_be_shard = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
        "fill_value": 0.0,
        "codecs": [{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [2, 2],
                "codecs": [{"name": "bytes", "configuration": {"endian": "big"}}],
                "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "index_location": "end"
            }
        }]
    });
    let meta = ArrayMeta::from_v3_value(&valid_be_shard).unwrap();
    assert!(ShardingConfig::from_meta(&meta).unwrap().is_some());
}

#[tokio::test]
async fn overlong_dimension_names_fails_cleanly_at_open() {
    // v3 overlong dimension_names
    let mut store = MemoryStore::new();
    let bad_v3 = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "fill_value": 0.0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["extra0", "extra1", "y", "x"]
    });
    store.insert("zarr.json", serde_json::to_vec(&bad_v3).unwrap());
    let err = ZarrArray::open(&store, "/").await.unwrap_err();
    assert!(
        matches!(err, ZarrError::BadField { field: "dimension_names", .. }),
        "expected BadField(dimension_names), got {err:?}"
    );

    // v2 overlong _ARRAY_DIMENSIONS
    let mut store_v2 = MemoryStore::new();
    store_v2.insert(
        ".zarray",
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f4","compressor":null,"fill_value":0.0,"order":"C","filters":null}"#,
    );
    store_v2.insert(
        ".zattrs",
        br#"{"_ARRAY_DIMENSIONS":["extra0","y","x"]}"#,
    );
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
    let mut v3_empty_listed = MemoryStore::new();
    v3_empty_listed.insert(
        "zarr.json",
        br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#,
    );
    let h_v3_empty = ZarrHierarchy::open(&v3_empty_listed).await.unwrap();
    assert_eq!(h_v3_empty.open_mode, OpenMode::V3Walked);
    assert!(!h_v3_empty.is_unlistable());

    let mut v3_backing = MemoryStore::new();
    v3_backing.insert(
        "zarr.json",
        br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#,
    );
    v3_backing.insert(
        "temp/zarr.json",
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"fill_value":1.0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}"#,
    );
    let v3_non_listing = NonListingStore(v3_backing);
    let h_v3_unlistable = ZarrHierarchy::open(&v3_non_listing).await.unwrap();
    assert_eq!(h_v3_unlistable.open_mode, OpenMode::V3Unlistable);
    assert!(h_v3_unlistable.is_unlistable());

    // Selecting or opening on an unlistable group reports UnsupportedOperation (not empty group).
    let err_v3_sel = select_variable(&h_v3_unlistable, None, Some("temp")).unwrap_err();
    assert_eq!(err_v3_sel.kind(), ZarrErrorKind::Unsupported, "{err_v3_sel}");
    let err_v3_open = ZarrArray::open(&v3_non_listing, "/temp").await.unwrap_err();
    assert_eq!(err_v3_open.kind(), ZarrErrorKind::Unsupported, "{err_v3_open}");

    // --- V2 ---
    let mut v2_empty_listed = MemoryStore::new();
    v2_empty_listed.insert(".zgroup", br#"{"zarr_format":2}"#);
    let h_v2_empty = ZarrHierarchy::open(&v2_empty_listed).await.unwrap();
    assert_eq!(h_v2_empty.open_mode, OpenMode::V2Walked);
    assert!(!h_v2_empty.is_unlistable());

    let mut v2_backing = MemoryStore::new();
    v2_backing.insert(".zgroup", br#"{"zarr_format":2}"#);
    v2_backing.insert(
        "temp/.zarray",
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<f4","compressor":null,"fill_value":1.0,"order":"C","filters":null}"#,
    );
    let v2_non_listing = NonListingStore(v2_backing);
    let h_v2_unlistable = ZarrHierarchy::open(&v2_non_listing).await.unwrap();
    assert_eq!(h_v2_unlistable.open_mode, OpenMode::V2Unlistable);
    assert!(h_v2_unlistable.is_unlistable());

    let err_v2_sel = select_variable(&h_v2_unlistable, None, Some("temp")).unwrap_err();
    assert_eq!(err_v2_sel.kind(), ZarrErrorKind::Unsupported, "{err_v2_sel}");

    // Consolidated store and root array on NonListingStore still succeed normally.
    let mut root_arr_backing = MemoryStore::new();
    root_arr_backing.insert(
        "zarr.json",
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"fill_value":5.0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}]}"#,
    );
    let root_arr_store = NonListingStore(root_arr_backing);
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
    let mut backing = MemoryStore::new();
    backing.insert(
        "zarr.json",
        br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#,
    );
    backing.insert(
        "known/zarr.json",
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"fill_value":3.5,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{}}"#,
    );
    backing.insert(
        "opaque/zarr.json",
        br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#,
    );
    backing.insert(
        "opaque/hidden/zarr.json",
        br#"{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"float32","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[2,2]}},"fill_value":9.0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"dimension_names":["y","x"],"attributes":{}}"#,
    );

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
    assert_eq!(err_single.kind(), ZarrErrorKind::Unsupported, "{err_single}");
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
    let mut v2_store = MemoryStore::new();
    v2_store.insert(
        ".zarray",
        br#"{"zarr_format":2,"shape":[2,2],"chunks":[1,2],"dtype":"<c8","compressor":null,"fill_value":[2,3],"order":"C","filters":null}"#,
    );
    v2_store.insert("0.0", written_chunk.clone());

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
    let mut v3_cf_store = MemoryStore::new();
    let v3_cf_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "complex64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": [2, 3],
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y", "x"],
        "attributes": {"_FillValue": [2, 3]}
    });
    v3_cf_store.insert("zarr.json", serde_json::to_vec(&v3_cf_meta).unwrap());
    v3_cf_store.insert("c/0/0", written_chunk.clone());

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
    let mut v3_storage_store = MemoryStore::new();
    let v3_storage_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "complex64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": [2, 3],
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["y", "x"],
        "attributes": {}
    });
    v3_storage_store.insert("zarr.json", serde_json::to_vec(&v3_storage_meta).unwrap());
    v3_storage_store.insert("c/0/0", written_chunk);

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
    let mut store = MemoryStore::new();
    let exact_fill: i64 = 9_007_199_254_740_993; // 2^53 + 1 (rounds to 9007199254740992 in f64)
    let root = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {},
        "consolidated_metadata": {
            "kind": "inline",
            "metadata": {
                "time": {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [2],
                    "data_type": "int64",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                    "fill_value": exact_fill,
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "dimension_names": ["time"],
                    "attributes": {}
                }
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
        let meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": bad_sep}},
            "fill_value": 0,
            "codecs": [{"name": "bytes"}]
        });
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
        serde_json::json!({"name": "bytes", "configuration": {"endian": null}}),
        serde_json::json!({"name": "bytes", "configuration": {}}),
        serde_json::json!({"name": "bytes"}),
    ] {
        let meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "fill_value": 0,
            "codecs": [bad_bytes_codec]
        });
        let err = ArrayMeta::from_v3_value(&meta).unwrap_err();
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
    let valid_u8 = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [2, 2],
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "fill_value": 0,
        "codecs": [{"name": "bytes", "configuration": {}}]
    });
    assert!(ArrayMeta::from_v3_value(&valid_u8).is_ok());

    // 4. Omitted or null `endian` on shard index `bytes` codec (always uint64) is rejected,
    //    even when the array itself is 1-byte uint8.
    for bad_idx_codec in [
        serde_json::json!({"name": "bytes", "configuration": {"endian": null}}),
        serde_json::json!({"name": "bytes", "configuration": {}}),
    ] {
        let meta_val = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
            "fill_value": 0,
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [{"name": "bytes", "configuration": {}}],
                    "index_codecs": [bad_idx_codec],
                    "index_location": "end"
                }
            }]
        });
        let meta = ArrayMeta::from_v3_value(&meta_val).unwrap();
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
    for bad_fill in [
        serde_json::json!(256),
        serde_json::json!(-1),
        serde_json::json!(1.5),
    ] {
        let meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "fill_value": bad_fill,
            "codecs": [{"name": "bytes"}]
        });
        let err = ArrayMeta::from_v3_value(&meta).unwrap_err();
        assert!(
            matches!(err, ZarrError::BadField { field: "fill_value", .. }),
            "expected BadField(fill_value) for uint8 fill {bad_fill}, got {err:?}"
        );
    }

    // Valid uint8 boundary values still parse cleanly.
    for ok_fill in [serde_json::json!(0), serde_json::json!(255)] {
        let meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "fill_value": ok_fill,
            "codecs": [{"name": "bytes"}]
        });
        assert!(ArrayMeta::from_v3_value(&meta).is_ok());
    }
}
