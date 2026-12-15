use super::*;
use crate::SampleType;

fn sample_v2_array_json() -> &'static [u8] {
    br#"{"zarr_format":2,"shape":[16,32],"chunks":[8,8],"dtype":"<f4","fill_value":"NaN","order":"C","filters":null,"compressor":null}"#
}

fn sample_v3_array_json() -> &'static [u8] {
    br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [16, 32],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"units": "K"}
        }"#
}

#[tokio::test]
async fn required_storage_transformers_only_block_their_own_array() {
    use serde_json::json;
    let mut array: Value = serde_json::from_slice(sample_v3_array_json()).unwrap();
    array["storage_transformers"] = json!([{"name":"optional", "must_understand":false}]);
    let mut store = MemoryStore::new();
    store.insert(
        "zarr.json",
        br#"{"zarr_format":3,"node_type":"group"}"#.to_vec(),
    );
    store.insert("plain/zarr.json", sample_v3_array_json().to_vec());
    store.insert("optional/zarr.json", serde_json::to_vec(&array).unwrap());
    array["storage_transformers"]
        .as_array_mut()
        .unwrap()
        .push(json!({"name":"custom"}));
    store.insert("required/zarr.json", serde_json::to_vec(&array).unwrap());

    let h = ZarrHierarchy::open(&store).await.unwrap();
    for name in ["plain", "optional"] {
        h.array(name).unwrap().require_readable().unwrap();
    }
    assert!(matches!(
        h.array("required").unwrap().require_readable(),
        Err(ZarrError::UnsupportedOperation { detail }) if detail.contains("custom")
    ));
}

#[tokio::test]
async fn v3_consolidated_opens_in_exactly_one_get() {
    let mut b = crate::fixture::ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(serde_json::json!({"title": "many"}));
    for i in 0..20 {
        b = b.array_meta(
            &format!("var_{i:02}"),
            &[16, 32],
            &[16, 32],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        );
    }
    let store = b.build_memory();

    let h = ZarrHierarchy::open(&store).await.unwrap();
    assert_eq!(h.version, ZarrVersion::V3);
    assert_eq!(h.open_mode, OpenMode::V3Consolidated);
    assert!(h.is_consolidated());
    assert_eq!(store.get_count(), 1, "v3 consolidated must issue 1 GET");
    let root_g = h.group(None).unwrap();
    assert_eq!(root_g.variable_names().len(), 20);
    assert_eq!(root_g.dimensions().get("y"), Some(&16));
    assert_eq!(root_g.dimensions().get("x"), Some(&32));
}

#[tokio::test]
async fn v2_consolidated_opens_in_one_metadata_hit() {
    let mut b = crate::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .group_attrs(serde_json::json!({"title": "v2"}));
    for i in 0..15 {
        b = b.array_meta(
            &format!("v{i}"),
            &[16, 32],
            &[16, 32],
            "<f4",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        );
    }
    let store = b.build_memory();

    let h = ZarrHierarchy::open(&store).await.unwrap();
    assert_eq!(h.version, ZarrVersion::V2);
    assert_eq!(h.open_mode, OpenMode::V2Consolidated);
    assert_eq!(
        store.hit_count(),
        1,
        "v2 consolidated must issue 1 metadata hit"
    );
    assert_eq!(h.group(None).unwrap().variable_names().len(), 15);
}

#[tokio::test]
async fn v2_and_v3_unconsolidated_walk_nested_groups() {
    // v2 nested
    let s2 = crate::fixture::ZarrFixtureBuilder::v2()
        .group("sub", serde_json::json!({}))
        .array_meta(
            "sub/temp",
            &[16, 32],
            &[16, 32],
            "<f4",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .build_memory();
    let h2 = ZarrHierarchy::open(&s2).await.unwrap();
    assert_eq!(h2.open_mode, OpenMode::V2Walked);
    assert_eq!(h2.group(None).unwrap().subgroups(), vec!["sub"]);
    let sub2 = h2.group(Some("sub")).unwrap();
    assert_eq!(sub2.variable_names(), vec!["temp"]);
    assert_eq!(sub2.child_prefix("temp"), "sub/temp");

    // v3 nested
    let s3 = crate::fixture::ZarrFixtureBuilder::v3()
        .group("level0", serde_json::json!({"scale": 1}))
        .array_meta(
            "level0/band",
            &[16, 32],
            &[16, 32],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .build_memory();
    let h3 = ZarrHierarchy::open(&s3).await.unwrap();
    assert_eq!(h3.open_mode, OpenMode::V3Walked);
    let g = h3.group(Some("/level0/")).unwrap();
    assert_eq!(g.variable_names(), vec!["band"]);
    assert_eq!(g.array("band").unwrap().dtype, SampleType::Float32);
}

#[tokio::test]
async fn empty_group_and_root_array_and_missing_store() {
    // Empty group
    let mut empty = MemoryStore::new();
    empty.insert(
        "zarr.json",
        br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#.as_slice(),
    );
    let h = ZarrHierarchy::open(&empty).await.unwrap();
    assert!(h.group(None).unwrap().variable_names().is_empty());

    // Root array (v3)
    let mut root_arr = MemoryStore::new();
    root_arr.insert("zarr.json", sample_v3_array_json());
    let ha = ZarrHierarchy::open(&root_arr).await.unwrap();
    assert_eq!(ha.open_mode, OpenMode::V3RootArray);
    assert_eq!(ha.root_array().unwrap().shape, vec![16, 32]);
    assert_eq!(root_arr.get_count(), 1);

    // Root array (v2)
    let mut root_arr_v2 = MemoryStore::new();
    root_arr_v2.insert(".zarray", sample_v2_array_json());
    let ha2 = ZarrHierarchy::open(&root_arr_v2).await.unwrap();
    assert_eq!(ha2.open_mode, OpenMode::V2RootArray);
    assert_eq!(ha2.root_array().unwrap().shape, vec![16, 32]);

    // Not a Zarr store
    let blank = MemoryStore::new();
    let err = ZarrHierarchy::open(&blank).await.unwrap_err();
    assert!(matches!(err, ZarrError::NotAZarrStore { .. }), "{err}");
}

#[test]
fn fs_store_reads_without_tokio() {
    use futures_util::FutureExt;

    let store = FsStore::new(env!("CARGO_MANIFEST_DIR"));
    let expected = include_bytes!("../../Cargo.toml");
    async {
        let bytes = store.get("Cargo.toml").await.unwrap();
        assert_eq!(bytes.as_deref(), Some(expected.as_slice()));
        let range = store.get_range("Cargo.toml", 1, 4).await.unwrap();
        assert_eq!(range.as_deref(), Some(&expected[1..4]));
    }
    .now_or_never()
    .expect("filesystem reads should complete inline outside Tokio");
}

#[tokio::test]
async fn fs_store_rejects_path_traversal_and_absolute_keys() {
    let base = std::env::temp_dir().join(format!(
        "cogzilla_fs_store_traversal_{}",
        std::process::id()
    ));
    let root = base.join("store.zarr");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(root.join("a")).unwrap();
    std::fs::write(base.join("secret"), b"TOP_SECRET").unwrap();
    std::fs::write(root.join("ok.txt"), b"hello").unwrap();

    let store = FsStore::new(&root);
    // Valid key inside root succeeds.
    assert_eq!(
        store.get("ok.txt").await.unwrap().as_deref(),
        Some(b"hello".as_slice())
    );

    for bad in [
        "../secret",
        "a/../../secret",
        "/etc/passwd",
        "a\\..\\secret",
        "C:/Windows/System32",
        "ok\0.txt",
    ] {
        assert!(
            matches!(store.get(bad).await, Err(ZarrError::Forbidden(_))),
            "FsStore::get should reject {bad:?}"
        );
        assert!(
            matches!(
                store.get_range(bad, 0, 4).await,
                Err(ZarrError::Forbidden(_))
            ),
            "FsStore::get_range should reject {bad:?}"
        );
        assert!(
            matches!(store.size(bad).await, Err(ZarrError::Forbidden(_))),
            "FsStore::size should reject {bad:?}"
        );
        assert!(
            matches!(store.list_dir(bad).await, Err(ZarrError::Forbidden(_))),
            "FsStore::list_dir should reject {bad:?}"
        );
        assert!(
            matches!(
                store.list_prefix_objects(bad, 10).await,
                Err(ZarrError::Forbidden(_))
            ),
            "FsStore::list_prefix_objects should reject {bad:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn fs_store_rejects_oversized_range_and_external_range_without_allocating() {
    let base = std::env::temp_dir().join(format!(
        "cogzilla_fs_store_alloc_cap_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(base.join("chunk.bin"), b"0123456789abcdef").unwrap();

    let store = FsStore::new(&base);
    let over_cap = (MAX_DECODED_CHUNK_BYTES as u64) + 1;

    // Valid small range succeeds.
    assert_eq!(
        store.get_range("chunk.bin", 2, 6).await.unwrap().as_deref(),
        Some(b"2345".as_slice())
    );

    // Oversized get_range is rejected before allocating.
    let err = store.get_range("chunk.bin", 0, over_cap).await.unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::ChunkTooLarge {
                cap: MAX_DECODED_CHUNK_BYTES,
                ..
            }
        ),
        "expected ChunkTooLarge for oversized get_range, got {err:?}"
    );
    let err = store.get_range("chunk.bin", 0, u64::MAX).await.unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::ChunkTooLarge {
                cap: MAX_DECODED_CHUNK_BYTES,
                ..
            }
        ),
        "expected ChunkTooLarge for u64::MAX get_range, got {err:?}"
    );

    // Oversized get_external_ranges is rejected before allocating.
    let ext_path = base.join("chunk.bin");
    let ext_str = ext_path.to_str().unwrap();
    let err = store
        .get_external_ranges(ext_str, &[(0, over_cap)])
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::ChunkTooLarge {
                cap: MAX_DECODED_CHUNK_BYTES,
                ..
            }
        ),
        "expected ChunkTooLarge for oversized get_external_ranges, got {err:?}"
    );
    let err = store
        .get_external_ranges(ext_str, &[(0, u64::MAX)])
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::ChunkTooLarge {
                cap: MAX_DECODED_CHUNK_BYTES,
                ..
            }
        ),
        "expected ChunkTooLarge for u64::MAX get_external_ranges, got {err:?}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

// The four documents and two chunks below are what zarr-python 2.18.3 with numcodecs 0.13.1
// wrote for `arange(1, 17, dtype="<i4").reshape(4, 4)` (`plain`, Zlib level 1) and three times
// that (`packed`, BZ2 level 1), with `.zmetadata` being the same documents consolidated.
const V2_PLAIN_ZARRAY: &str = r#"{"chunks":[4,4],"compressor":{"id":"zlib","level":1},"dtype":"<i4","fill_value":0,"filters":null,"order":"C","shape":[4,4],"zarr_format":2}"#;
const V2_PACKED_ZARRAY: &str = r#"{"chunks":[4,4],"compressor":{"id":"bz2","level":1},"dtype":"<i4","fill_value":0,"filters":null,"order":"C","shape":[4,4],"zarr_format":2}"#;
const V2_ZATTRS: &str = r#"{"_ARRAY_DIMENSIONS":["y","x"]}"#;
const V2_PLAIN_CHUNK: &str =
    "78010dc3890d80201000b013e455c1fda7a54d7a4544327b5bac36bbc3e9e3ebe772fb7b000d000089";
const V2_PACKED_CHUNK: &str = "425a68313141592653599e6cdd2500001878004924924924924000200021a9a31320d3d42869a6000df0acf989d6f9daf120016f8bb9229c28484f366e9280";

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// `plain` reads its sixteen values; `packed` is listed and every read of it names the field
/// and the codec id, without a chunk request.
async fn assert_one_unreadable_array(store: &dyn ZarrStore, h: &ZarrHierarchy) {
    let root = h.group(None).unwrap();
    assert_eq!(root.variable_names(), vec!["packed", "plain"]);

    let plain = h.array("plain").unwrap();
    assert!(plain.unreadable.is_none());
    let wb = crate::reader::read_chunk_window(store, "plain", plain, 0, 0, 4, 4)
        .await
        .unwrap();
    let block = wb.blocks[0].as_ref().unwrap();
    let got: Vec<f64> = (0..16).map(|i| block.data.get_f64(i)).collect();
    let want: Vec<f64> = (1..=16).map(f64::from).collect();
    assert_eq!(got, want);

    let packed = h.array("packed").unwrap();
    assert_eq!(packed.shape, vec![4, 4]);
    assert_eq!(packed.dtype, SampleType::Int32);
    assert_eq!(
        packed.dimension_names,
        Some(vec![Some("y".to_string()), Some("x".to_string())])
    );
    assert_eq!(packed.codecs.len(), 1);
    assert_eq!(packed.codecs[0].name, "bz2");

    let strict = ArrayMeta::from_v2(V2_PACKED_ZARRAY.as_bytes(), None)
        .unwrap_err()
        .to_string();
    assert!(
        strict.contains("compressor.id") && strict.contains("unsupported codec id \"bz2\""),
        "{strict}"
    );
    let err = crate::reader::read_chunk_window(store, "packed", packed, 0, 0, 4, 4)
        .await
        .unwrap_err();
    assert!(
        matches!(err, ZarrError::UnsupportedCodecId { .. }),
        "{err:?}"
    );
    assert_eq!(err.to_string(), strict);
    let err = crate::decode_chunk_bytes(packed, &unhex(V2_PACKED_CHUNK), "packed/0.0").unwrap_err();
    assert_eq!(err.to_string(), strict);
}

#[test]
fn v2_non_string_codec_id_is_malformed_not_unsupported() {
    let zarray = r#"{"zarr_format":2,"shape":[4],"chunks":[4],"dtype":"<f4","compressor":{"id":42},"fill_value":0.0,"order":"C","filters":null}"#;
    let err = ArrayMeta::from_v2(zarray.as_bytes(), None).unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::BadField {
                field: "compressor.id",
                ..
            }
        ),
        "{err:?}"
    );
}

fn v2_store_with_one_bz2_array(consolidated: bool) -> MemoryStore {
    let mut store = MemoryStore::new();
    store.insert(".zgroup", r#"{"zarr_format":2}"#);
    store.insert("plain/.zarray", V2_PLAIN_ZARRAY);
    store.insert("plain/.zattrs", V2_ZATTRS);
    store.insert("plain/0.0", unhex(V2_PLAIN_CHUNK));
    store.insert("packed/.zarray", V2_PACKED_ZARRAY);
    store.insert("packed/.zattrs", V2_ZATTRS);
    store.insert("packed/0.0", unhex(V2_PACKED_CHUNK));
    if consolidated {
        let doc = |s: &str| serde_json::from_str::<Value>(s).unwrap();
        let zmetadata = serde_json::json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": {"zarr_format": 2},
                "plain/.zarray": doc(V2_PLAIN_ZARRAY),
                "plain/.zattrs": doc(V2_ZATTRS),
                "packed/.zarray": doc(V2_PACKED_ZARRAY),
                "packed/.zattrs": doc(V2_ZATTRS),
            }
        });
        store.insert(".zmetadata", serde_json::to_vec(&zmetadata).unwrap());
    }
    store
}

#[tokio::test]
async fn v2_consolidated_store_opens_with_one_unsupported_codec_array() {
    let store = v2_store_with_one_bz2_array(true);
    let h = ZarrHierarchy::open(&store).await.unwrap();
    assert_eq!(h.open_mode, OpenMode::V2Consolidated);
    assert_one_unreadable_array(&store, &h).await;
}

#[tokio::test]
async fn v2_walked_store_opens_with_one_unsupported_codec_array() {
    let store = v2_store_with_one_bz2_array(false);
    let h = ZarrHierarchy::open(&store).await.unwrap();
    assert_eq!(h.open_mode, OpenMode::V2Walked);
    assert_one_unreadable_array(&store, &h).await;

    // The read of `packed` is refused from its metadata: no chunk is requested.
    let before = store.get_count();
    let packed = h.array("packed").unwrap();
    crate::reader::read_chunk_window(&store, "packed", packed, 0, 0, 4, 4)
        .await
        .unwrap_err();
    assert_eq!(store.get_count(), before);
}

#[tokio::test]
async fn kerchunk_reference_opens_with_one_unsupported_codec_array() {
    use base64::Engine as _;
    let inline = |hex: &str| {
        format!(
            "base64:{}",
            base64::engine::general_purpose::STANDARD.encode(unhex(hex))
        )
    };
    // Hand-written in the Kerchunk version 1 layout, around the same documents and chunks.
    let manifest = serde_json::json!({
        "version": 1,
        "refs": {
            ".zgroup": r#"{"zarr_format":2}"#,
            "plain/.zarray": V2_PLAIN_ZARRAY,
            "plain/.zattrs": V2_ZATTRS,
            "plain/0.0": inline(V2_PLAIN_CHUNK),
            "packed/.zarray": V2_PACKED_ZARRAY,
            "packed/.zattrs": V2_ZATTRS,
            "packed/0.0": inline(V2_PACKED_CHUNK),
        }
    });
    let kstore = crate::KerchunkStore::from_json_bytes(
        MemoryStore::new(),
        "https://refs.example/manifest.json",
        &serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    let h = kstore.open_hierarchy().await.unwrap();
    assert_one_unreadable_array(&kstore, &h).await;
    let h = ZarrHierarchy::open(&kstore).await.unwrap();
    assert_one_unreadable_array(&kstore, &h).await;
}

#[tokio::test]
async fn v2_root_array_with_unsupported_codec_opens_and_refuses_reads() {
    let mut store = MemoryStore::new();
    store.insert(".zarray", V2_PACKED_ZARRAY);
    store.insert("0.0", unhex(V2_PACKED_CHUNK));
    let h = ZarrHierarchy::open(&store).await.unwrap();
    let meta = h.root_array().unwrap();
    let err = crate::reader::read_chunk_window(&store, "", meta, 0, 0, 4, 4)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("unsupported codec id \"bz2\""),
        "{err}"
    );
}

#[test]
fn v2_listing_defers_only_the_codec_chain() {
    let array = |extra: Value| {
        let mut v: Value = serde_json::from_str(V2_PLAIN_ZARRAY).unwrap();
        for (key, value) in extra.as_object().unwrap() {
            v[key] = value.clone();
        }
        v
    };
    // Deferred: an id with no decoder in `filters`, and a chain that is out of order. The
    // read error is the one the strict parse returns.
    for extra in [
        serde_json::json!({"filters": [{"id": "lzma"}]}),
        serde_json::json!({"compressor": {"id": "numcodecs.zstd"}}),
        serde_json::json!({"filters": [{"id": "zlib"}, {"id": "delta", "dtype": "<i4"}]}),
    ] {
        let v = array(extra);
        let strict = ArrayMeta::from_v2_value(&v, None).unwrap_err().to_string();
        let listed = ArrayMeta::from_v2_value_listed(&v, None).unwrap();
        assert_eq!(listed.require_readable().unwrap_err().to_string(), strict);
        assert_eq!(
            crate::codecs::max_decoded_bytes_per_sample(&listed)
                .unwrap_err()
                .to_string(),
            strict
        );
    }
    // Not deferred: metadata that is malformed rather than unsupported.
    for extra in [
        serde_json::json!({"order": "K"}),
        serde_json::json!({"dtype": "=i4"}),
        serde_json::json!({"filters": "zlib"}),
        serde_json::json!({"compressor": {"level": 1}}),
    ] {
        assert!(ArrayMeta::from_v2_value_listed(&array(extra), None).is_err());
    }
}

#[tokio::test]
async fn v3_and_v2_stores_open_when_one_array_has_unsupported_dtype() {
    use crate::fixture::ZarrFixtureBuilder;
    let v3_bad = |shape: &[usize], dtype: Value, fill: Value, dims: &[&str]| {
        serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": shape, "data_type": dtype,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": shape}},
            "fill_value": fill, "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": dims, "attributes": {}
        })
    };
    let utf32_v3 = v3_bad(
        &[2],
        serde_json::json!({"name": "fixed_length_utf32", "configuration": {"length_bytes": 16}}),
        serde_json::json!(""),
        &["labels"],
    );
    let dt64_v3 = v3_bad(
        &[2, 2],
        serde_json::json!({"name": "numpy.datetime64", "configuration": {"unit": "ns", "scale_factor": 1}}),
        serde_json::json!(0),
        &["y", "x"],
    );

    // 1) Zarr v3 (consolidated & walked) with fixed_length_utf32 + numpy.datetime64 + good float32
    for consolidated in [true, false] {
        let store = ZarrFixtureBuilder::v3()
            .consolidated(consolidated)
            .array_meta(
                "good",
                &[2, 2],
                &[2, 2],
                "float32",
                &["y", "x"],
                serde_json::json!("NaN"),
                serde_json::json!({}),
            )
            .meta_file("labels/zarr.json", utf32_v3.clone())
            .meta_file("ts/zarr.json", dt64_v3.clone())
            .build_memory();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        assert_eq!(
            h.open_mode,
            if consolidated {
                OpenMode::V3Consolidated
            } else {
                OpenMode::V3Walked
            }
        );
        assert!(crate::select_variable(&h, None, Some("good")).is_ok());
        assert_eq!(
            crate::select_variable(&h, None, Some("labels"))
                .unwrap_err()
                .to_string(),
            "unsupported data type fixed_length_utf32"
        );
        assert_eq!(
            crate::select_variable(&h, None, Some("ts"))
                .unwrap_err()
                .to_string(),
            "unsupported data type numpy.datetime64"
        );
    }

    // 2) Zarr v2 (consolidated & walked) with <M8[ns] + structured dtype + good float32
    let v2_bad = |dtype: Value| {
        serde_json::json!({
            "zarr_format": 2, "shape": [2, 2], "chunks": [2, 2], "dtype": dtype,
            "compressor": null, "fill_value": null, "order": "C", "filters": null
        })
    };
    let dt64_v2 = v2_bad(serde_json::json!("<M8[ns]"));
    let struct_v2 = v2_bad(serde_json::json!([["a", "<i4"], ["b", "<f4"]]));
    let attrs_yx = serde_json::json!({"_ARRAY_DIMENSIONS": ["y", "x"]});

    for consolidated in [true, false] {
        let store = ZarrFixtureBuilder::v2()
            .consolidated(consolidated)
            .array_meta(
                "good",
                &[2, 2],
                &[2, 2],
                "<f4",
                &["y", "x"],
                serde_json::json!("NaN"),
                serde_json::json!({}),
            )
            .meta_file("ts/.zarray", dt64_v2.clone())
            .meta_file("ts/.zattrs", attrs_yx.clone())
            .meta_file("rec/.zarray", struct_v2.clone())
            .meta_file("rec/.zattrs", attrs_yx.clone())
            .build_memory();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        assert_eq!(
            h.open_mode,
            if consolidated {
                OpenMode::V2Consolidated
            } else {
                OpenMode::V2Walked
            }
        );
        assert!(crate::select_variable(&h, None, Some("good")).is_ok());
        let err_ts = crate::select_variable(&h, None, Some("ts")).unwrap_err();
        assert!(err_ts.to_string().contains("M8[ns]"), "{err_ts}");
        let err_rec = crate::select_variable(&h, None, Some("rec")).unwrap_err();
        assert!(
            err_rec.to_string().contains("unsupported data type")
                && err_rec.to_string().contains("<i4"),
            "{err_rec}"
        );
    }
}

#[tokio::test]
async fn walk_v3_group_bounded_stops_at_node_and_byte_caps_1687() {
    let mut store = MemoryStore::new();
    let group_json =
        br#"{"zarr_format":3,"node_type":"group","attributes":{"pad":"0123456789abcdef"}}"#
            .to_vec();
    store.insert("zarr.json", group_json.clone());
    for i in 0..5 {
        store.insert(format!("g{i}/zarr.json"), group_json.clone());
    }
    let mut nodes = BTreeMap::new();
    let err = walk_group_bounded(&store, ZarrVersion::V3, "", &mut nodes, 2, 1024 * 1024)
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        ZarrError::CapExceeded {
            kind: "hierarchy nodes",
            ..
        }
    ));
    assert_eq!(nodes.len(), 2);

    let mut nodes2 = BTreeMap::new();
    let err2 = walk_group_bounded(
        &store,
        ZarrVersion::V3,
        "",
        &mut nodes2,
        100,
        group_json.len() + 1,
    )
    .await
    .unwrap_err();
    assert!(matches!(
        err2,
        ZarrError::CapExceeded {
            kind: "hierarchy metadata bytes",
            ..
        }
    ));
}

#[tokio::test]
async fn walk_v2_group_bounded_charges_group_zattrs_before_parsing() {
    let mut store = MemoryStore::new();
    let zgroup = br#"{"zarr_format":2}"#.to_vec();
    // Deliberately invalid JSON so that if `.zattrs` were parsed before charging raw bytes
    // against `max_meta_bytes`, we would get a JSON error instead of `CapExceeded`.
    let oversize_bad_zattrs = br#"{not valid json: 0123456789abcdef0123456789abcdef}"#.to_vec();
    store.insert(".zgroup", zgroup.clone());
    store.insert("g0/.zgroup", zgroup.clone());
    store.insert("g0/.zattrs", oversize_bad_zattrs);

    // Cap fits `.zgroup` cleanly, but `.zgroup` + `.zattrs` exceeds it.
    let cap = zgroup.len() + 4;
    let mut nodes = BTreeMap::new();
    let err = walk_group_bounded(&store, ZarrVersion::V2, "", &mut nodes, 100, cap)
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            ZarrError::CapExceeded {
                kind: "hierarchy metadata bytes",
                ..
            }
        ),
        "expected hierarchy metadata bytes CapExceeded before parsing .zattrs, got {err:?}"
    );
    assert!(nodes.is_empty());

    // With valid `.zattrs` fitting exactly at the cap, the group is accepted with its attrs.
    let valid_zattrs = br#"{"title":"ok"}"#.to_vec();
    let mut ok_store = MemoryStore::new();
    ok_store.insert(".zgroup", zgroup.clone());
    ok_store.insert("g0/.zgroup", zgroup.clone());
    ok_store.insert("g0/.zattrs", valid_zattrs.clone());
    let mut ok_nodes = BTreeMap::new();
    walk_group_bounded(
        &ok_store,
        ZarrVersion::V2,
        "",
        &mut ok_nodes,
        100,
        zgroup.len() + valid_zattrs.len(),
    )
    .await
    .unwrap();
    match ok_nodes.get("g0") {
        Some(ZarrNode::Group(g)) => {
            assert_eq!(g.attributes.get("title"), Some(&Value::from("ok")));
        }
        other => panic!("expected group g0, got {other:?}"),
    }
}

#[tokio::test]
async fn probe_variable_discovers_v3_and_v2_arrays_in_unlistable_stores_1830() {
    /// Wrapper around `MemoryStore` that returns `Ok(None)` from `list_dir` (like HTTP/WASM).
    struct UnlistableStore(MemoryStore);
    impl ZarrStore for UnlistableStore {
        fn get<'a>(
            &'a self,
            key: &'a str,
        ) -> crate::store::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            self.0.get(key)
        }
        fn list_dir<'a>(
            &'a self,
            _prefix: &'a str,
        ) -> crate::store::BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
            Box::pin(async { Ok(None) })
        }
    }

    // 1. Unconsolidated Zarr v3 store (root group + temp + coords + grid_mapping + spatial_ref).
    let mut b3 = crate::fixture::ZarrFixtureBuilder::v3().array_meta(
        "temp",
        &[2, 4, 4],
        &[1, 4, 4],
        "float32",
        &["time", "latitude", "longitude"],
        serde_json::json!("NaN"),
        serde_json::json!({"coordinates": ["extra_coord"], "grid_mapping": "crs:latitude longitude"}),
    );
    for (name, len) in [
        ("time", 2),
        ("latitude", 4),
        ("longitude", 4),
        ("extra_coord", 4),
        ("crs", 1),
        ("spatial_ref", 1),
    ] {
        b3 = b3.array_meta(
            name,
            &[len],
            &[len],
            "float64",
            &[name],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        );
    }
    let store_v3 = UnlistableStore(b3.build_memory());
    let mut h3 = ZarrHierarchy::open(&store_v3).await.unwrap();
    assert_eq!(h3.open_mode, OpenMode::V3Unlistable);
    assert!(h3.probe_variable(&store_v3, None, "temp").await.unwrap());
    for expected in [
        "temp",
        "time",
        "latitude",
        "longitude",
        "extra_coord",
        "crs",
        "spatial_ref",
    ] {
        assert!(
            h3.array(expected).is_some(),
            "expected {expected} to be probed"
        );
    }
    // Second probe of the same variable is a no-op (Ok(false)).
    assert!(!h3.probe_variable(&store_v3, None, "temp").await.unwrap());
    // Missing variable returns VariableNotFound; path traversal returns VariableNotFound.
    assert!(matches!(
        h3.probe_variable(&store_v3, None, "nonexistent").await,
        Err(ZarrError::VariableNotFound { .. })
    ));
    assert!(matches!(
        h3.probe_variable(&store_v3, None, "../temp").await,
        Err(ZarrError::VariableNotFound { .. })
    ));
    for bad in ["temp?sig=1", "temp#frag", "%2e%2e"] {
        assert!(matches!(
            h3.probe_variable(&store_v3, None, bad).await,
            Err(ZarrError::VariableNotFound { .. })
        ));
    }

    // 2. Unconsolidated Zarr v2 store with nested subgroup `sub`.
    let mut b2 = crate::fixture::ZarrFixtureBuilder::v2()
        .group("sub", serde_json::json!({}))
        .array_meta(
            "sub/sst",
            &[4, 4],
            &[4, 4],
            "<f4",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"grid_mapping": "spatial_ref"}),
        );
    for name in ["y", "x", "spatial_ref"] {
        b2 = b2.array_meta(
            &format!("sub/{name}"),
            &[4],
            &[4],
            "<f8",
            &[name],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        );
    }
    let store_v2 = UnlistableStore(b2.build_memory());
    let mut h2 = ZarrHierarchy::open(&store_v2).await.unwrap();
    assert_eq!(h2.open_mode, OpenMode::V2Unlistable);
    assert!(
        h2.probe_variable(&store_v2, Some("sub"), "sst")
            .await
            .unwrap()
    );
    assert!(h2.group(Some("sub")).is_ok());
    for expected in ["sub/sst", "sub/y", "sub/x", "sub/spatial_ref"] {
        assert!(
            h2.array(expected).is_some(),
            "expected {expected} to be probed"
        );
    }
    assert!(matches!(
        h2.probe_variable(&store_v2, Some("missing_grp"), "sst")
            .await,
        Err(ZarrError::GroupNotFound { .. })
    ));
}

#[test]
fn malformed_storage_transformers_fail_listing() {
    use serde_json::json;
    let mut array: Value = serde_json::from_slice(sample_v3_array_json()).unwrap();
    for entry in [
        json!({"must_understand":false}),
        json!({"name":"", "must_understand":false}),
        json!({"name":1, "must_understand":false}),
        json!({"name":"custom", "must_understand":"false"}),
        json!({"name":"custom", "configuration":[], "must_understand":false}),
        json!("custom"),
    ] {
        for entries in [json!([entry]), json!([{"name":"required"}, entry])] {
            array["storage_transformers"] = entries;
            assert!(
                matches!(
                    ArrayMeta::from_v3_value_listed(&array),
                    Err(ZarrError::BadField {
                        field: "storage_transformers",
                        ..
                    })
                ),
                "{entry}"
            );
        }
    }
}
