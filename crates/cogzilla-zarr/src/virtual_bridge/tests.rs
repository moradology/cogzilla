use std::sync::Arc;

use base64::Engine as _;

use super::*;
use crate::codecs::hdf5_fletcher32;
use crate::fixture::{
    IcechunkArraySpec as TestArraySpec, IcechunkTestChunk as TestChunk, build_icechunk_manifest,
    build_icechunk_snapshot as build_test_snapshot,
};
use crate::hierarchy::MemoryStore;
use crate::icechunk::{IcechunkRef, IcechunkStore, encode_crockford};
use crate::kerchunk::KerchunkStore;
use crate::reader::read_chunk_window;

fn run_async<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(fut)
}

fn build_test_manifest(id: [u8; 12], node_id: [u8; 8], chunks: &[TestChunk]) -> Vec<u8> {
    build_icechunk_manifest(id, &[(node_id, chunks)])
}

fn lookup<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |k| {
        pairs
            .iter()
            .find(|(name, _)| *name == k)
            .map(|(_, v)| (*v).to_string())
    }
}

#[test]
fn env_config_defaults_and_overrides() {
    let default = VirtualConfig::default();
    assert_eq!(virtual_config_from_lookup(&lookup(&[])), default);
    assert_eq!(
        default.limits.max_kerchunk_manifest_bytes(),
        MAX_KERCHUNK_MANIFEST_BYTES
    );

    let cfg = virtual_config_from_lookup(&lookup(&[
        (MAX_MANIFEST_BYTES_ENV, " 4096 "),
        (ALLOWED_URL_PREFIXES_ENV, " https://a.example/ , ,s3://b "),
    ]));
    assert_eq!(cfg.limits.max_manifest_bytes(), 4096);
    assert_eq!(
        cfg.allowed_url_prefixes.as_deref(),
        Some(&["https://a.example/".to_string(), "s3://b".to_string()][..])
    );
}

#[test]
fn env_config_rejects_out_of_range_and_blank_values() {
    for bad in ["", "   ", "abc", "1023", "536870913", "-1"] {
        let cfg = virtual_config_from_lookup(&lookup(&[(MAX_MANIFEST_BYTES_ENV, bad)]));
        assert_eq!(cfg, VirtualConfig::default(), "{bad:?}");
    }
    let edge = virtual_config_from_lookup(&lookup(&[(MAX_MANIFEST_BYTES_ENV, "1024")]));
    assert_eq!(edge.limits.max_manifest_bytes(), 1024);
}

#[test]
fn blank_allowlist_denies_remote_and_local_targets() {
    for raw in ["", " , "] {
        let cfg = virtual_config_from_lookup(&lookup(&[(ALLOWED_URL_PREFIXES_ENV, raw)]));
        assert_eq!(cfg.allowed_url_prefixes, Some(Vec::new()));
        let policy = cfg.endpoint_policy();
        assert!(
            policy
                .authorize(Origin::Remote, "https://a.example/x.nc")
                .is_err()
        );
        assert!(policy.authorize(Origin::Local, "/data/x.nc").is_err());
    }
}

#[test]
fn endpoint_policy_mirrors_allowlist() {
    let open = VirtualConfig::default().endpoint_policy();
    assert!(
        open.authorize(Origin::Remote, "https://any.example/a.nc")
            .is_ok()
    );
    assert!(open.authorize(Origin::Local, "/data/a.nc").is_ok());
    // Remote stores never reach local targets.
    assert!(
        open.authorize(Origin::Remote, "file:///etc/passwd")
            .is_err()
    );
    assert!(open.authorize(Origin::Remote, "/etc/passwd").is_err());

    let listed = virtual_config_from_lookup(&lookup(&[(
        ALLOWED_URL_PREFIXES_ENV,
        "https://a.example/,/data",
    )]))
    .endpoint_policy();
    assert!(
        listed
            .authorize(Origin::Remote, "https://a.example/x.nc")
            .is_ok()
    );
    assert!(
        listed
            .authorize(Origin::Remote, "https://b.example/x.nc")
            .is_err()
    );
    assert!(listed.authorize(Origin::Local, "/data/x.nc").is_ok());
    assert!(listed.authorize(Origin::Local, "/database/x.nc").is_err());
}

#[test]
fn errors_round_trip_through_zarr_virtual() {
    // Natively mapped variants stay structured.
    let err = ZarrError::from(to_virtual_error(
        "k",
        ZarrError::Forbidden("file:///x".into()),
    ));
    assert!(matches!(err, ZarrError::Forbidden(ref u) if u == "file:///x"));
    let err = ZarrError::from(to_virtual_error(
        "k",
        ZarrError::ChunkTooLarge {
            chunk_key: "c".into(),
            bytes: 10,
            cap: 4,
        },
    ));
    assert!(
        matches!(err, ZarrError::ChunkTooLarge { ref chunk_key, bytes: 10, cap: 4 } if chunk_key == "c"),
        "{err}"
    );
    // Variants without a zarr-virtual equivalent come back intact (HTTP 403 stays a refusal).
    let err = ZarrError::from(to_virtual_error(
        "k",
        ZarrError::UpstreamRefused {
            key: "k".into(),
            status: 403,
        },
    ));
    assert!(
        matches!(err, ZarrError::UpstreamRefused { status: 403, .. }),
        "{err}"
    );
    // Invalid Icechunk refs keep mapping to the 400-class selection error.
    let err = IcechunkRef::from_parts(Some("a"), Some("b"), None);
    assert!(matches!(err, Err(ZarrError::InvalidSelection { .. })));
    let err = IcechunkRef::from_parts(None, Some("../x"), None);
    assert!(matches!(err, Err(ZarrError::InvalidSelection { .. })));
}

#[test]
fn crockford_and_native_slice_keys() {
    assert_eq!(encode_crockford(&[]), "");
    assert_eq!(encode_crockford(&[0xFF]), "ZW");
    assert_eq!(
        parse_native_slice("__icechunk_native__/128/16/chunks/ABC"),
        Some((128, 16, "chunks/ABC"))
    );
    assert_eq!(parse_native_slice("chunks/ABC"), None);
}

#[test]
fn kerchunk_relative_targets_resolve_against_manifest() {
    use crate::kerchunk::resolve_target_uri;
    assert_eq!(
        resolve_target_uri("https://h.example/refs/m.json?sig=1", "./a.nc").unwrap(),
        "https://h.example/refs/a.nc"
    );
    assert_eq!(
        resolve_target_uri("/data/refs/m.json", "../g/a.nc").unwrap(),
        "/data/g/a.nc"
    );
    assert_eq!(
        resolve_target_uri("https://h.example/m.json", "s3://b/k").unwrap(),
        "s3://b/k"
    );
    assert!(resolve_target_uri("https://h.example/m.json", "  ").is_err());
}

#[tokio::test]
async fn icechunk_time_travel_lazy_manifests_and_vcc_security() {
    let snap_t0 = [1u8; 12];
    let snap_t1 = [2u8; 12];
    let snap_t0_id = encode_crockford(&snap_t0);
    let snap_t1_id = encode_crockford(&snap_t1);

    let man_t0 = [10u8; 12];
    let man_t1_left = [11u8; 12];
    let man_t1_right = [12u8; 12];
    let man_t0_id = encode_crockford(&man_t0);
    let man_t1_left_id = encode_crockford(&man_t1_left);
    let man_t1_right_id = encode_crockford(&man_t1_right);

    let native_chunk = [20u8; 12];
    let native_chunk_id = encode_crockford(&native_chunk);

    let node_temp = [0xA1u8; 8];
    let arr_meta = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": ["lat", "lon"],
        "fill_value": "NaN"
    });
    let arr_meta_bytes = serde_json::to_vec(&arr_meta).unwrap();

    let s0_bytes = build_test_snapshot(
        snap_t0,
        br#"{"attributes":{}}"#,
        &[TestArraySpec {
            node_id: node_temp,
            path: "/temp".into(),
            zarr_json: arr_meta_bytes.clone(),
            shape: vec![(4, 2), (4, 2)],
            dim_names: vec!["lat".into(), "lon".into()],
            manifests: vec![(man_t0, vec![(0, 2), (0, 2)])],
        }],
    );
    let s1_bytes = build_test_snapshot(
        snap_t1,
        br#"{"attributes":{}}"#,
        &[TestArraySpec {
            node_id: node_temp,
            path: "/temp".into(),
            zarr_json: arr_meta_bytes,
            shape: vec![(4, 2), (4, 2)],
            dim_names: vec!["lat".into(), "lon".into()],
            manifests: vec![
                (man_t1_left, vec![(0, 2), (0, 1)]),
                (man_t1_right, vec![(0, 2), (1, 2)]),
            ],
        }],
    );

    let inline_t0: Vec<u8> = [10.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    let native_t1: Vec<u8> = [99.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut mem = MemoryStore::new();
    mem.insert(
        "config.yaml",
        b"virtual_chunk_containers:\n  - url_prefix: https://allowed.example/\n".to_vec(),
    );
    // t0 snapshot pinned by tag v1.0; branch.main has old seq & newer lex-first seq!
    mem.insert(format!("snapshots/{snap_t0_id}"), s0_bytes);
    mem.insert(format!("snapshots/{snap_t1_id}"), s1_bytes);
    mem.insert(
        format!("manifests/{man_t0_id}"),
        build_test_manifest(
            man_t0,
            node_temp,
            &[TestChunk::Inline(vec![0, 0], inline_t0.clone())],
        ),
    );
    mem.insert(
        format!("manifests/{man_t1_left_id}"),
        build_test_manifest(
            man_t1_left,
            node_temp,
            &[TestChunk::Native(vec![0, 0], native_chunk, 128, 16)],
        ),
    );
    mem.insert(
        format!("manifests/{man_t1_right_id}"),
        build_test_manifest(
            man_t1_right,
            node_temp,
            &[TestChunk::Virtual(
                vec![0, 1],
                "https://evil.example/secret.bin".into(),
                0,
                16,
            )],
        ),
    );
    let mut blob = vec![0u8; 200];
    blob[128..144].copy_from_slice(&native_t1);
    mem.insert(format!("chunks/{native_chunk_id}"), blob);

    // Icechunk inverted sequence keys: lex-first wins!
    mem.insert(
        "refs/branch.main/00000001.json",
        format!(r#"{{"snapshot":"{snap_t1_id}"}}"#).into_bytes(),
    );
    mem.insert(
        "refs/branch.main/00000002.json",
        format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes(),
    );
    mem.insert(
        "refs/tag.v1.0/ref.json",
        format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes(),
    );

    let backing = Arc::new(mem);

    // Open tag=v1.0 -> reads inline t0 value (10.0)
    let store_tag = IcechunkStore::open(
        Arc::clone(&backing) as Arc<dyn ZarrStore>,
        &IcechunkRef::Tag("v1.0".into()),
    )
    .await
    .unwrap();
    assert_eq!(store_tag.snapshot_id(), snap_t0_id);
    let c0 = store_tag.get("temp/c/0/0").await.unwrap().unwrap();
    assert_eq!(c0, inline_t0);

    // Open default (branch=main) -> picks lex-first 00000001.json = t1!
    let before = backing.get_count();
    let store_main = IcechunkStore::open(
        Arc::clone(&backing) as Arc<dyn ZarrStore>,
        &IcechunkRef::Default,
    )
    .await
    .unwrap();
    assert_eq!(store_main.snapshot_id(), snap_t1_id);
    // Only man_t1_left must be fetched when querying [0, 0] (man_t1_right pruned by extents!)
    let c1 = store_main.get("temp/c/0/0").await.unwrap().unwrap();
    assert_eq!(c1, native_t1);
    let gets_used = backing.get_count() - before;
    // Must NOT fetch man_t1_right!
    assert!(
        gets_used <= 6,
        "unexpectedly eager manifest reads: {gets_used}"
    );

    // Querying [0, 1] hits unauthorized virtual chunk container -> Forbidden!
    let err = store_main.get("temp/c/0/1").await.unwrap_err();
    assert!(matches!(err, ZarrError::Forbidden(_)), "{err}");
}

#[test]
fn kerchunk_v1_parses_templates_base64_relative_uris_interns_and_decodes_fletcher32_zlib() {
    // Two compressed fletcher32+zlib f32 chunks stored contiguously inside a virtual granule.nc,
    // plus one inline base64 chunk and one whole-object chunk.
    let mk_chunk = |vals: [f32; 4]| {
        let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        raw.extend_from_slice(&hdf5_fletcher32(&raw).to_le_bytes());
        cogzilla_codec::compress_zlib(&raw).unwrap()
    };
    let c0 = mk_chunk([1.5, 2.5, 3.5, 4.5]);
    let c1 = mk_chunk([10.5, 20.5, 30.5, 40.5]);
    let c2 = mk_chunk([5.5, 6.5, 7.5, 8.5]);
    let c3 = mk_chunk([50.5, 60.5, 70.5, 80.5]);

    let mut nc_blob = Vec::new();
    nc_blob.extend_from_slice(&c0);
    nc_blob.extend_from_slice(&c1);

    let mut backing = MemoryStore::new();
    backing.insert("https://cdn.example/data/granule.nc", nc_blob);
    backing.insert("https://cdn.example/refs/whole.bin", c3);

    let c2_b64 = format!(
        "base64:{}",
        base64::engine::general_purpose::STANDARD.encode(&c2)
    );
    let zgroup = r#"{"zarr_format":2}"#;
    let zarray = r#"{"zarr_format":2,"shape":[4,4],"chunks":[2,2],"dtype":"<f4","fill_value":"NaN","order":"C","dimension_separator":".","filters":[{"id":"fletcher32"}],"compressor":{"id":"zlib","level":6}}"#;
    let zattrs = r#"{"_ARRAY_DIMENSIONS":["y","x"],"units":"K"}"#;

    let manifest = serde_json::json!({
        "version": 1,
        "templates": {
            "cdn": "https://cdn.example/data"
        },
        "refs": {
            ".zgroup": zgroup,
            "temp/.zarray": zarray,
            "temp/.zattrs": zattrs,
            "temp/0.0": ["{{cdn}}/granule.nc", 0, c0.len()],
            "temp/0.1": ["{{cdn}}/granule.nc", c0.len(), c1.len()],
            "temp/1.0": c2_b64,
            "temp/1.1": ["./whole.bin"]
        }
    });
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();

    let kstore = KerchunkStore::from_json_bytes(
        backing,
        "https://cdn.example/refs/manifest.json?sig=abc",
        &manifest_bytes,
    )
    .unwrap();

    // Both temp/0.0 and temp/0.1 resolved the same URI and share a single Arc<str>.
    assert_eq!(kstore.unique_external_uris(), 2);
    let loc0 = run_async(kstore.resolve_chunk("temp/0.0"))
        .unwrap()
        .unwrap();
    let loc1 = run_async(kstore.resolve_chunk("temp/0.1"))
        .unwrap()
        .unwrap();
    match (loc0, loc1) {
        (ChunkLocation::ByteRange { uri: u0, .. }, ChunkLocation::ByteRange { uri: u1, .. }) => {
            assert_eq!(u0.as_ref(), "https://cdn.example/data/granule.nc");
            assert!(Arc::ptr_eq(&u0, &u1), "external URIs must be interned");
        }
        other => panic!("unexpected locations: {other:?}"),
    }

    // Open via both direct open_hierarchy() and standard ZarrHierarchy::open()!
    let h_fast = run_async(kstore.open_hierarchy()).unwrap();
    let h_open = run_async(ZarrHierarchy::open(&kstore)).unwrap();
    assert_eq!(h_fast.array("temp").unwrap().shape, vec![4, 4]);
    assert_eq!(h_open.array("temp").unwrap().shape, vec![4, 4]);

    let meta = h_fast.array("temp").unwrap();
    let wb = run_async(read_chunk_window(&kstore, "temp", meta, 0, 0, 4, 4)).unwrap();
    assert_eq!(wb.blocks.len(), 4);
    assert_eq!(wb.blocks[0].as_ref().unwrap().data.get_f32(0), 1.5);
    assert_eq!(wb.blocks[1].as_ref().unwrap().data.get_f32(3), 40.5);
    assert_eq!(wb.blocks[2].as_ref().unwrap().data.get_f32(0), 5.5);
    assert_eq!(wb.blocks[3].as_ref().unwrap().data.get_f32(3), 80.5);
}

#[tokio::test]
async fn icechunk_manifest_validator_survives_bridge_and_window_decode() {
    use std::fs;
    use zv::Store as _;

    let root = std::env::temp_dir().join(format!("icechunk-revision-{}", std::process::id()));
    fs::create_dir_all(root.join("snapshots")).unwrap();
    fs::create_dir_all(root.join("manifests")).unwrap();
    let object = root.join("source.bin");
    let uri = object.to_str().unwrap();
    let pixels = [17u8, 23, 51, 99];
    let blob = [0xff, 0xff, 17, 23, 51, 99, 0xaa];
    fs::write(&object, blob).unwrap();
    let revision = cogzilla_rt::LocalFileIdentity::from_metadata(&fs::metadata(&object).unwrap())
        .to_zarr_validator();
    let snap = [1; 12];
    let manifest = [2; 12];
    let node = [3; 8];
    let id = encode_crockford(&snap);
    let key = "a/c/0/0";
    let metadata = serde_json::json!({
        "zarr_format": 3, "node_type": "array", "shape": [2, 2], "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "codecs": [{"name": "bytes"}], "fill_value": 0, "dimension_names": ["y", "x"]
    });
    let snapshot = build_test_snapshot(
        snap,
        br#"{"attributes":{}}"#,
        &[TestArraySpec {
            node_id: node,
            path: "/a".into(),
            zarr_json: metadata.to_string().into_bytes(),
            shape: vec![(2, 2), (2, 2)],
            dim_names: vec!["y".into(), "x".into()],
            manifests: vec![(manifest, vec![(0, 1), (0, 1)])],
        }],
    );
    let refs = build_test_manifest(
        manifest,
        node,
        &[TestChunk::VirtualEtag(
            vec![0, 0],
            uri.into(),
            2,
            4,
            revision.clone(),
        )],
    );
    let mut mem = zv::MemoryStore::new();
    for (path, bytes) in [
        (format!("snapshots/{id}"), snapshot),
        (format!("manifests/{}", encode_crockford(&manifest)), refs),
    ] {
        fs::write(root.join(&path), &bytes).unwrap();
        mem.insert(path, bytes);
    }
    mem.insert(uri, blob.to_vec());

    // 1. The standalone reader must enforce even a conflicting caller pin
    // against the manifest, independently of any transport support.
    let policy = VirtualConfig::default().endpoint_policy();
    let direct = zv::IcechunkStore::builder(mem)
        .version(zv::IcechunkRef::Snapshot(zv::SnapshotId::new(&id).unwrap()))
        .config_yaml(zv::ConfigYaml::Absent)
        .undeclared_containers(zv::UndeclaredContainers::EndpointPolicyOnly)
        .endpoints(policy.clone())
        .open()
        .await
        .unwrap();
    let pinned = GetOptions::default().with_if_match(&revision);
    assert_eq!(
        direct
            .get(key, pinned)
            .await
            .unwrap()
            .unwrap()
            .bytes
            .as_ref(),
        pixels
    );
    let spans = [
        zv::ByteRange::from_offset_len(2, 2).unwrap(),
        zv::ByteRange::from_offset_len(0, 2).unwrap(),
    ];
    let parts = direct
        .get_ranges(key, &spans, pinned)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(parts[0].as_ref(), &pixels[2..]);
    assert_eq!(parts[1].as_ref(), &pixels[..2]);
    assert_eq!(
        direct
            .get(key, pinned.with_if_match("other"))
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::SourceChanged
    );

    // 2. Use a real file identity and verify whole, bounded, suffix and
    // multi-range reads on both sides of the bridge.
    let fs_store = Arc::new(crate::FsStore::new(&root));
    let transport = ZvBacking(fs_store.clone());
    let auth = policy.authorize(Origin::Local, uri).unwrap();
    let modified = fs::metadata(&object)
        .unwrap()
        .modified()
        .unwrap()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let timestamp = |when| GetOptions::default().with_if_unmodified_since(when);
    assert!(
        transport
            .get_external(&auth, timestamp(modified))
            .await
            .unwrap()
            .is_some()
    );
    assert_eq!(
        transport
            .get_external(&auth, timestamp(modified - 1))
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::SourceChanged
    );
    let capped = GetOptions::default().with_max_bytes(2);
    let parts = transport
        .get_external_ranges(&auth, &spans, capped)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(parts[0].as_ref(), &blob[2..4]);
    assert_eq!(parts[1].as_ref(), &blob[..2]);
    for (opts, kind) in [
        (capped.with_max_bytes(1), ErrorKind::LimitExceeded),
        (timestamp(modified - 1), ErrorKind::SourceChanged),
        (pinned.with_if_match("other"), ErrorKind::SourceChanged),
    ] {
        assert_eq!(
            transport
                .get_external_ranges(&auth, &spans, opts)
                .await
                .unwrap_err()
                .kind(),
            kind
        );
    }
    let reads = [
        (pinned, &blob[..]),
        (pinned.with_bounded_range(2, 4).unwrap(), &blob[2..6]),
        (pinned.with_range(GetRange::Suffix(2)), &blob[5..]),
    ];
    for (opts, expected) in reads {
        for result in [
            transport.get("source.bin", opts).await,
            transport.get_external(&auth, opts).await,
        ] {
            let r = result.unwrap().unwrap();
            assert_eq!(r.bytes.as_ref(), expected);
            assert_eq!(r.validator.as_deref(), Some(revision.as_str()));
        }
    }
    let store = IcechunkStore::open_snapshot(fs_store, &id).await.unwrap();
    assert_eq!(
        store.get_with_validator(key).await.unwrap(),
        Some((pixels.to_vec(), Some(revision.clone())))
    );
    assert_eq!(
        store
            .get_suffix_with_size_and_validator(key, 2)
            .await
            .unwrap(),
        Some((vec![51, 99], 4, Some(revision.clone())))
    );
    assert_eq!(
        store
            .get_ranges_for_key_validated(key, &[(2, 2), (0, 2)], Some(&revision))
            .await
            .unwrap(),
        vec![Some(vec![51, 99]), Some(vec![17, 23])]
    );

    // 3. Decode through the normal batched reader. Replace the file at the
    // same path and length so neither offsets nor size reveal the mutation.
    let hierarchy = store.hierarchy();
    let meta = hierarchy.array("a").unwrap();
    let read = || read_chunk_window(&*store, "a", meta, 0, 0, 2, 2);
    let window = read().await.unwrap();
    let data = &window.blocks[0].as_ref().unwrap().data;
    for (i, &pixel) in pixels.iter().enumerate() {
        assert_eq!(data.get_f32(i), f32::from(pixel));
    }
    let replacement = root.join("replacement.bin");
    fs::write(&replacement, [42; 7]).unwrap();
    fs::rename(replacement, &object).unwrap();
    for (opts, _) in reads {
        for result in [
            transport.get("source.bin", opts).await,
            transport.get_external(&auth, opts).await,
        ] {
            assert_eq!(result.unwrap_err().kind(), ErrorKind::SourceChanged);
        }
    }
    assert!(matches!(
        store.get(key).await,
        Err(ZarrError::SourceChanged { .. })
    ));
    assert!(matches!(
        store.get_range_validated(key, 0, 2, Some(&revision)).await,
        Err(ZarrError::SourceChanged { .. })
    ));
    assert!(matches!(
        store
            .get_ranges_for_key_validated(key, &[(0, 2)], Some(&revision))
            .await,
        Err(ZarrError::SourceChanged { .. })
    ));
    assert!(matches!(read().await, Err(ZarrError::SourceChanged { .. })));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn external_suffix_uses_uri_namespace_and_reports_total() {
    struct ExternalOnly;
    impl ZarrStore for ExternalOnly {
        fn get<'a>(&'a self, _: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            panic!("external URI routed through relative store keys")
        }
        fn get_external_object<'a>(
            &'a self,
            uri: &'a str,
            _: usize,
        ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            assert_eq!(uri, "https://data.example/chunk");
            Box::pin(async { Ok(Some(b"hello".to_vec())) })
        }
        fn is_remote_store(&self) -> bool {
            true
        }
    }
    run_async(async {
        let store = ZvBacking(&ExternalOnly);
        for (n, expected) in [(0, ""), (2, "lo"), (9, "hello")] {
            let opts = GetOptions::default().with_range(GetRange::Suffix(n));
            let got = store
                .read_external("https://data.example/chunk", opts)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(got.bytes, expected);
            assert_eq!(got.total_size, Some(5));
            assert!(matches!(
                store.read_external("file:///local", opts).await,
                Err(ZarrError::Forbidden(_))
            ));
        }
    });
}
