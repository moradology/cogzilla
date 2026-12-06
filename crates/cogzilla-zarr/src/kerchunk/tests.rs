use super::*;
use crate::codecs::hdf5_fletcher32;
use crate::hierarchy::MemoryStore;
use crate::reader::read_chunk_window;

fn run_async<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(fut)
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
    let loc0 = run_async(kstore.resolve_chunk("temp/0.0")).unwrap().unwrap();
    let loc1 = run_async(kstore.resolve_chunk("temp/0.1")).unwrap().unwrap();
    match (loc0, loc1) {
        (
            ChunkLocation::ByteRange { uri: u0, .. },
            ChunkLocation::ByteRange { uri: u1, .. },
        ) => {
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

#[test]
fn kerchunk_rejects_bad_version_unknown_template_and_preserves_local_ssrf_path() {
    let bad_ver = br#"{"version":2,"refs":{}}"#;
    let err = KerchunkStore::from_json_bytes(
        MemoryStore::new(),
        "https://example.com/refs.json",
        bad_ver,
    )
    .err()
    .unwrap();
    assert!(matches!(err, ZarrError::UnsupportedVersion(2)));

    let bad_tmpl = br#"{"version":1,"refs":{"a/0.0":["{{nope}}/x.nc",0,4]}}"#;
    let err = KerchunkStore::from_json_bytes(
        MemoryStore::new(),
        "https://example.com/refs.json",
        bad_tmpl,
    )
    .err()
    .unwrap();
    assert!(matches!(err, ZarrError::BadField { .. }), "{err}");

    // Absolute local path must NOT be turned into https://example.com/etc/passwd!
    let ssrf = br#"{"version":1,"refs":{"a/0.0":["/etc/passwd",0,16]}}"#;
    let ks = KerchunkStore::from_json_bytes(
        MemoryStore::new(),
        "https://example.com/dir/refs.json",
        ssrf,
    )
    .unwrap();
    let loc = run_async(ks.resolve_chunk("a/0.0")).unwrap().unwrap();
    assert!(matches!(
        loc,
        ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "/etc/passwd"
    ));
}
