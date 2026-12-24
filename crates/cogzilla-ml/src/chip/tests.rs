use super::*;
use cogzilla_tiler::SampleType;

#[test]
fn validate_patch_id_rejects_traversal_and_unsafe_characters() {
    assert!(validate_patch_id("patch_000001").is_ok());
    assert!(validate_patch_id("tile-1.a").is_ok());
    for bad in [
        "",
        ".",
        "..",
        "../escape",
        "a/../b",
        "sub/patch",
        "sub\\patch",
        "bad\0id",
    ] {
        let err = validate_patch_id(bad).unwrap_err();
        assert!(
            matches!(err, MlError::InvalidArgument(_)),
            "expected InvalidArgument for {bad:?}, got {err:?}"
        );
    }
}

fn dummy_patch(id: &str) -> ManifestPatch {
    ManifestPatch {
        patch_id: id.into(),
        epsg: 32610,
        affine: [10.0, 0.0, 500_000.0, 0.0, -10.0, 4_200_000.0],
        width: 4,
        height: 4,
        bbox: [-122.5, 37.7, -122.4, 37.8],
        scene_ids: vec!["scene-0".into()],
        timestamp: Some("2024-06-01T00:00:00Z".into()),
    }
}

fn dummy_modality(name: &str, channels: usize, w: usize, h: usize) -> EvaluatedModality {
    let pixels = w * h;
    let data_f32: Vec<f32> = (0..(channels * pixels)).map(|i| i as f32 * 0.5).collect();
    let mut valid_mask = vec![1u8; pixels];
    if !valid_mask.is_empty() {
        valid_mask[0] = 0;
    }
    EvaluatedModality {
        name: name.into(),
        channels,
        width: w,
        height: h,
        data_f32,
        valid_mask,
        band_names: (1..=channels).map(|c| format!("B{c}")).collect(),
        nodata: Some(-9999.0),
    }
}

#[test]
fn select_and_order_patches_shuffle_determinism_and_ddp_sharding() {
    let patches: Vec<ManifestPatch> = (0..12).map(|i| dummy_patch(&format!("p_{i:02}"))).collect();

    // Unshuffled preserves order.
    let unshuffled = select_and_order_patches(&patches, 42, false, None).unwrap();
    assert_eq!(unshuffled, patches);

    // Shuffled is deterministic for same seed and differs from unshuffled.
    let shuf_a = select_and_order_patches(&patches, 42, true, None).unwrap();
    let shuf_b = select_and_order_patches(&patches, 42, true, None).unwrap();
    assert_eq!(shuf_a, shuf_b);
    assert_ne!(shuf_a, patches);

    // DDP shards 0/3, 1/3, 2/3 partition all 12 patches disjointly.
    let mut seen = HashSet::new();
    for rank in 0..3 {
        let shard =
            select_and_order_patches(&patches, 42, true, Some(&format!("{rank}/3"))).unwrap();
        assert_eq!(shard.len(), 4);
        for p in shard {
            assert!(seen.insert(p.patch_id));
        }
    }
    assert_eq!(seen.len(), 12);

    // Invalid shard spec returns InvalidArgument.
    assert!(select_and_order_patches(&patches, 42, false, Some("3/3")).is_err());
}

#[test]
fn encode_modality_and_label_safetensors_roundtrip_all_variants() {
    use crate::tensor::decode_safetensors;

    let patch = dummy_patch("patch_000001");
    let modality = dummy_modality("rgb", 2, 4, 4);

    let st_bytes = encode_modality_safetensors(&patch, &modality).unwrap();
    let hdr_len = u64::from_le_bytes(st_bytes[0..8].try_into().unwrap()) as usize;
    assert_eq!((8 + hdr_len) % 64, 0);

    let decoded = decode_safetensors(&st_bytes).unwrap();
    assert_eq!(decoded.metadata["crs"], "EPSG:32610");
    assert_eq!(decoded.metadata["nodata"], "-9999");
    assert_eq!(decoded.tensors["data"].0, SafeTensorDtype::F32);
    assert_eq!(decoded.tensors["data"].1, vec![2, 4, 4]);
    assert_eq!(decoded.tensors["valid_mask"].0, SafeTensorDtype::U8);
    assert_eq!(decoded.tensors["valid_mask"].1, vec![4, 4]);
    assert_eq!(
        decoded.tensors["valid_mask"].2,
        modality.valid_mask.as_slice()
    );

    // I32, U32, and FractionalF32 label variants.
    let lbl_i32 = BurnedLabels::I32 {
        data: vec![0, 1, 2, 3],
        width: 2,
        height: 2,
    };
    let enc_i32 = encode_label_safetensors(&patch, &lbl_i32).unwrap();
    let dec_i32 = decode_safetensors(&enc_i32).unwrap();
    assert_eq!(dec_i32.tensors["label"].0, SafeTensorDtype::I32);
    assert_eq!(dec_i32.tensors["label"].1, vec![2, 2]);

    let lbl_u32 = BurnedLabels::U32 {
        data: vec![10, 20, 30, 40],
        width: 2,
        height: 2,
    };
    let enc_u32 = encode_label_safetensors(&patch, &lbl_u32).unwrap();
    let dec_u32 = decode_safetensors(&enc_u32).unwrap();
    assert_eq!(dec_u32.tensors["label"].0, SafeTensorDtype::U32);
    assert_eq!(dec_u32.tensors["label"].1, vec![2, 2]);

    let lbl_frac = BurnedLabels::FractionalF32 {
        data: vec![0.25; 3 * 2 * 2],
        classes: 3,
        width: 2,
        height: 2,
    };
    let enc_frac = encode_label_safetensors(&patch, &lbl_frac).unwrap();
    let dec_frac = decode_safetensors(&enc_frac).unwrap();
    assert_eq!(dec_frac.tensors["label"].0, SafeTensorDtype::F32);
    assert_eq!(dec_frac.tensors["label"].1, vec![3, 2, 2]);
}

#[test]
fn write_patch_to_tar_and_sidecar_json_roundtrip_and_safety() {
    let ep = EvaluatedPatch {
        patch: dummy_patch("patch_000007"),
        modalities: vec![
            dummy_modality("image", 2, 4, 4),
            dummy_modality("dem", 1, 4, 4),
        ],
        label: Some(BurnedLabels::I32 {
            data: vec![1; 16],
            width: 4,
            height: 4,
        }),
    };

    let mut tar_buf = Vec::new();
    {
        let mut tw = TarWriter::new(&mut tar_buf);
        write_patch_to_tar(&mut tw, &ep).unwrap();
        tw.finish().unwrap();
    }
    let entries = parse_tar_entries(&tar_buf).unwrap();
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "patch_000007.image.safetensors",
            "patch_000007.dem.safetensors",
            "patch_000007.mask.safetensors",
            "patch_000007.json",
        ]
    );
    let sidecar: serde_json::Value = serde_json::from_slice(&entries[3].1).unwrap();
    assert_eq!(sidecar["patch_id"], "patch_000007");
    assert_eq!(sidecar["epsg"], 32610);
    assert_eq!(sidecar["has_label"], true);
    assert_eq!(sidecar["modalities"].as_array().unwrap().len(), 2);

    // Traversal modality name must be rejected.
    let mut bad_ep = ep;
    bad_ep.modalities[0].name = "../evil".into();
    let mut sink = Vec::new();
    let mut tw = TarWriter::new(&mut sink);
    assert!(write_patch_to_tar(&mut tw, &bad_ep).is_err());
}

#[tokio::test]
async fn chip_geotiffs_keep_the_manifest_affine_for_modality_and_label() {
    let store = cogzilla_tiler::MemoryByteStore::new();
    let ctx = Arc::new(TilerContext::new(store.clone(), 1 << 20));
    let label = BurnedLabels::I32 {
        data: vec![1, 2, 3, 4],
        width: 2,
        height: 2,
    };
    let mut image = dummy_modality("image", 1, 2, 2);
    image.nodata = None;
    for (i, affine) in [[1., 0., 0., 0., 1., 0.], [0., 1., 0., -1., 0., 2.]]
        .into_iter()
        .enumerate()
    {
        let patch = ManifestPatch {
            width: 2,
            height: 2,
            epsg: 4326,
            affine,
            ..dummy_patch("p")
        };
        for (name, tif) in [
            ("image", encode_modality_geotiff(&patch, &image)),
            ("label", encode_label_geotiff(&patch, &label)),
        ] {
            let uri = format!("mem://{name}_{i}.tif");
            store.insert(&uri, tif.unwrap().to_vec());
            let reader = CogReader::open(ctx.clone(), &uri).await.unwrap();
            assert_eq!(
                reader.cog.index.full_res().pixel_to_crs,
                patch.to_geobox().unwrap().affine
            );
        }
    }
}

#[tokio::test]
async fn exported_channels_and_dataset_mask_round_trip() {
    let store = cogzilla_tiler::MemoryByteStore::new();
    let ctx = Arc::new(TilerContext::new(store.clone(), 1 << 20));
    for (width, channels) in [(1, 16), (2, 1), (2, 16)] {
        let patch = ManifestPatch {
            width,
            height: 1,
            epsg: 4326,
            affine: [1., 0., 0., 0., -1., 1.],
            ..dummy_patch("p")
        };
        let mut m = dummy_modality("image", channels, width as usize, 1);
        m.nodata = None;
        m.valid_mask = if width == 1 { vec![1] } else { vec![1, 0] };
        m.data_f32 = if width == 1 {
            (1..=16).map(|i| i as f32).collect()
        } else {
            (0..channels).flat_map(|c| [7.0 + c as f32, 9.0]).collect()
        };
        let uri = format!("mem://{width}_{channels}.tif");
        store.insert(&uri, encode_modality_geotiff(&patch, &m).unwrap().to_vec());
        let reader = CogReader::open(ctx.clone(), &uri).await.unwrap();
        let ifd = reader.cog.index.full_res();
        assert_eq!(usize::from(ifd.samples_per_pixel), channels);
        let opts = ReadOpts {
            resample: cogzilla_tiler::ResampleMode::Nearest,
            ..Default::default()
        };
        let buf = reader
            .read(&patch.to_geobox().unwrap(), &opts)
            .await
            .unwrap();
        if width == 1 {
            for c in 0..channels {
                assert_eq!(buf.band_to_f32(c).unwrap(), [(c + 1) as f32]);
            }
        } else {
            assert!(ifd.mask_ifd.is_some());
            assert!(matches!(buf.mask(), RasterMask::AlphaU8(v) if v[0] != 0 && v[1] == 0));
            assert_eq!(
                buf.band_to_f32(channels - 1).unwrap()[0],
                7.0 + (channels - 1) as f32
            );
        }
    }
}

#[tokio::test]
async fn zarr_expression_reaches_chip_and_corpus_stats() {
    let store = cogzilla_tiler::MemoryByteStore::new();
    let base = "mem://cube.zarr";
    let array = |shape: &[usize]| {
        json!({"zarr_format":2,"shape":shape,"chunks":shape,
        "dtype":"<f4","compressor":null,"fill_value":null,"order":"C","filters":null})
    };
    let meta = json!({"zarr_consolidated_format":1,"metadata":{
        ".zgroup":{"zarr_format":2}, ".zattrs":{},
        "lon/.zarray":array(&[2]), "lon/.zattrs":{"_ARRAY_DIMENSIONS":["lon"]},
        "lat/.zarray":array(&[2]), "lat/.zattrs":{"_ARRAY_DIMENSIONS":["lat"]},
        "v/.zarray":array(&[2,2]), "v/.zattrs":{"_ARRAY_DIMENSIONS":["lat","lon"]}
    }});
    store.insert(format!("{base}/.zmetadata"), meta.to_string().into_bytes());
    for (key, values) in [
        ("lon/0", &[0.5, 1.5][..]),
        ("lat/0", &[1.5, 0.5]),
        ("v/0.0", &[3.; 4]),
    ] {
        store.insert(format!("{base}/{key}"), f32_slice_to_le_bytes(values));
    }
    let recipe: DatasetRecipe = serde_json::from_value(json!({"modalities":[{
        "name":"image","kind":"zarr","uri":base,"variable":"v","expression":"b1*2","resample":"nearest"
    }]}))
    .unwrap();
    let patch = ManifestPatch {
        width: 1,
        height: 1,
        epsg: 4326,
        affine: [1., 0., 0., 0., -1., 1.],
        timestamp: None,
        ..dummy_patch("p")
    };
    let ctx = Arc::new(TilerContext::new(store.clone(), 1 << 20));
    let ep = evaluate_patch(ctx, Arc::default(), &patch, &recipe, None, 0.0)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(ep.modalities[0].data_f32, [6.0]);
    let cfg = crate::stats::StatsConfig {
        recipe,
        ..Default::default()
    };
    let stats = crate::stats::run_stats_with_store(store, &[patch], &cfg)
        .await
        .unwrap();
    assert_eq!(stats.modalities["image"][0].mean, 6.0);
}

#[tokio::test]
async fn encode_modality_and_label_geotiff_produce_valid_readable_cogs() {
    use cogzilla_tiler::MemoryByteStore;

    let patch = dummy_patch("patch_tif");
    let modality = dummy_modality("image", 2, 4, 4);
    let mod_tif = encode_modality_geotiff(&patch, &modality).unwrap();

    let store = MemoryByteStore::new();
    store.insert("mem://mod.tif", mod_tif.to_vec());
    let ctx = Arc::new(TilerContext::new(store.clone(), 4 * 1024 * 1024));
    let reader = CogReader::open(ctx.clone(), "mem://mod.tif").await.unwrap();
    let full = reader.cog.index.full_res();
    assert_eq!((full.width, full.height), (4, 4));
    assert_eq!(reader.cog.index.geo_keys.projected_cs_type, Some(32610));

    // Verify all three BurnedLabels variants encode as valid readable GeoTIFFs.
    let labels = [
        (
            "mem://lbl_i32.tif",
            BurnedLabels::I32 {
                data: vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
                width: 4,
                height: 4,
            },
            1u16,
        ),
        (
            "mem://lbl_u32.tif",
            BurnedLabels::U32 {
                data: vec![10; 16],
                width: 4,
                height: 4,
            },
            1u16,
        ),
        (
            "mem://lbl_frac.tif",
            BurnedLabels::FractionalF32 {
                data: vec![0.5; 3 * 16],
                classes: 3,
                width: 4,
                height: 4,
            },
            3u16,
        ),
    ];
    for (uri, lbl, expected_bands) in labels {
        let tif = encode_label_geotiff(&patch, &lbl).unwrap();
        store.insert(uri, tif.to_vec());
        let r = CogReader::open(ctx.clone(), uri).await.unwrap();
        let f = r.cog.index.full_res();
        assert_eq!(
            (f.width, f.height, f.samples_per_pixel),
            (4, 4, expected_bands)
        );
    }
}

#[test]
fn resume_fingerprint_is_canonical_and_detects_mutations() {
    let patches = vec![dummy_patch("p0"), dummy_patch("p1")];
    let cfg = ChipConfig::default();
    let fp_base = build_resume_fingerprint(&patches, &cfg).unwrap();
    assert_eq!(fp_base, build_resume_fingerprint(&patches, &cfg).unwrap());

    // Canonical JSON hashing is invariant to object key insertion order.
    let v1 = json!({"b": 2, "a": [true, null, "hi"]});
    let v2 = json!({"a": [true, null, "hi"], "b": 2});
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0xcbf2_9ce4_8422_2325u64;
    hash_canonical_json_value(&v1, &mut h1);
    hash_canonical_json_value(&v2, &mut h2);
    assert_eq!(h1, h2);

    // Mutating format, shard_size, min_valid, seed, shuffle, shard, or manifest changes fingerprint.
    let mut cfg_fmt = cfg.clone();
    cfg_fmt.format = ChipFormat::SafeTensorsDir;
    assert_ne!(
        build_resume_fingerprint(&patches, &cfg_fmt).unwrap(),
        fp_base
    );

    let mut cfg_seed = cfg.clone();
    cfg_seed.seed = 999;
    assert_ne!(
        build_resume_fingerprint(&patches, &cfg_seed).unwrap(),
        fp_base
    );

    let mut cfg_shard = cfg.clone();
    cfg_shard.shard = Some("0/2".into());
    assert_ne!(
        build_resume_fingerprint(&patches, &cfg_shard).unwrap(),
        fp_base
    );

    let fp_shorter = build_resume_fingerprint(&patches[..1], &cfg).unwrap();
    assert_ne!(fp_shorter.manifest_hash, fp_base.manifest_hash);
}

struct TestTempDir(PathBuf);

impl TestTempDir {
    fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_ml_chip_{label}_{}_{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sorted_entry_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn assert_no_stray_temp_or_part_files(dir: &Path) {
    let stray: Vec<String> = sorted_entry_names(dir)
        .into_iter()
        .filter(|n| n.contains(".tmp.") || n.contains(".tar.part"))
        .collect();
    assert!(
        stray.is_empty(),
        "expected zero stray temp/part files in {}, found: {stray:?}",
        dir.display()
    );
}

fn single_cog_recipe(uri: &str) -> DatasetRecipe {
    DatasetRecipe {
        version: Some(1),
        modalities: vec![ModalitySpec {
            name: "image".into(),
            kind: ModalityKind::Cog,
            uri: uri.into(),
            bands: vec![],
            assets: vec![],
            variable: None,
            expression: None,
            sar_filter: None,
            resample: "nearest".into(),
            nodata: None,
            unscale: false,
        }],
        labels: None,
    }
}

#[tokio::test]
async fn run_chip_webdataset_tar_atomic_write_and_overwrite_leave_no_part_or_tmp_files() {
    use cogzilla_tiler::MemoryByteStore;

    let tmp = TestTempDir::new("tar_atomic");
    let patch0 = dummy_patch("patch_000000");
    let cog_bytes = encode_modality_geotiff(&patch0, &dummy_modality("image", 1, 4, 4)).unwrap();

    let store = MemoryByteStore::new();
    store.insert("mem://tiny.tif", cog_bytes.to_vec());

    let cfg = ChipConfig {
        recipe: single_cog_recipe("mem://tiny.tif"),
        format: ChipFormat::WebDatasetTar,
        out_dir: tmp.path().to_path_buf(),
        shard_size: 16,
        resume: false,
        continue_on_error: false,
        concurrency: 2,
        ..ChipConfig::default()
    };

    // Initial atomic shard creation.
    let summary1 = run_chip_with_store(store.clone(), std::slice::from_ref(&patch0), &cfg)
        .await
        .unwrap();
    assert_eq!(summary1.patches_emitted, 1);
    assert_eq!(summary1.shards_written, 1);
    assert_no_stray_temp_or_part_files(tmp.path());

    let shard_path = tmp.path().join("shard-00000.tar");
    let entries1 = parse_tar_entries(&std::fs::read(&shard_path).unwrap()).unwrap();
    let names1: Vec<&str> = entries1.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names1,
        vec!["patch_000000.image.safetensors", "patch_000000.json"]
    );

    // Atomic overwrite of the existing shard with 2 patches.
    let patch1 = dummy_patch("patch_000001");
    let summary2 = run_chip_with_store(store, &[patch0, patch1], &cfg)
        .await
        .unwrap();
    assert_eq!(summary2.patches_emitted, 2);
    assert_eq!(summary2.shards_written, 1);
    assert_no_stray_temp_or_part_files(tmp.path());

    let entries2 = parse_tar_entries(&std::fs::read(&shard_path).unwrap()).unwrap();
    let names2: Vec<&str> = entries2.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names2,
        vec![
            "patch_000000.image.safetensors",
            "patch_000000.json",
            "patch_000001.image.safetensors",
            "patch_000001.json",
        ]
    );
}

#[tokio::test]
async fn run_chip_webdataset_tar_error_cleans_up_part_file_and_preserves_existing_shard() {
    use cogzilla_tiler::MemoryByteStore;

    let tmp = TestTempDir::new("tar_err");
    let shard_path = tmp.path().join("shard-00000.tar");
    let sentinel = b"existing-good-shard-bytes";
    std::fs::write(&shard_path, sentinel).unwrap();

    let store = MemoryByteStore::new();
    let cfg = ChipConfig {
        recipe: single_cog_recipe("mem://missing.tif"),
        format: ChipFormat::WebDatasetTar,
        out_dir: tmp.path().to_path_buf(),
        shard_size: 4,
        resume: false,
        continue_on_error: false,
        concurrency: 1,
        ..ChipConfig::default()
    };

    let err = run_chip_with_store(store, &[dummy_patch("patch_fail")], &cfg)
        .await
        .unwrap_err();
    assert!(!err.to_string().is_empty());

    // Original shard must remain untouched and TempFileGuard must unlink the `.tar.part.*` file.
    assert_eq!(std::fs::read(&shard_path).unwrap(), sentinel);
    assert_no_stray_temp_or_part_files(tmp.path());
}

#[derive(Clone)]
struct PendingStore {
    entered: Arc<tokio::sync::Notify>,
}

impl ByteStore for PendingStore {
    async fn get_range(
        &self,
        _uri: &str,
        _offset: u64,
        _len: u64,
    ) -> Result<cogzilla_tiler::RangeResponse, cogzilla_tiler::IoError> {
        self.entered.notify_waiters();
        std::future::pending().await
    }

    async fn get_suffix(
        &self,
        _uri: &str,
        _suffix_len: u64,
    ) -> Result<Option<cogzilla_tiler::RangeResponse>, cogzilla_tiler::IoError> {
        self.entered.notify_waiters();
        std::future::pending().await
    }

    async fn get_size(&self, _uri: &str) -> Result<Option<u64>, cogzilla_tiler::IoError> {
        self.entered.notify_waiters();
        std::future::pending().await
    }

    async fn get_bytes_capped(
        &self,
        _uri: &str,
        _max_bytes: usize,
    ) -> Result<bytes::Bytes, cogzilla_tiler::IoError> {
        self.entered.notify_waiters();
        std::future::pending().await
    }
}

impl CogBlockStore for PendingStore {}

#[tokio::test]
async fn run_chip_webdataset_tar_drop_cancels_cleanly_and_unlinks_part_file() {
    let tmp = TestTempDir::new("tar_cancel");
    let shard_path = tmp.path().join("shard-00000.tar");
    let sentinel = b"existing-good-shard-before-cancel";
    std::fs::write(&shard_path, sentinel).unwrap();

    let entered = Arc::new(tokio::sync::Notify::new());
    let store = PendingStore {
        entered: Arc::clone(&entered),
    };
    let cfg = ChipConfig {
        recipe: single_cog_recipe("mem://hangs.tif"),
        format: ChipFormat::WebDatasetTar,
        out_dir: tmp.path().to_path_buf(),
        shard_size: 4,
        resume: false,
        continue_on_error: false,
        concurrency: 1,
        ..ChipConfig::default()
    };
    let patches = vec![dummy_patch("patch_cancel")];

    {
        let mut fut = std::pin::pin!(run_chip_with_store(store, &patches, &cfg));
        let notified = entered.notified();
        tokio::select! {
            _ = &mut fut => panic!("PendingStore must never resolve"),
            () = notified => {}
        }

        // Confirm the `.tar.part.*` file is actually live on disk while suspended at `st.next().await`.
        let part_files: Vec<String> = sorted_entry_names(tmp.path())
            .into_iter()
            .filter(|n| n.starts_with("shard-00000.tar.part."))
            .collect();
        assert_eq!(
            part_files.len(),
            1,
            "expected active .tar.part.* file before cancellation, found: {part_files:?}"
        );
        // `fut` drops here, exercising `TempFileGuard::drop` after `TarWriter` drops.
    }

    assert_no_stray_temp_or_part_files(tmp.path());
    assert_eq!(std::fs::read(&shard_path).unwrap(), sentinel);
}

#[test]
fn write_dir_patch_atomic_write_overwrite_and_failure_cleanup() {
    use crate::tensor::decode_safetensors;

    let tmp = TestTempDir::new("dir_patch");
    let ep_v1 = EvaluatedPatch {
        patch: dummy_patch("patch_dir_01"),
        modalities: vec![dummy_modality("image", 1, 4, 4)],
        label: None,
    };

    write_dir_patch(tmp.path(), &ep_v1, ChipFormat::SafeTensorsDir).unwrap();
    assert_eq!(
        sorted_entry_names(tmp.path()),
        vec!["patch_dir_01.json", "patch_dir_01.safetensors"]
    );
    let raw_v1 = std::fs::read(tmp.path().join("patch_dir_01.safetensors")).unwrap();
    let decoded_v1 = decode_safetensors(&raw_v1).unwrap();
    assert_eq!(decoded_v1.tensors["data"].1, vec![1, 4, 4]);

    // Overwrite existing patch outputs atomically with 2 channels.
    let ep_v2 = EvaluatedPatch {
        patch: dummy_patch("patch_dir_01"),
        modalities: vec![dummy_modality("image", 2, 4, 4)],
        label: None,
    };
    write_dir_patch(tmp.path(), &ep_v2, ChipFormat::SafeTensorsDir).unwrap();
    assert_eq!(
        sorted_entry_names(tmp.path()),
        vec!["patch_dir_01.json", "patch_dir_01.safetensors"]
    );
    let raw_v2 = std::fs::read(tmp.path().join("patch_dir_01.safetensors")).unwrap();
    let decoded_v2 = decode_safetensors(&raw_v2).unwrap();
    assert_eq!(decoded_v2.tensors["data"].1, vec![2, 4, 4]);

    // Blocking the target `.json` with a directory causes atomic rename to fail;
    // the directory stays intact and zero `.tmp.*` files leak.
    let blocked = tmp.path().join("patch_dir_02.json");
    std::fs::create_dir(&blocked).unwrap();
    let ep_blocked = EvaluatedPatch {
        patch: dummy_patch("patch_dir_02"),
        modalities: vec![dummy_modality("image", 1, 4, 4)],
        label: None,
    };
    assert!(write_dir_patch(tmp.path(), &ep_blocked, ChipFormat::SafeTensorsDir).is_err());
    assert!(blocked.is_dir());
    assert_no_stray_temp_or_part_files(tmp.path());
}

#[tokio::test]
async fn run_pipe_with_store_honors_continue_on_error() {
    use cogzilla_tiler::MemoryByteStore;

    let good = dummy_patch("patch_good");
    let mut bad = dummy_patch("patch_bad");
    bad.epsg = 9999; // invalid EPSG fails patch evaluation
    let cog_bytes = encode_modality_geotiff(&good, &dummy_modality("image", 1, 4, 4)).unwrap();

    let store = MemoryByteStore::new();
    store.insert("mem://tiny.tif", cog_bytes.to_vec());

    // With continue_on_error = false, the failing patch aborts the stream.
    let mut cfg = ChipConfig {
        recipe: single_cog_recipe("mem://tiny.tif"),
        format: ChipFormat::WebDatasetTar,
        continue_on_error: false,
        concurrency: 2,
        ..ChipConfig::default()
    };
    let mut buf_fail = Vec::new();
    assert!(
        run_pipe_with_store(
            store.clone(),
            &[bad.clone(), good.clone()],
            &cfg,
            &mut buf_fail
        )
        .await
        .is_err()
    );

    // With continue_on_error = true, the missing patch is recorded and valid patches still emit.
    cfg.continue_on_error = true;
    let mut buf_ok = Vec::new();
    let summary = run_pipe_with_store(store, &[bad, good], &cfg, &mut buf_ok)
        .await
        .unwrap();
    assert_eq!(summary.patches_processed, 2);
    assert_eq!(summary.patches_emitted, 1);
    assert_eq!(summary.patches_failed, 1);
    assert_eq!(summary.failed_patches.len(), 1);
    assert_eq!(summary.failed_patches[0].patch_id, "patch_bad");

    let entries = parse_tar_entries(&buf_ok).unwrap();
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec!["patch_good.image.safetensors", "patch_good.json"]
    );
}

#[tokio::test]
async fn reserved_and_duplicate_modality_names_rejected_before_writing() {
    use cogzilla_tiler::MemoryByteStore;

    let label = || {
        Some(BurnedLabels::I32 {
            data: vec![1; 16],
            width: 4,
            height: 4,
        })
    };
    let cases: [&[&str]; 4] = [
        &["mask"],
        &["image", "mask"],
        &["s2", "s2"],
        &["image", "dem", "dem"],
    ];
    for names in cases {
        let ep = EvaluatedPatch {
            patch: dummy_patch("p"),
            modalities: names.iter().map(|n| dummy_modality(n, 1, 4, 4)).collect(),
            label: label(),
        };

        let mut sink = Vec::new();
        assert!(
            write_patch_to_tar(&mut TarWriter::new(&mut sink), &ep).is_err(),
            "tar {names:?}"
        );
        assert!(
            sink.is_empty(),
            "tar {names:?} wrote members before rejecting"
        );

        for format in [ChipFormat::SafeTensorsDir, ChipFormat::GeoTiffDir] {
            let tmp = TestTempDir::new("dir_names");
            assert!(
                write_dir_patch(tmp.path(), &ep, format).is_err(),
                "dir {names:?}"
            );
            assert!(
                sorted_entry_names(tmp.path()).is_empty(),
                "dir {names:?} wrote files"
            );
        }

        // `prepare` rejects the recipe before any patch is evaluated.
        let tmp = TestTempDir::new("prepare_names");
        let mut recipe = single_cog_recipe("mem://missing.tif");
        let proto = recipe.modalities.pop().unwrap();
        recipe.modalities = names
            .iter()
            .map(|n| ModalitySpec {
                name: (*n).into(),
                ..proto.clone()
            })
            .collect();
        let cfg = ChipConfig {
            recipe,
            format: ChipFormat::SafeTensorsDir,
            out_dir: tmp.path().to_path_buf(),
            continue_on_error: true,
            ..ChipConfig::default()
        };
        let err = run_chip_with_store(MemoryByteStore::new(), &[dummy_patch("p")], &cfg)
            .await
            .unwrap_err();
        assert!(
            matches!(err, MlError::InvalidArgument(_)),
            "prepare {names:?}: {err:?}"
        );
    }
}

/// Delegates to a memory store, recording the most fetches ever in flight at once.
#[derive(Clone)]
struct HighWaterStore {
    inner: cogzilla_tiler::MemoryByteStore,
    active: Arc<std::sync::atomic::AtomicUsize>,
    peak: Arc<std::sync::atomic::AtomicUsize>,
}

impl HighWaterStore {
    async fn track<T>(&self, fut: impl Future<Output = T>) -> T {
        use std::sync::atomic::Ordering::SeqCst;
        let now = self.active.fetch_add(1, SeqCst) + 1;
        self.peak.fetch_max(now, SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let out = fut.await;
        self.active.fetch_sub(1, SeqCst);
        out
    }
}

impl ByteStore for HighWaterStore {
    async fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> Result<cogzilla_tiler::RangeResponse, cogzilla_tiler::IoError> {
        self.track(self.inner.get_range(uri, offset, len)).await
    }

    async fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> Result<Option<cogzilla_tiler::RangeResponse>, cogzilla_tiler::IoError> {
        self.track(self.inner.get_suffix(uri, suffix_len)).await
    }

    async fn get_size(&self, uri: &str) -> Result<Option<u64>, cogzilla_tiler::IoError> {
        self.track(self.inner.get_size(uri)).await
    }

    async fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> Result<bytes::Bytes, cogzilla_tiler::IoError> {
        self.track(self.inner.get_bytes_capped(uri, max_bytes))
            .await
    }
}

impl CogBlockStore for HighWaterStore {}

#[tokio::test]
async fn run_pipe_never_exceeds_concurrency_even_with_deeper_prefetch() {
    let patch = dummy_patch("p");
    let cog = encode_modality_geotiff(&patch, &dummy_modality("image", 1, 4, 4)).unwrap();
    let patches: Vec<_> = (0..16).map(|i| dummy_patch(&format!("p{i}"))).collect();
    for concurrency in [1, 2] {
        let store = HighWaterStore {
            inner: cogzilla_tiler::MemoryByteStore::new(),
            active: Arc::default(),
            peak: Arc::default(),
        };
        let uri = format!("mem://hw-{concurrency}.tif");
        store.inner.insert(&uri, cog.to_vec());
        let cfg = ChipConfig {
            recipe: single_cog_recipe(&uri),
            format: ChipFormat::WebDatasetTar,
            concurrency,
            prefetch: 32,
            ..ChipConfig::default()
        };
        let summary = run_pipe_with_store(store.clone(), &patches, &cfg, Vec::new())
            .await
            .unwrap();
        assert_eq!(summary.patches_emitted, 16);
        let peak = store.peak.load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            (1..=concurrency).contains(&peak),
            "{peak} fetches in flight with --concurrency {concurrency}"
        );
    }
}

#[tokio::test]
async fn patch_ids_that_collide_with_another_patch_outputs_are_rejected() {
    use cogzilla_tiler::MemoryByteStore;

    let mut labelled = single_cog_recipe("mem://missing.tif");
    labelled.labels = Some(serde_json::from_value(json!({"uri": "mem://labels.geojson"})).unwrap());
    // `a` + modality `b.c` and `a.b` + modality `c` both write `a.b.c.*`.
    let mut dotted = single_cog_recipe("mem://missing.tif");
    for name in ["b.c", "c"] {
        let mut m = dotted.modalities[0].clone();
        m.name = name.into();
        dotted.modalities.push(m);
    }
    let cases = [
        (single_cog_recipe("mem://missing.tif"), ["a", "a.image"]),
        (single_cog_recipe("mem://missing.tif"), ["a", "A"]),
        (labelled, ["a", "a.MASK"]),
        (dotted, ["a", "a.b"]),
    ];
    for (recipe, ids) in cases {
        for format in [ChipFormat::WebDatasetTar, ChipFormat::GeoTiffDir] {
            let tmp = TestTempDir::new("pid_collide");
            let cfg = ChipConfig {
                recipe: recipe.clone(),
                format,
                out_dir: tmp.path().to_path_buf(),
                ..ChipConfig::default()
            };
            let patches = ids.map(dummy_patch);
            let err = run_chip_with_store(MemoryByteStore::new(), &patches, &cfg)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("patch_id"), "{ids:?}: {err}");
            assert!(
                sorted_entry_names(tmp.path()).is_empty(),
                "{ids:?} wrote files"
            );
        }
    }
}

#[tokio::test]
async fn bounded_ordered_respects_prefetch_depth_and_concurrency() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    for (lookahead, concurrency, expected_peak) in [(1, 4, 1), (32, 2, 2)] {
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let out: Vec<usize> = bounded_ordered((0..16).collect(), lookahead, concurrency, |i| {
            let (active, peak) = (active.clone(), peak.clone());
            async move {
                let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                active.fetch_sub(1, Ordering::SeqCst);
                i
            }
        })
        .collect()
        .await;
        assert_eq!(out, (0..16).collect::<Vec<_>>());
        assert_eq!(
            peak.load(Ordering::SeqCst),
            expected_peak,
            "prefetch={lookahead} concurrency={concurrency}"
        );
    }
}

fn replacement_fixture(
    dir: &Path,
) -> (
    cogzilla_tiler::MemoryByteStore,
    Vec<ManifestPatch>,
    ChipConfig,
) {
    let patches: Vec<_> = (0..10).map(|i| dummy_patch(&format!("p{i}"))).collect();
    let store = cogzilla_tiler::MemoryByteStore::new();
    let bytes = encode_modality_geotiff(&patches[0], &dummy_modality("image", 1, 4, 4)).unwrap();
    store.insert("mem://tiny.tif", bytes.to_vec());
    let cfg = ChipConfig {
        recipe: single_cog_recipe("mem://tiny.tif"),
        format: ChipFormat::WebDatasetTar,
        out_dir: dir.to_owned(),
        shard_size: 1,
        ..Default::default()
    };
    (store, patches, cfg)
}

fn tar_members(dir: &Path, prefix: &str) -> BTreeMap<String, Vec<u8>> {
    let mut members = BTreeMap::new();
    for name in sorted_entry_names(dir) {
        if name.starts_with(prefix) && name.ends_with(".tar") {
            let bytes = std::fs::read(dir.join(name)).unwrap();
            for (key, data) in parse_tar_entries(&bytes).unwrap() {
                assert!(members.insert(key, data).is_none());
            }
        }
    }
    members
}

#[tokio::test]
async fn ranks_share_directory_and_resume_independently() {
    let tmp = TestTempDir::new("ranks");
    let dir = tmp.path();
    let (store, patches, mut cfg) = replacement_fixture(dir);
    cfg.out_dir = dir.join("baseline");
    run_chip_with_store(store.clone(), &patches, &cfg)
        .await
        .unwrap();
    let expected = tar_members(&cfg.out_dir, "shard-");
    cfg.out_dir = dir.to_owned();
    for resume in [false, true] {
        cfg.resume = resume;
        for rank in 0..2 {
            cfg.shard = Some(format!("{rank}/2"));
            let summary = run_chip_with_store(store.clone(), &patches, &cfg)
                .await
                .unwrap();
            assert_eq!(summary.patches_skipped_resume, if resume { 5 } else { 0 });
            assert!(
                dir.join(format!(".cogzilla-ml-resume.r{rank}of2.json"))
                    .exists()
            );
            assert_eq!(
                tar_members(dir, &format!("shard-r{rank}of2-")).len(),
                expected.len() / 2
            );
        }
    }
    assert_eq!(tar_members(dir, "shard-"), expected);
    let other = tar_members(dir, "shard-r1of2-");
    cfg.resume = false;
    cfg.shard = Some("0/2".into());
    run_chip_with_store(store, &patches[..4], &cfg)
        .await
        .unwrap();
    assert_eq!(tar_members(dir, "shard-r1of2-"), other);
    assert!(!dir.join("shard-r0of2-00002.tar").exists());
}

/// #3491: deleting the fingerprint and resuming adopts shards written under the old
/// configuration, so the mismatch error must not suggest it.
#[tokio::test]
async fn resume_mismatch_error_suggests_only_safe_recoveries() {
    for (old_size, new_size) in [(2, 1), (1, 2)] {
        let tmp = TestTempDir::new("resume_mismatch_advice");
        let dir = tmp.path();
        let (store, patches, mut cfg) = replacement_fixture(dir);
        cfg.shard_size = old_size;
        run_chip_with_store(store.clone(), &patches[..4], &cfg)
            .await
            .unwrap();
        let expected = tar_members(dir, "shard-");

        cfg.shard_size = new_size;
        cfg.resume = true;
        let err = run_chip_with_store(store.clone(), &patches[..4], &cfg)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("shard_size changed"), "{err}");
        assert!(err.contains("fresh --out directory"), "{err}");
        assert!(err.contains("without --resume"), "{err}");
        assert!(!err.contains("remove"), "{err}");
        assert!(!err.contains(RESUME_FINGERPRINT_FILE), "{err}");

        // The suggested rerun leaves every sample exactly once (`tar_members` rejects
        // duplicates), including when it writes fewer shards than before.
        cfg.resume = false;
        run_chip_with_store(store, &patches[..4], &cfg)
            .await
            .unwrap();
        assert_eq!(tar_members(dir, "shard-"), expected);
        assert_eq!(
            sorted_entry_names(dir)
                .iter()
                .filter(|name| name.ends_with(".tar"))
                .count(),
            4usize.div_ceil(new_size)
        );
    }
}

#[tokio::test]
async fn legacy_shards_migrate_only_for_matching_rank() {
    let tmp = TestTempDir::new("legacy_rank");
    let dir = tmp.path();
    let (store, patches, mut cfg) = replacement_fixture(dir);
    cfg.shard = Some("0/2".into());
    let ordered = select_and_order_patches(&patches, cfg.seed, cfg.shuffle, Some("0/2")).unwrap();
    let legacy = dir.join(RESUME_FINGERPRINT_FILE);
    ResumeState::Resumable(build_resume_fingerprint(&ordered, &cfg).unwrap())
        .write(&legacy)
        .unwrap();
    std::fs::write(dir.join("shard-00000.tar"), b"complete").unwrap();
    let marker = dir.join("shard-00001.tar.incomplete.json");
    let state = IncompleteShardState {
        version: 1,
        emitted_patch_ids: vec![],
        skipped_valid_patch_ids: vec![ordered[1].patch_id.clone()],
        failed_patch_ids: vec![],
    };
    std::fs::write(&marker, serde_json::to_vec(&state).unwrap()).unwrap();
    cfg.resume = true;
    cfg.shard = Some("1/2".into());
    run_chip_with_store(store.clone(), &patches, &cfg)
        .await
        .unwrap();
    assert!(legacy.exists());
    cfg.shard = Some("0/2".into());
    let summary = run_chip_with_store(store, &patches, &cfg).await.unwrap();
    // One complete tar and one intentional skip recorded only in the marker.
    assert_eq!(summary.patches_skipped_resume, 2);
    assert!(dir.join(".cogzilla-ml-resume.r0of2.json").exists());
    assert!(!legacy.exists() && !marker.exists() && !dir.join("shard-00000.tar").exists());
    assert_eq!(
        std::fs::read(dir.join("shard-r0of2-00000.tar")).unwrap(),
        b"complete"
    );
}

#[tokio::test]
async fn interrupted_tar_replacement_resumes_and_prunes_tail() {
    let tmp = TestTempDir::new("replace_tar");
    let dir = tmp.path();
    let (store, patches, mut cfg) = replacement_fixture(dir);
    run_chip_with_store(store.clone(), &patches, &cfg)
        .await
        .unwrap();
    for suffix in [".incomplete.json", ".part", ".part.123.4"] {
        std::fs::write(dir.join(format!("shard-00009.tar{suffix}")), []).unwrap();
    }
    let mut bad = patches[..6].to_vec();
    bad[1].epsg = 9999;
    assert!(
        run_chip_with_store(store.clone(), &bad, &cfg)
            .await
            .is_err()
    );
    cfg.resume = true;
    let summary = run_chip_with_store(store.clone(), &patches[..6], &cfg)
        .await
        .unwrap();
    assert_eq!(summary.shards_written, 6);
    assert_eq!(sorted_entry_names(dir).len(), 7);
    let summary = run_chip_with_store(store, &patches[..6], &cfg)
        .await
        .unwrap();
    assert_eq!(summary.patches_skipped_resume, 6);
}

#[tokio::test]
async fn directory_replacement_removes_dropped_and_failed_pairs_only() {
    for format in [ChipFormat::SafeTensorsDir, ChipFormat::GeoTiffDir] {
        let tmp = TestTempDir::new("replace_dir");
        let dir = tmp.path();
        let (store, mut patches, mut cfg) = replacement_fixture(dir);
        cfg.format = format;
        for rank in ["0/2", "1/2"] {
            cfg.shard = Some(rank.into());
            run_chip_with_store(store.clone(), &patches, &cfg)
                .await
                .unwrap();
        }
        std::fs::write(dir.join("notes.json"), b"notes").unwrap();
        patches[0].epsg = 9999;
        cfg.shard = Some("0/2".into());
        cfg.continue_on_error = true;
        let summary = run_chip_with_store(store, &patches[..8], &cfg)
            .await
            .unwrap();
        assert_eq!(summary.patches_failed, 1);
        for ext in ["json", format.as_str()] {
            for i in 0..10 {
                assert_eq!(
                    dir.join(format!("p{i}.{ext}")).exists(),
                    (1..8).contains(&i)
                );
            }
        }
        assert_eq!(std::fs::read(dir.join("notes.json")).unwrap(), b"notes");
        assert!(dir.join(".cogzilla-ml-resume.r1of2.json").exists());
    }
}

#[tokio::test]
async fn directory_replacement_preserves_unrelated_files() {
    for format in [ChipFormat::GeoTiffDir, ChipFormat::SafeTensorsDir] {
        let tmp = TestTempDir::new("unrelated");
        let dir = tmp.path();
        let (store, patches, mut cfg) = replacement_fixture(dir);
        cfg.format = format;
        let unrelated = [
            ("survey.tif", "raster"),
            ("survey.safetensors", "tensor"),
            ("survey.json", r#"{"patch_id":"survey"}"#),
            ("notes.json", "notes"),
        ];
        for (name, bytes) in unrelated {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        for manifest in [&patches[..2], &patches[..1]] {
            run_chip_with_store(store.clone(), manifest, &cfg)
                .await
                .unwrap();
            for (name, bytes) in unrelated {
                assert_eq!(std::fs::read(dir.join(name)).unwrap(), bytes.as_bytes());
            }
        }
    }
}

#[tokio::test]
async fn interrupted_legacy_directory_replacement_regenerates_each_rank() {
    let tmp = TestTempDir::new("legacy_replacing");
    let dir = tmp.path();
    let (store, patches, mut cfg) = replacement_fixture(dir);
    cfg.format = ChipFormat::GeoTiffDir;
    cfg.resume = true;
    ResumeState::Replacing
        .write(&dir.join(RESUME_FINGERPRINT_FILE))
        .unwrap();
    for p in &patches {
        for ext in ["tif", "json"] {
            std::fs::write(dir.join(format!("{}.{ext}", p.patch_id)), b"stale").unwrap();
        }
    }
    for rank in ["0/2", "1/2"] {
        cfg.shard = Some(rank.into());
        let summary = run_chip_with_store(store.clone(), &patches, &cfg)
            .await
            .unwrap();
        assert_eq!(summary.patches_skipped_resume, 0);
        assert_eq!(summary.patches_emitted, 5);
        let resumed = run_chip_with_store(store.clone(), &patches, &cfg)
            .await
            .unwrap();
        assert_eq!(resumed.patches_skipped_resume, 5);
    }
    for p in &patches {
        for ext in ["tif", "json"] {
            assert_ne!(
                std::fs::read(dir.join(format!("{}.{ext}", p.patch_id))).unwrap(),
                b"stale"
            );
        }
    }
}

#[tokio::test]
async fn failed_legacy_patch_cannot_publish_stale_pair() {
    let tmp = TestTempDir::new("legacy_failed");
    let dir = tmp.path();
    let (store, mut patches, mut cfg) = replacement_fixture(dir);
    cfg.format = ChipFormat::GeoTiffDir;
    cfg.shard = Some("0/2".into());
    cfg.resume = true;
    cfg.continue_on_error = true;
    patches[0].epsg = 9999;
    ResumeState::Replacing
        .write(&dir.join(RESUME_FINGERPRINT_FILE))
        .unwrap();
    for name in ["p0.tif", "p0.json"] {
        std::fs::write(dir.join(name), b"stale").unwrap();
    }
    assert!(matches!(
        run_chip_with_store(store, &patches, &cfg).await,
        Err(MlError::InvalidArgument(msg)) if msg.contains("unrecognized outputs")
    ));
    for name in ["p0.tif", "p0.json"] {
        assert_eq!(std::fs::read(dir.join(name)).unwrap(), b"stale");
    }
    let raw = std::fs::read(dir.join(".cogzilla-ml-resume.r0of2.json")).unwrap();
    assert!(matches!(
        serde_json::from_slice(&raw),
        Ok(ResumeState::Replacing)
    ));
}

#[tokio::test]
async fn invalid_min_valid_preserves_existing_outputs() {
    let tmp = TestTempDir::new("invalid-min-valid");
    let dir = tmp.path();
    let (store, patches, mut cfg) = replacement_fixture(dir);
    run_chip_with_store(store.clone(), &patches[..1], &cfg)
        .await
        .unwrap();
    let snapshot = || {
        sorted_entry_names(dir)
            .into_iter()
            .map(|name| (std::fs::read(dir.join(&name)).unwrap(), name))
            .collect::<Vec<_>>()
    };
    let before = snapshot();
    for value in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        cfg.min_valid = value;
        assert!(matches!(
            run_chip_with_store(store.clone(), &patches[1..2], &cfg).await,
            Err(MlError::InvalidArgument(_))
        ));
        assert_eq!(snapshot(), before);
        let mut output = Vec::new();
        assert!(matches!(
            run_pipe_with_store(store.clone(), &patches[..1], &cfg, &mut output).await,
            Err(MlError::InvalidArgument(_))
        ));
        assert!(output.is_empty());
    }
}

#[tokio::test]
async fn directory_resume_rebuilds_missing_secondary_modality() {
    for format in [ChipFormat::SafeTensorsDir, ChipFormat::GeoTiffDir] {
        let tmp = TestTempDir::new("resume-secondary");
        let (store, patches, mut cfg) = replacement_fixture(tmp.path());
        cfg.format = format;
        let mut extra = cfg.recipe.modalities[0].clone();
        extra.name = "extra".into();
        cfg.recipe.modalities.push(extra);
        run_chip_with_store(store.clone(), &patches[..2], &cfg)
            .await
            .unwrap();
        let path = tmp.path().join(format!("p0.extra.{}", format.as_str()));
        std::fs::remove_file(&path).unwrap();
        cfg.resume = true;
        let summary = run_chip_with_store(store, &patches[..2], &cfg)
            .await
            .unwrap();
        assert_eq!(summary.patches_skipped_resume, 1);
        assert_eq!(summary.patches_emitted, 1);
        assert!(path.is_file());
    }
}

#[tokio::test]
async fn chip_geotiff_recipe_nodata_replaces_source_tag() {
    check_chip_masks(SampleType::Int16, Some(9.), Some(7.), &[[9., 7.]]).await;
}

#[tokio::test]
async fn chip_geotiff_partial_band_validity_with_recipe_nodata() {
    // The first two pixels have opposite masks. The last is invalid in both bands.
    check_chip_masks(
        SampleType::Int16,
        None,
        Some(7.),
        &[[7., 1., 7.], [2., 7., 7.]],
    )
    .await;
    // Partial validity also needs a nodata tag when the dataset mask is all valid.
    check_chip_masks(SampleType::Int16, None, Some(7.), &[[7., 1.], [2., 7.]]).await;
}

#[tokio::test]
async fn chip_geotiff_distinct_asset_nodata() {
    let patch = chip_mask_patch(3);
    let grid = patch.to_geobox().unwrap();
    let store = cogzilla_tiler::MemoryByteStore::new();
    let ctx = Arc::new(TilerContext::new(store.clone(), 1 << 20));
    // Each asset's nodata is valid in the other asset.
    for (name, nd) in [("a", 7.), ("b", 9.)] {
        let source = cogzilla_tiff::fixture::GeoTiffBuilder::new(3, 1)
            .nodata(Some(nd))
            .build_typed_f64(SampleType::Int16, 1, &[7., 9., nd]);
        store.insert(format!("mem://{name}.tif"), source);
    }
    let item = json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "pair",
        "bbox": patch.bbox, "properties": {"datetime": "2025-05-10T00:00:00Z"},
        "assets": {"a": {"href": "mem://a.tif"}, "b": {"href": "mem://b.tif"}}
    });
    store.insert("mem://item.json", item.to_string().into_bytes());
    let mut recipe = single_cog_recipe("mem://item.json");
    let spec = &mut recipe.modalities[0];
    spec.kind = ModalityKind::Stac;
    spec.assets = vec!["a".into(), "b".into()];
    for unscale in [false, true] {
        spec.unscale = unscale;
        let m = fetch_modality(ctx.clone(), Arc::default(), None, spec, &grid, &[], None)
            .await
            .unwrap();
        assert_eq!(m.nodata, None);
        assert_eq!(m.valid_mask, [1, 1, 0]);
        let buf = reopen_chip(&patch, &m).await;
        let a = buf.band_f32_slice(0).unwrap();
        let b = buf.band_f32_slice(1).unwrap();
        assert!(a[0].is_nan() && a[1] == 9. && a[2].is_nan());
        assert!(b[0] == 7. && b[1].is_nan() && b[2].is_nan());
    }
}

#[tokio::test]
async fn chip_geotiff_wide_integer_nodata_collisions() {
    let nd = 16_777_216.;
    for kind in [
        SampleType::Int32,
        SampleType::Uint32,
        SampleType::Int64,
        SampleType::Uint64,
    ] {
        check_chip_masks(kind, Some(nd), None, &[[nd + 1., nd]]).await;
        check_chip_masks(kind, Some(nd + 1.), None, &[[nd, nd + 1.]]).await;
    }
    check_chip_masks(SampleType::Int32, Some(nd), None, &[[nd + 1., 1.]]).await;
    // GDAL's Float32 nodata comparison also masks the next representable float.
    check_chip_masks(SampleType::Int32, Some(nd), None, &[[nd + 2., nd]]).await;
    check_chip_masks(
        SampleType::Int32,
        None,
        Some(nd),
        &[[nd, nd + 1., nd], [nd + 1., nd, nd]],
    )
    .await;
}

fn chip_mask_patch(width: u32) -> ManifestPatch {
    ManifestPatch {
        width,
        height: 1,
        epsg: 4326,
        affine: [1., 0., 0., 0., -1., 1.],
        bbox: [0., 0., f64::from(width), 1.],
        ..dummy_patch("p")
    }
}

async fn reopen_chip(patch: &ManifestPatch, m: &EvaluatedModality) -> RasterBuffer {
    let store = cogzilla_tiler::MemoryByteStore::new();
    store.insert(
        "mem://chip.tif",
        encode_modality_geotiff(patch, m).unwrap().to_vec(),
    );
    let ctx = Arc::new(TilerContext::new(store, 1 << 20));
    let reader = CogReader::open(ctx, "mem://chip.tif").await.unwrap();
    // These multiband fixtures have partial validity. A shared mask IFD
    // would override their per-band nodata in GDAL.
    if m.channels > 1 {
        assert!(reader.cog.index.nodata.is_some());
        assert!(reader.cog.index.full_res().mask_ifd.is_none());
    }
    let opts = ReadOpts {
        resample: cogzilla_tiler::ResampleMode::Nearest,
        ..Default::default()
    };
    reader
        .read(&patch.to_geobox().unwrap(), &opts)
        .await
        .unwrap()
}

async fn check_chip_masks<const W: usize>(
    kind: SampleType,
    source_nodata: Option<f64>,
    recipe_nodata: Option<f64>,
    bands: &[[f64; W]],
) {
    let patch = chip_mask_patch(W as u32);
    let grid = patch.to_geobox().unwrap();
    let source = cogzilla_tiff::fixture::GeoTiffBuilder::new(patch.width, 1)
        .nodata(source_nodata)
        .build_typed_f64(kind, bands.len(), bands.as_flattened());
    let store = cogzilla_tiler::MemoryByteStore::new();
    store.insert("mem://source.tif", source);
    let ctx = Arc::new(TilerContext::new(store, 1 << 20));
    let mut recipe = single_cog_recipe("mem://source.tif");
    let spec = &mut recipe.modalities[0];
    spec.nodata = recipe_nodata;
    let nd = recipe_nodata.or(source_nodata).unwrap();
    let valid: [u8; W] = std::array::from_fn(|i| u8::from(bands.iter().any(|b| b[i] != nd)));
    for unscale in [false, true] {
        spec.unscale = unscale;
        let m = fetch_modality(ctx.clone(), Arc::default(), None, spec, &grid, &[], None)
            .await
            .unwrap();
        assert_eq!(m.valid_mask, valid, "{kind:?} unscale={unscale}");
        assert_eq!(m.nodata, (!unscale).then_some(nd));
        let buf = reopen_chip(&patch, &m).await;
        // Only the packed Int16 fixtures have a safe numeric sentinel.
        let numeric_tag = buf.band_meta()[0].nodata.filter(|v| v.is_finite());
        assert_eq!(
            numeric_tag,
            (kind == SampleType::Int16 && !unscale).then_some(nd)
        );
        for (i, &expected) in valid.iter().enumerate() {
            let actual = buf.mask().as_alpha_slice().is_none_or(|a| a[i] != 0);
            assert_eq!(
                u8::from(actual),
                expected,
                "{kind:?} unscale={unscale} pixel {i}"
            );
        }
        for (c, band) in bands.iter().enumerate() {
            for (&actual, &raw) in buf.band_f32_slice(c).unwrap().iter().zip(band) {
                if raw == nd {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual, raw as f32, "{kind:?} unscale={unscale} band {c}");
                }
            }
        }
    }
}

#[tokio::test]
async fn unscaled_chip_preserves_valid_zero_and_masks_packed_nodata() {
    use cogzilla_tiff::fixture::GeoTiffBuilder;

    let patch = ManifestPatch {
        width: 2,
        height: 1,
        epsg: 4326,
        affine: [0.125, 0., 1., 0., -0.125, 3.],
        bbox: [1., 2.875, 1.25, 3.],
        ..dummy_patch("p")
    };
    let grid = patch.to_geobox().unwrap();
    for (offset, expected) in [(-1, 0.), (0, 1.)] {
        let store = cogzilla_tiler::MemoryByteStore::new();
        let ctx = Arc::new(TilerContext::new(store.clone(), 1 << 20));
        let source = GeoTiffBuilder::new(2, 1)
            .epsg(4326)
            .bounds(patch.bbox)
            .nodata(Some(0.))
            .gdal_metadata(format!(
                r#"<GDALMetadata>
                <Item name="SCALE" sample="0" role="scale">1.0</Item>
                <Item name="OFFSET" sample="0" role="offset">{offset}.0</Item>
                </GDALMetadata>"#
            ))
            .build_raw_ifd(1, 8, 1, &[1, 0]);
        store.insert("mem://packed.tif", source);
        let mut recipe = single_cog_recipe("mem://packed.tif");
        let spec = &mut recipe.modalities[0];
        spec.unscale = true;
        let m = fetch_modality(ctx.clone(), Arc::default(), None, spec, &grid, &[], None)
            .await
            .unwrap();
        assert_eq!(m.valid_mask, [1, 0]);
        assert_eq!(m.data_f32[0], expected);
        assert!(m.data_f32[1].is_nan());
        store.insert(
            "mem://chip.tif",
            encode_modality_geotiff(&patch, &m).unwrap().to_vec(),
        );
        let reader = CogReader::open(ctx, "mem://chip.tif").await.unwrap();
        assert_ne!(reader.cog.index.nodata, Some(0.));
        assert!(reader.cog.index.full_res().mask_ifd.is_some());
        assert_eq!(m.nodata, None);
        let buf = reader
            .read(
                &grid,
                &build_modality_read_opts(spec, true, true, || {
                    cogzilla_tiler::output::DefaultBands::of(reader.cog.index.full_res())
                })
                .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(buf.band_to_f32(0).unwrap()[0], expected);
        assert!(matches!(buf.mask(), RasterMask::AlphaU8(v) if v[0] != 0 && v[1] == 0));
    }
}
