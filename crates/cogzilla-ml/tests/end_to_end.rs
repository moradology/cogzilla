//! Comprehensive end-to-end integration tests for `cogzilla-ml`:
//! - `inspect` (COG, GeoParquet v1.1, STAC Item)
//! - `sample -> chip -> stats -> stitch` full loop over synthetic multi-COG + DEM + GeoParquet labels
//! - `chip --resume` (WebDataset `.tar` shards & `.safetensors` dir)
//! - `pipe --shard 0/2` & `1/2` disjointness & tar stream integrity
//! - `stitch` Hann linear ramp reconstruction (`< 1e-6`), `center-crop` exact classes,
//!   tiled COG output, and vectorized GeoParquet v1.1 & `.geojsonl` outputs.

use std::collections::HashSet;
use std::sync::Arc;

use cogzilla_catalog::parquet_fixture::writer::{
    GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_bbox_polygon,
    write_geoparquet,
};
use cogzilla_ml::chip::{
    ChipConfig, ChipFormat, INCOMPLETE_SHARD_SUFFIX, RESUME_FINGERPRINT_FILE, evaluate_patch,
    parse_speckle_algo, run_chip_with_store, run_pipe_with_store,
};
use cogzilla_ml::inspect::{InspectOptions, inspect_uri_with_store};
use cogzilla_ml::manifest::{ManifestPatch, load_manifest};
use cogzilla_ml::recipe::{DatasetRecipe, ModalityKind, ModalitySpec, parse_simple_toml_recipe};
use cogzilla_ml::sample::{SampleConfig, sample_patches_with_store};
use cogzilla_ml::stats::{StatsConfig, run_stats_with_store};
use cogzilla_ml::stitch::{
    BlendMode, StitchConfig, StitchOutputFormat, StitchPatch, load_stitch_patches, stitch_patches,
};
use cogzilla_ml::tensor::{
    SafeTensorDtype, decode_safetensors, f32_slice_to_le_bytes, parse_tar_entries,
};
use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_tiler::{
    CogReader, CrsModel, DatasetReader, MemoryByteStore, SampleType, SpeckleAlgorithm,
    TilerContext, ZarrCaches, get_algorithm_json,
};
use parqour::ParquetFile;
use parqour::geoparquet::parse_geo_metadata;

/// Build a synthetic 2-band F32 tiled COG in EPSG:32610 (San Francisco UTM 10N, 64x64 @ 10m).
fn build_synthetic_utm_cog(width: u32, height: u32, origin_x: f64, origin_y: f64) -> Vec<u8> {
    let pixels = (width as usize) * (height as usize);
    let mut chw = vec![0.0f32; 2 * pixels];
    for y in 0..height as usize {
        for x in 0..width as usize {
            let idx = y * (width as usize) + x;
            // Band 1: smooth ramp 100.0 + x + 2*y
            chw[idx] = 100.0 + (x as f32) + 2.0 * (y as f32);
            // Band 2: constant 42.0 for exact analytical mean=42.0, std=0.0
            chw[pixels + idx] = 42.0;
        }
    }
    let raw = f32_slice_to_le_bytes(&chw);
    let bbox = [
        origin_x,
        origin_y - f64::from(height) * 10.0,
        origin_x + f64::from(width) * 10.0,
        origin_y,
    ];
    let opts = GeoTiffWriteOptions {
        compression: cogzilla_tiler::Compression::Deflate,
        tile_size: Some(32),
        overviews: true,
        ..Default::default()
    };
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        cogzilla_tiff::geotiff::GeoTiffGridSpec {
            width,
            height,
            bbox,
            epsg: 32610,
            return_mask: false,
            options: opts,
        },
    )
    .to_vec()
}

/// Build a synthetic 1-band DEM COG aligned over the same footprint.
fn build_synthetic_dem_cog(width: u32, height: u32, origin_x: f64, origin_y: f64) -> Vec<u8> {
    let pixels = (width as usize) * (height as usize);
    let mut vals = vec![0.0f32; pixels];
    for y in 0..height as usize {
        for x in 0..width as usize {
            vals[y * (width as usize) + x] = 500.0 + 0.5 * (x as f32) + 0.25 * (y as f32);
        }
    }
    let raw = f32_slice_to_le_bytes(&vals);
    let bbox = [
        origin_x,
        origin_y - f64::from(height) * 10.0,
        origin_x + f64::from(width) * 10.0,
        origin_y,
    ];
    let opts = GeoTiffWriteOptions {
        compression: cogzilla_tiler::Compression::Deflate,
        tile_size: Some(32),
        overviews: false,
        ..Default::default()
    };
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        cogzilla_tiff::geotiff::GeoTiffGridSpec {
            width,
            height,
            bbox,
            epsg: 32610,
            return_mask: false,
            options: opts,
        },
    )
    .to_vec()
}

/// Build a GeoParquet v1.1 building-footprint label dataset in WGS84 covering the center of the COG.
fn build_synthetic_labels_geoparquet(origin_x: f64, origin_y: f64) -> Vec<u8> {
    let crs = CrsModel::from_epsg(32610).unwrap();
    let (lon0, lat0) = crs.to_lonlat_deg_raw(origin_x + 80.0, origin_y - 560.0);
    let (lon1, lat1) = crs.to_lonlat_deg_raw(origin_x + 560.0, origin_y - 80.0);
    let bb = [
        lon0.min(lon1),
        lat0.min(lat1),
        lon0.max(lon1),
        lat0.max(lat1),
    ];
    let wkb = encode_wkb_bbox_polygon(bb);
    let cols = vec![
        WriteColumn::required("class_id", WriteColumnData::Int32(vec![Some(1)])),
        WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb])),
        WriteColumn::required("geometry", WriteColumnData::Binary(vec![Some(wkb)])),
    ];
    let geo = GeoParquetSpec::default()
        .with_geometry_types(["Polygon"])
        .with_bbox(bb);
    write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap()
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("cogzilla_ml_test_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn inspect_cog_geoparquet_and_stac_item() {
    let origin_x = 550_000.0;
    let origin_y = 4_180_000.0;
    let cog_bytes = build_synthetic_utm_cog(64, 64, origin_x, origin_y);
    let pq_bytes = build_synthetic_labels_geoparquet(origin_x, origin_y);
    let stac_bytes = serde_json::to_vec(&serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "S2A_TEST_ITEM",
        "collection": "sentinel-2-l2a",
        "bbox": [-122.45, 37.75, -122.40, 37.80],
        "properties": { "datetime": "2025-05-10T18:00:00Z" },
        "assets": {
            "visual": { "href": "mem://scene.tif" },
            "dem": { "href": "mem://dem.tif" }
        }
    }))
    .unwrap();

    let store = MemoryByteStore::new();
    store.insert("mem://scene.tif", cog_bytes);
    store.insert("mem://labels.parquet", pq_bytes);
    store.insert("mem://item.json", stac_bytes);

    let cog_info =
        inspect_uri_with_store(store.clone(), "mem://scene.tif", &InspectOptions::default())
            .await
            .unwrap();
    assert_eq!(cog_info["kind"], "cog");
    assert_eq!(cog_info["width"], 64);
    assert_eq!(cog_info["height"], 64);
    assert_eq!(cog_info["bands"], 2);
    assert_eq!(cog_info["dtype"], "float32");
    assert_eq!(cog_info["crs"]["epsg"], 32610);
    assert_eq!(cog_info["is_cog_tiled"], true);

    let pq_info = inspect_uri_with_store(
        store.clone(),
        "mem://labels.parquet",
        &InspectOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(pq_info["kind"], "geoparquet");
    assert_eq!(pq_info["num_rows"], 1);
    assert_eq!(pq_info["row_group_count"], 1);
    assert_eq!(pq_info["geo"]["version"], "1.1.0");
    assert!(pq_info["spatial_bounds"].is_array());

    let stac_info = inspect_uri_with_store(store, "mem://item.json", &InspectOptions::default())
        .await
        .unwrap();
    assert_eq!(stac_info["kind"], "stac_item");
    assert_eq!(stac_info["id"], "S2A_TEST_ITEM");
}

#[tokio::test]
async fn sample_chip_exact_utm_windows_3017() {
    let store = MemoryByteStore::new();
    let cfg = SampleConfig {
        catalog: "mem://utm.tif".into(),
        patch_size: 4,
        stride: 4,
        resolution: 30.0,
        crs: "EPSG:32633".into(),
        ..Default::default()
    };
    let pixels: Vec<f32> = (0..48 * 48).map(|i| (i % 251) as f32).collect();
    let cog = write_geotiff_typed_f32_chw_with_options(
        &f32_slice_to_le_bytes(&pixels),
        SampleType::Uint8,
        None,
        None,
        |v| v,
        cogzilla_tiff::geotiff::GeoTiffGridSpec {
            width: 48,
            height: 48,
            bbox: [339_690.0, 7_531_620.0, 341_130.0, 7_533_060.0],
            epsg: 32633,
            return_mask: false,
            options: GeoTiffWriteOptions {
                tile_size: Some(16),
                ..Default::default()
            },
        },
    );
    store.insert(&cfg.catalog, cog.to_vec());
    let patches = sample_patches_with_store(store.clone(), &cfg)
        .await
        .unwrap();
    assert_eq!(patches.len(), 144);

    let chip = ChipConfig {
        recipe: parse_simple_toml_recipe(
            r#"[[modalities]]
            name = "image"
            uri = "mem://utm.tif"
            resample = "nearest""#,
        )
        .unwrap(),
        format: ChipFormat::SafeTensorsDir,
        out_dir: temp_dir("utm_3017"),
        ..Default::default()
    };
    let summary = run_chip_with_store(store.clone(), &patches, &chip)
        .await
        .unwrap();
    assert_eq!(summary.patches_emitted, 144);
    assert_eq!(summary.patches_failed, 0);

    // Rasterio Window(col, row, 4, 4) on the source grid, independent of Morton order.
    let mut windows = HashSet::new();
    for patch in patches {
        let [a, b, x, d, e, y] = patch.affine;
        assert_eq!([a, b, d, e], [30.0, 0.0, 0.0, -30.0]);
        assert_eq!((patch.epsg, patch.width, patch.height), (32633, 4, 4));
        assert_eq!(patch.scene_ids, [cfg.catalog.as_str()]);
        let col = (x - 339_690.0) / 30.0;
        let row = (7_533_060.0 - y) / 30.0;
        for offset in [col, row] {
            assert!((0.0..48.0).contains(&offset) && offset % 4.0 == 0.0);
        }
        let (col, row) = (col as usize, row as usize);
        assert!(windows.insert((col, row)));
        let path = chip.out_dir.join(format!("{}.safetensors", patch.patch_id));
        let bytes = std::fs::read(path).unwrap();
        let tensors = decode_safetensors(&bytes).unwrap().tensors;
        assert_eq!(tensors["valid_mask"].2, &[1; 16]);
        let expected: Vec<_> = (row..row + 4)
            .flat_map(|r| &pixels[r * 48 + col..r * 48 + col + 4])
            .copied()
            .collect();
        assert_eq!(tensors["data"].2, f32_slice_to_le_bytes(&expected));
    }
    std::fs::remove_dir_all(chip.out_dir).unwrap();

    // Rasterio transform_bounds gives a snapped origin of (339330, 7533330).
    // The two edge columns only touch the scene. The first and last rows
    // overlap it by three pixels and one pixel respectively.
    let expanded = SampleConfig {
        bbox: Some([11.18, 67.85, 11.23, 67.87]),
        ..cfg.clone()
    };
    let partial = sample_patches_with_store(store.clone(), &expanded)
        .await
        .unwrap();
    assert_eq!(partial.len(), 12 * 13);
    for patch in partial {
        let [left, bottom, right, top] = patch.native_bounds();
        assert!(left >= 339_690.0 && right <= 341_130.0);
        assert!(bottom < 7_533_060.0 && top > 7_531_620.0);
        assert_eq!((7_533_330.0 - top) % 120.0, 0.0);
    }

    // Rasterio transform_bounds(32633, 32634, *src.bounds) snaps to
    // (88650, 7560870). Transforming the 120 m windows back to 32633
    // gives these inclusive column ranges with positive source overlap.
    let projected = SampleConfig {
        crs: "EPSG:32634".into(),
        ..cfg
    };
    let patches = sample_patches_with_store(store, &projected).await.unwrap();
    assert_eq!(patches.len(), 172);
    for row in 0..14 {
        let cols = match row {
            0 => 1..=9,
            1 => 1..=13,
            2 | 3 => 0..=13,
            13 => 8..=12,
            _ => 0..=12,
        };
        for col in cols {
            let x = 88_650.0 + f64::from(col * 120);
            let y = 7_560_870.0 - f64::from(row * 120);
            assert!(patches.iter().any(|p| p.affine[2] == x && p.affine[5] == y));
        }
    }
}

#[tokio::test]
async fn end_to_end_sample_chip_pipe_stats_stitch_and_resume() {
    let work = temp_dir("e2e");
    let origin_x = 550_000.0;
    let origin_y = 4_180_000.0;

    let store = MemoryByteStore::new();
    store.insert(
        "mem://rgb.tif",
        build_synthetic_utm_cog(64, 64, origin_x, origin_y),
    );
    store.insert(
        "mem://dem.tif",
        build_synthetic_dem_cog(64, 64, origin_x, origin_y),
    );
    store.insert(
        "mem://buildings.parquet",
        build_synthetic_labels_geoparquet(origin_x, origin_y),
    );

    // 1. SAMPLE (determinism + GeoParquet v1.1 manifest round-trip)
    let manifest_path = work.join("manifest.parquet");
    let sample_cfg = SampleConfig {
        catalog: "mem://rgb.tif".into(),
        patch_size: 32,
        resolution: 10.0,
        stride: 16,
        crs: "auto-utm".into(),
        seed: 42,
        out: Some(manifest_path.clone()),
        ..Default::default()
    };
    let patches_run1 = sample_patches_with_store(store.clone(), &sample_cfg)
        .await
        .unwrap();
    let patches_run2 = sample_patches_with_store(store.clone(), &sample_cfg)
        .await
        .unwrap();
    assert!(!patches_run1.is_empty());
    assert_eq!(
        patches_run1, patches_run2,
        "--seed 42 sampling must be deterministic"
    );
    assert_eq!(patches_run1[0].epsg, 32610);

    // Verify GeoParquet v1.1 manifest via parqour reader
    let manifest_bytes = std::fs::read(&manifest_path).unwrap();
    let manifest_pq = ParquetFile::from_slice(&manifest_bytes).unwrap();
    assert_eq!(manifest_pq.num_rows() as usize, patches_run1.len());
    let geo_meta = parse_geo_metadata(manifest_pq.metadata()).unwrap().unwrap();
    assert_eq!(geo_meta.version(), Some("1.1.0"));

    let reloaded_patches = load_manifest(&manifest_path).unwrap();
    assert_eq!(reloaded_patches.len(), patches_run1.len());
    assert_eq!(reloaded_patches[0].patch_id, patches_run1[0].patch_id);

    // 2. Declarative TOML recipe parsing
    let recipe_toml = r#"
        [[modalities]]
        name = "image"
        kind = "cog"
        uri = "mem://rgb.tif"
        resample = "bilinear"

        [[modalities]]
        name = "dem"
        kind = "cog"
        uri = "mem://dem.tif"
        resample = "bilinear"

        [labels]
        uri = "mem://buildings.parquet"
        mode = "class_id"
        attribute = "class_id"
        background = 0
    "#;
    let recipe: DatasetRecipe = parse_simple_toml_recipe(recipe_toml).unwrap();
    assert_eq!(recipe.modalities.len(), 2);
    assert!(recipe.labels.is_some());

    // 3. CHIP to WebDataset .tar + SafeTensors 64-byte alignment + burned mask + --resume
    let tar_dir = work.join("chips_tar");
    let chip_cfg = ChipConfig {
        recipe: recipe.clone(),
        format: ChipFormat::WebDatasetTar,
        out_dir: tar_dir.clone(),
        shard_size: 2,
        min_valid: 0.5,
        seed: 42,
        shuffle: false,
        shard: None,
        resume: true,
        continue_on_error: false,
        concurrency: 4,
        prefetch: 8,
    };
    let summary1 = run_chip_with_store(store.clone(), &reloaded_patches, &chip_cfg)
        .await
        .unwrap();
    assert!(summary1.patches_emitted > 0);
    assert!(summary1.shards_written > 0);

    // Inspect first written tar shard: verify 64-byte aligned SafeTensors + burned label mask
    let mut tar_files: Vec<_> = std::fs::read_dir(&tar_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("tar"))
        .collect();
    tar_files.sort();
    assert!(
        !tar_files.is_empty(),
        "expected at least one written .tar shard"
    );
    let shard0 = std::fs::read(&tar_files[0]).unwrap();
    assert!(shard0.len() >= 1024);
    assert!(shard0[shard0.len() - 1024..].iter().all(|&b| b == 0));
    let tar_entries = parse_tar_entries(&shard0).unwrap();
    let img_entry = tar_entries
        .iter()
        .find(|(n, _)| n.ends_with(".image.safetensors"))
        .expect("image safetensors entry");
    let hdr_len = u64::from_le_bytes(img_entry.1[0..8].try_into().unwrap()) as usize;
    assert_eq!(
        (8 + hdr_len) % 64,
        0,
        "SafeTensors payload must be 64-byte aligned"
    );
    let dec_img = decode_safetensors(&img_entry.1).unwrap();
    assert_eq!(dec_img.tensors["data"].0, SafeTensorDtype::F32);
    assert_eq!(dec_img.tensors["data"].1, vec![2, 32, 32]);

    let mask_entry = tar_entries
        .iter()
        .find(|(n, _)| n.ends_with(".mask.safetensors"))
        .expect("burned mask safetensors entry");
    let dec_mask = decode_safetensors(&mask_entry.1).unwrap();
    assert_eq!(dec_mask.tensors["label"].0, SafeTensorDtype::I32);
    assert_eq!(dec_mask.tensors["label"].1, vec![32, 32]);

    // Resume run must skip all already-completed shards and emit 0 new patches
    let summary_resume = run_chip_with_store(store.clone(), &reloaded_patches, &chip_cfg)
        .await
        .unwrap();
    assert_eq!(summary_resume.patches_emitted, 0);
    assert!(summary_resume.patches_skipped_resume >= summary1.patches_emitted);

    // Also verify SafeTensors directory mode + atomic --resume
    let st_dir = work.join("chips_st");
    let st_cfg = ChipConfig {
        format: ChipFormat::SafeTensorsDir,
        out_dir: st_dir.clone(),
        ..chip_cfg.clone()
    };
    let st_sum1 = run_chip_with_store(store.clone(), &reloaded_patches, &st_cfg)
        .await
        .unwrap();
    assert_eq!(st_sum1.patches_emitted, summary1.patches_emitted);
    let st_sum2 = run_chip_with_store(store.clone(), &reloaded_patches, &st_cfg)
        .await
        .unwrap();
    assert_eq!(st_sum2.patches_emitted, 0);
    assert_eq!(st_sum2.patches_skipped_resume, st_sum1.patches_emitted);

    // 4. PIPE with --shard 0/2 and 1/2: verify disjointness & completeness
    let mut pipe0_buf = Vec::new();
    let mut pipe1_buf = Vec::new();
    let pipe0_cfg = ChipConfig {
        recipe: DatasetRecipe {
            version: Some(1),
            modalities: vec![ModalitySpec {
                name: "image".into(),
                kind: ModalityKind::Cog,
                uri: "mem://rgb.tif".into(),
                bands: vec![],
                assets: vec![],
                variable: None,
                expression: None,
                sar_filter: None,
                resample: "bilinear".into(),
                nodata: None,
                unscale: false,
            }],
            labels: None,
        },
        shard: Some("0/2".into()),
        min_valid: 0.0,
        ..Default::default()
    };
    let mut pipe1_cfg = pipe0_cfg.clone();
    pipe1_cfg.shard = Some("1/2".into());

    run_pipe_with_store(store.clone(), &reloaded_patches, &pipe0_cfg, &mut pipe0_buf)
        .await
        .unwrap();
    run_pipe_with_store(store.clone(), &reloaded_patches, &pipe1_cfg, &mut pipe1_buf)
        .await
        .unwrap();

    let e0 = parse_tar_entries(&pipe0_buf).unwrap();
    let e1 = parse_tar_entries(&pipe1_buf).unwrap();
    let ids0: HashSet<String> = e0
        .iter()
        .filter_map(|(n, _)| n.strip_suffix(".json").map(str::to_string))
        .collect();
    let ids1: HashSet<String> = e1
        .iter()
        .filter_map(|(n, _)| n.strip_suffix(".json").map(str::to_string))
        .collect();
    assert!(
        ids0.is_disjoint(&ids1),
        "shards 0/2 and 1/2 must be disjoint"
    );
    assert_eq!(ids0.len() + ids1.len(), reloaded_patches.len());

    // 5. STATS: verify Welford mean/std on constant band 2 (42.0) and label class weights
    let stats_path = work.join("stats.json");
    let stats_report = run_stats_with_store(
        store.clone(),
        &reloaded_patches,
        &StatsConfig {
            recipe: recipe.clone(),
            max_patches: None,
            seed: 42,
            concurrency: 4,
            out: Some(stats_path.clone()),
        },
    )
    .await
    .unwrap();
    assert_eq!(stats_report.patches_sampled, reloaded_patches.len());
    let img_bands = &stats_report.modalities["image"];
    assert_eq!(img_bands.len(), 2);
    assert!((img_bands[1].mean - 42.0).abs() < 1e-4);
    assert!(img_bands[1].std < 1e-4);
    let lbl_stats = stats_report.labels.as_ref().expect("label stats");
    assert!(lbl_stats.total_pixels > 0);
    assert!(lbl_stats.class_counts.contains_key(&1));
    assert!(stats_path.exists());

    // 6. STITCH from WebDataset tar -> tiled COG + vectorized GeoParquet v1.1 & .geojsonl
    let loaded_for_stitch = load_stitch_patches(&tar_dir, Some("data"), Some("image")).unwrap();
    assert!(!loaded_for_stitch.is_empty());

    let stitched_cog_path = work.join("stitched.tif");
    let cog_sum = stitch_patches(
        &loaded_for_stitch,
        &StitchConfig {
            blend: BlendMode::Hann,
            format: StitchOutputFormat::Cog,
            tile_size: 32,
            out: stitched_cog_path.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(cog_sum.epsg, 32610);
    assert_eq!(cog_sum.channels, 2);

    // Re-open stitched COG via CogReader to verify valid tiled COG output!
    let stitched_store = MemoryByteStore::new();
    stitched_store.insert(
        "mem://stitched.tif",
        std::fs::read(&stitched_cog_path).unwrap(),
    );
    let ctx = Arc::new(TilerContext::new(stitched_store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://stitched.tif").await.unwrap();
    let info = reader.info();
    assert_eq!(info.width, cog_sum.width);
    assert_eq!(info.height, cog_sum.height);
    assert_eq!(info.band_count, 2);

    // Discrete class stitch -> GeoParquet v1.1 & .geojsonl
    let cls_patches = vec![StitchPatch {
        patch_id: "cls0".into(),
        epsg: 32610,
        affine: [10.0, 0.0, origin_x, 0.0, -10.0, origin_y],
        width: 16,
        height: 16,
        channels: 1,
        data: (0..256)
            .map(|i| {
                if (i % 16) >= 4 && (i % 16) < 12 && (i / 16) >= 4 && (i / 16) < 12 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect(),
        exact_i64: None,
        valid_mask: None,
    }];

    let vec_pq_path = work.join("polygons.parquet");
    let pq_sum = stitch_patches(
        &cls_patches,
        &StitchConfig {
            blend: BlendMode::CenterCrop,
            format: StitchOutputFormat::GeoParquet,
            ignore_class: Some(0),
            out: vec_pq_path.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(pq_sum.features_emitted, 1);
    let vec_pq_bytes = std::fs::read(&vec_pq_path).unwrap();
    let vec_pq = ParquetFile::from_slice(&vec_pq_bytes).unwrap();
    assert_eq!(vec_pq.num_rows(), 1);
    assert_eq!(
        parse_geo_metadata(vec_pq.metadata())
            .unwrap()
            .unwrap()
            .version(),
        Some("1.1.0")
    );

    let vec_geojsonl_path = work.join("polygons.geojsonl");
    let gjl_sum = stitch_patches(
        &cls_patches,
        &StitchConfig {
            blend: BlendMode::CenterCrop,
            format: StitchOutputFormat::GeoJsonSeq,
            ignore_class: Some(0),
            out: vec_geojsonl_path.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(gjl_sum.features_emitted, 1);
    let gjl_text = std::fs::read_to_string(&vec_geojsonl_path).unwrap();
    let lines: Vec<&str> = gjl_text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1);
    let feat: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(feat["type"], "Feature");
    assert_eq!(feat["properties"]["class_id"], 1);

    let _ = std::fs::remove_dir_all(&work);
}

fn build_const_geo_cog(bounds: [f64; 4], width: u32, height: u32, val: f32) -> Vec<u8> {
    let vals = vec![val; (width as usize) * (height as usize)];
    let raw = f32_slice_to_le_bytes(&vals);
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        cogzilla_tiff::geotiff::GeoTiffGridSpec {
            width,
            height,
            bbox: bounds,
            epsg: 4326,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec()
}

#[tokio::test]
async fn stac_recipe_routes_through_stac_reader() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert("mem://s2/b08.tif", build_const_geo_cog(bounds, 16, 16, 0.6));
    store.insert("mem://s2/b04.tif", build_const_geo_cog(bounds, 16, 16, 0.2));
    let item = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "demo-s2",
        "bbox": bounds,
        "properties": { "datetime": "2025-05-10T00:00:00Z" },
        "assets": {
            "B08": { "href": "mem://s2/b08.tif", "type": "image/tiff; application=geotiff" },
            "B04": { "href": "mem://s2/b04.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    store.insert("mem://s2/item.json", item.to_string().into_bytes());

    let patch = ManifestPatch {
        patch_id: "stac_patch_0".into(),
        epsg: 4326,
        affine: [1.0 / 8.0, 0.0, -10.0, 0.0, -1.0 / 8.0, 41.0],
        width: 8,
        height: 8,
        bbox: bounds,
        scene_ids: vec!["mem://s2/item.json".into()],
        timestamp: None,
    };

    let recipe = DatasetRecipe {
        version: Some(1),
        modalities: vec![
            ModalitySpec {
                name: "s2_stack".into(),
                kind: ModalityKind::Stac,
                uri: "mem://s2/item.json".into(),
                bands: vec![],
                assets: vec!["B08".into(), "B04".into()],
                variable: None,
                expression: None,
                sar_filter: None,
                resample: "nearest".into(),
                nodata: None,
                unscale: false,
            },
            ModalitySpec {
                name: "s2_ndvi".into(),
                kind: ModalityKind::Stac,
                uri: String::new(),
                bands: vec![],
                assets: vec!["B08".into(), "B04".into()],
                variable: None,
                expression: Some("(B08 - B04) / (B08 + B04)".into()),
                sar_filter: None,
                resample: "nearest".into(),
                nodata: None,
                unscale: false,
            },
        ],
        labels: None,
    };

    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let zc = Arc::new(ZarrCaches::default());
    let ep = evaluate_patch(ctx, zc, &patch, &recipe, None, 0.0)
        .await
        .unwrap()
        .expect("patch should be evaluated");

    let stack = &ep.modalities[0];
    assert_eq!(stack.channels, 2);
    assert!((stack.data_f32[0] - 0.6).abs() < 1e-5);
    assert!((stack.data_f32[64] - 0.2).abs() < 1e-5);

    let ndvi = &ep.modalities[1];
    assert_eq!(ndvi.channels, 1);
    assert!((ndvi.data_f32[0] - 0.5).abs() < 1e-5);
    assert!(ndvi.valid_mask.iter().all(|&v| v == 1));
}

#[tokio::test]
async fn chip_distinguishes_mosaic_misses_from_failed_reads_3017() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 4.0, 4.0];
    store.insert("mem://hit.tif", build_const_geo_cog(bbox, 4, 4, 7.0));
    store.insert(
        "mem://miss.tif",
        build_const_geo_cog([8.0, 0.0, 12.0, 4.0], 4, 4, 9.0),
    );
    let mut patch = ManifestPatch {
        patch_id: "mixed".into(),
        epsg: 4326,
        affine: [1.0, 0.0, 0.0, 0.0, -1.0, 4.0],
        width: 4,
        height: 4,
        bbox,
        scene_ids: vec!["mem://miss.tif".into(), "mem://hit.tif".into()],
        timestamp: None,
    };
    let mut cfg = ChipConfig {
        recipe: parse_simple_toml_recipe(
            r#"[[modalities]]
            name = "image"
            kind = "mosaic"
            uri = ""
            resample = "nearest""#,
        )
        .unwrap(),
        ..Default::default()
    };
    let ctx = Arc::new(TilerContext::new(store.clone(), 1024 * 1024));
    let zc = Arc::new(ZarrCaches::default());
    let hit = evaluate_patch(ctx.clone(), zc.clone(), &patch, &cfg.recipe, None, 1.0)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(hit.modalities[0].data_f32, [7.0; 16]);

    patch.scene_ids.pop();
    let empty = evaluate_patch(ctx, zc, &patch, &cfg.recipe, None, 0.0)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(empty.modalities[0].valid_mask, [0; 16]);
    cfg.min_valid = 0.01;
    let patches = [patch];
    let summary = run_pipe_with_store(store.clone(), &patches, &cfg, std::io::sink())
        .await
        .unwrap();
    assert_eq!(summary.patches_skipped_valid, 1);
    assert_eq!(summary.patches_failed, 0);

    // A required COG outside the patch and a missing file are still failures.
    cfg.recipe.modalities[0].kind = ModalityKind::Cog;
    for uri in ["mem://miss.tif", "mem://missing.tif"] {
        cfg.recipe.modalities[0].uri = uri.into();
        cfg.continue_on_error = false;
        assert!(
            run_pipe_with_store(store.clone(), &patches, &cfg, std::io::sink())
                .await
                .is_err()
        );
        cfg.continue_on_error = true;
        let summary = run_pipe_with_store(store.clone(), &patches, &cfg, std::io::sink())
            .await
            .unwrap();
        assert_eq!(summary.patches_failed, 1);
        assert_eq!(summary.patches_skipped_valid, 0);
    }
}

#[tokio::test]
async fn mosaic_recipe_composites_multiple_scenes_via_mosaic_reader() {
    let left_bounds = [-10.0, 40.0, -9.5, 41.0];
    let right_bounds = [-9.5, 40.0, -9.0, 41.0];
    let full_bounds = [-10.0, 40.0, -9.0, 41.0];

    let store = MemoryByteStore::new();
    store.insert(
        "mem://m/left.tif",
        build_const_geo_cog(left_bounds, 8, 8, 10.0),
    );
    store.insert(
        "mem://m/right.tif",
        build_const_geo_cog(right_bounds, 8, 8, 30.0),
    );

    let catalog_json = serde_json::json!([
        { "url": "mem://m/left.tif", "bbox": left_bounds },
        { "url": "mem://m/right.tif", "bbox": right_bounds }
    ]);
    store.insert(
        "mem://m/catalog.json",
        catalog_json.to_string().into_bytes(),
    );

    let patch = ManifestPatch {
        patch_id: "mosaic_patch_0".into(),
        epsg: 4326,
        affine: [1.0 / 8.0, 0.0, -10.0, 0.0, -1.0 / 8.0, 41.0],
        width: 8,
        height: 8,
        bbox: full_bounds,
        scene_ids: vec!["mem://m/left.tif".into(), "mem://m/right.tif".into()],
        timestamp: None,
    };

    let recipe = DatasetRecipe {
        version: Some(1),
        modalities: vec![
            ModalitySpec {
                name: "mosaic_from_patch_scenes".into(),
                kind: ModalityKind::Mosaic,
                uri: String::new(),
                bands: vec![],
                assets: vec![],
                variable: None,
                expression: None,
                sar_filter: None,
                resample: "nearest".into(),
                nodata: None,
                unscale: false,
            },
            ModalitySpec {
                name: "mosaic_from_catalog".into(),
                kind: ModalityKind::Mosaic,
                uri: "mem://m/catalog.json".into(),
                bands: vec![],
                assets: vec![],
                variable: None,
                expression: None,
                sar_filter: None,
                resample: "nearest".into(),
                nodata: None,
                unscale: false,
            },
        ],
        labels: None,
    };

    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let zc = Arc::new(ZarrCaches::default());
    let ep = evaluate_patch(ctx, zc, &patch, &recipe, None, 1.0)
        .await
        .unwrap()
        .expect("mosaic patch should cover 100% of pixels across both scenes");

    for m in &ep.modalities {
        assert_eq!(m.channels, 1);
        assert!(
            m.valid_mask.iter().all(|&v| v == 1),
            "{} should have 100% valid pixels",
            m.name
        );
        // Left half (col 0..4) comes from left.tif (10.0), right half (col 4..8) from right.tif (30.0).
        for row in 0..8usize {
            for col in 0..4usize {
                let v = m.data_f32[row * 8 + col];
                assert!(
                    (v - 10.0).abs() < 1e-4,
                    "{} left pixel ({row},{col}) = {v}",
                    m.name
                );
            }
            for col in 4..8usize {
                let v = m.data_f32[row * 8 + col];
                assert!(
                    (v - 30.0).abs() < 1e-4,
                    "{} right pixel ({row},{col}) = {v}",
                    m.name
                );
            }
        }
    }
}

#[test]
fn speckle_defaults_match_tiler_algorithm_registry() {
    for (input, canonical) in [
        ("lee", "lee"),
        ("refined_lee", "refined_lee"),
        ("refined-lee", "refined_lee"),
        ("refinedlee", "refined_lee"),
        ("gamma_map", "gamma_map"),
        ("gamma-map", "gamma_map"),
        ("gammamap", "gamma_map"),
    ] {
        let meta = get_algorithm_json(canonical).unwrap();
        let expected_window = meta["parameters"]["window"]["default"].as_u64().unwrap() as u8;
        let expected_looks = meta["parameters"]["looks"]["default"].as_f64().unwrap() as f32;
        let expected_to_db = meta["parameters"]["to_db"]["default"].as_bool().unwrap();

        let parsed = parse_speckle_algo(input).unwrap();
        match (canonical, parsed) {
            (
                "lee",
                SpeckleAlgorithm::Lee {
                    window,
                    looks,
                    to_db,
                },
            )
            | (
                "refined_lee",
                SpeckleAlgorithm::RefinedLee {
                    window,
                    looks,
                    to_db,
                },
            )
            | (
                "gamma_map",
                SpeckleAlgorithm::GammaMap {
                    window,
                    looks,
                    to_db,
                },
            ) => {
                assert_eq!(window, expected_window, "window mismatch for {input}");
                assert!(
                    (looks - expected_looks).abs() < 1e-6,
                    "looks mismatch for {input}"
                );
                assert_eq!(to_db, expected_to_db, "to_db mismatch for {input}");
            }
            other => panic!("unexpected algorithm variant for {input}: {other:?}"),
        }
    }

    assert!(parse_speckle_algo("hillshade").is_err());
    assert!(parse_speckle_algo("nonexistent").is_err());
}

#[tokio::test]
async fn patch_error_includes_patch_id_and_modality_and_continue_on_error_records_failures() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert("mem://ok.tif", build_const_geo_cog(bounds, 8, 8, 5.0));
    let item = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "ok-item",
        "bbox": bounds,
        "properties": { "datetime": "2025-05-10T00:00:00Z" },
        "assets": {
            "visual": { "href": "mem://ok.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    store.insert("mem://ok_item.json", item.to_string().into_bytes());

    let good_patch = ManifestPatch {
        patch_id: "patch_good_01".into(),
        epsg: 4326,
        affine: [1.0 / 8.0, 0.0, -10.0, 0.0, -1.0 / 8.0, 41.0],
        width: 8,
        height: 8,
        bbox: bounds,
        scene_ids: vec!["mem://ok_item.json".into()],
        timestamp: None,
    };
    let bad_patch = ManifestPatch {
        patch_id: "patch_bad_02".into(),
        epsg: 4326,
        affine: [1.0 / 8.0, 0.0, -10.0, 0.0, -1.0 / 8.0, 41.0],
        width: 8,
        height: 8,
        bbox: bounds,
        scene_ids: vec!["mem://missing_item.json".into()],
        timestamp: None,
    };

    // STAC modality with empty URI uses each patch's `scene_ids[0]`, so `bad_patch` fails
    // while `good_patch` succeeds.
    let recipe = DatasetRecipe {
        version: Some(1),
        modalities: vec![ModalitySpec {
            name: "optical_stac".into(),
            kind: ModalityKind::Stac,
            uri: String::new(),
            bands: vec![],
            assets: vec!["visual".into()],
            variable: None,
            expression: None,
            sar_filter: None,
            resample: "nearest".into(),
            nodata: None,
            unscale: false,
        }],
        labels: None,
    };

    let work = temp_dir("err_ctx");
    let fail_fast_cfg = ChipConfig {
        recipe: recipe.clone(),
        format: ChipFormat::WebDatasetTar,
        out_dir: work.join("fail_fast"),
        shard_size: 4,
        continue_on_error: false,
        ..Default::default()
    };

    // Default fail-fast error includes both patch_id and modality name.
    let err = run_chip_with_store(
        store.clone(),
        &[good_patch.clone(), bad_patch.clone()],
        &fail_fast_cfg,
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("patch_bad_02"),
        "error should contain patch_id: {err}"
    );
    assert!(
        err.contains("optical_stac"),
        "error should contain modality name: {err}"
    );

    // With continue_on_error = true, good_patch is emitted and bad_patch is recorded.
    let continue_cfg = ChipConfig {
        recipe,
        format: ChipFormat::WebDatasetTar,
        out_dir: work.join("continue"),
        shard_size: 4,
        continue_on_error: true,
        ..Default::default()
    };
    let summary = run_chip_with_store(store, &[good_patch, bad_patch], &continue_cfg)
        .await
        .unwrap();
    assert_eq!(summary.patches_emitted, 1);
    assert_eq!(summary.patches_failed, 1);
    assert_eq!(summary.failed_patches.len(), 1);
    assert_eq!(summary.failed_patches[0].patch_id, "patch_bad_02");
    assert!(summary.failed_patches[0].error.contains("optical_stac"));

    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test]
async fn resume_detects_changed_recipe_or_shard_size_and_allows_legacy_dir_without_fingerprint() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert("mem://a.tif", build_const_geo_cog(bounds, 8, 8, 1.0));
    store.insert("mem://b.tif", build_const_geo_cog(bounds, 8, 8, 2.0));

    let patches = vec![
        ManifestPatch {
            patch_id: "p0".into(),
            epsg: 4326,
            affine: [1.0 / 8.0, 0.0, -10.0, 0.0, -1.0 / 8.0, 41.0],
            width: 8,
            height: 8,
            bbox: bounds,
            scene_ids: vec![],
            timestamp: None,
        },
        ManifestPatch {
            patch_id: "p1".into(),
            epsg: 4326,
            affine: [1.0 / 8.0, 0.0, -10.0, 0.0, -1.0 / 8.0, 41.0],
            width: 8,
            height: 8,
            bbox: bounds,
            scene_ids: vec![],
            timestamp: None,
        },
    ];

    let make_recipe = |uri: &str| DatasetRecipe {
        version: Some(1),
        modalities: vec![ModalitySpec {
            name: "img".into(),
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
    };

    let work = temp_dir("resume_fp");
    let base_cfg = ChipConfig {
        recipe: make_recipe("mem://a.tif"),
        format: ChipFormat::WebDatasetTar,
        out_dir: work.clone(),
        shard_size: 1,
        resume: true,
        ..Default::default()
    };

    // Initial run writes shards + fingerprint sidecar.
    let s1 = run_chip_with_store(store.clone(), &patches, &base_cfg)
        .await
        .unwrap();
    assert_eq!(s1.patches_emitted, 2);
    assert!(work.join(RESUME_FINGERPRINT_FILE).exists());

    // Changing recipe URI must error on --resume.
    let changed_recipe_cfg = ChipConfig {
        recipe: make_recipe("mem://b.tif"),
        ..base_cfg.clone()
    };
    let err_recipe = run_chip_with_store(store.clone(), &patches, &changed_recipe_cfg)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err_recipe.contains("recipe changed"),
        "expected recipe mismatch error: {err_recipe}"
    );

    // Changing shard_size must error on --resume.
    let changed_shard_cfg = ChipConfig {
        shard_size: 2,
        ..base_cfg.clone()
    };
    let err_shard = run_chip_with_store(store.clone(), &patches, &changed_shard_cfg)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err_shard.contains("shard_size changed"),
        "expected shard_size mismatch error: {err_shard}"
    );

    let mut changed_bbox = patches.clone();
    changed_bbox[0].bbox[0] -= 0.25;
    let err = run_chip_with_store(store.clone(), &changed_bbox, &base_cfg)
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("manifest changed"), "{err}");

    let fp_path = work.join(RESUME_FINGERPRINT_FILE);
    let mut fp: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&fp_path).unwrap()).unwrap();
    fp["version"] = 1.into();
    std::fs::write(&fp_path, serde_json::to_vec(&fp).unwrap()).unwrap();
    let err = run_chip_with_store(store.clone(), &patches, &base_cfg)
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("version changed"), "{err}");

    // Removing the fingerprint file preserves backward compatibility with legacy shard dirs.
    std::fs::remove_file(work.join(RESUME_FINGERPRINT_FILE)).unwrap();
    let s_legacy = run_chip_with_store(store, &patches, &base_cfg)
        .await
        .unwrap();
    assert_eq!(s_legacy.patches_emitted, 0);
    assert_eq!(s_legacy.patches_skipped_resume, 2);
    assert!(work.join(RESUME_FINGERPRINT_FILE).exists());

    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test]
async fn geotiff_dir_writes_all_modalities_and_labels_and_rejects_traversal_patch_id() {
    let origin_x = 551_000.0;
    let origin_y = 4_182_000.0;
    let store = MemoryByteStore::new();
    store.insert(
        "mem://s2.tif",
        build_synthetic_utm_cog(32, 32, origin_x, origin_y),
    );
    store.insert(
        "mem://dem.tif",
        build_synthetic_dem_cog(32, 32, origin_x, origin_y),
    );
    store.insert(
        "mem://labels.parquet",
        build_synthetic_labels_geoparquet(origin_x, origin_y),
    );

    let recipe = DatasetRecipe {
        version: Some(1),
        modalities: vec![
            ModalitySpec {
                name: "s2".into(),
                kind: ModalityKind::Cog,
                uri: "mem://s2.tif".into(),
                bands: vec![],
                assets: vec![],
                variable: None,
                expression: None,
                sar_filter: None,
                resample: "nearest".into(),
                nodata: None,
                unscale: false,
            },
            ModalitySpec {
                name: "dem".into(),
                kind: ModalityKind::Cog,
                uri: "mem://dem.tif".into(),
                bands: vec![],
                assets: vec![],
                variable: None,
                expression: None,
                sar_filter: None,
                resample: "nearest".into(),
                nodata: None,
                unscale: false,
            },
        ],
        labels: Some(cogzilla_ml::recipe::LabelSpec {
            uri: "mem://labels.parquet".into(),
            mode: "constant".into(),
            attribute: None,
            class_map: None,
            num_classes: 1,
            background: 0,
            fill_value: 1,
            all_touched: false,
        }),
    };

    let patch = ManifestPatch {
        patch_id: "patch_000000".into(),
        epsg: 32610,
        affine: [10.0, 0.0, origin_x, 0.0, -10.0, origin_y],
        width: 16,
        height: 16,
        bbox: [-122.43, 37.77, -122.41, 37.79],
        scene_ids: vec!["mem://s2.tif".into()],
        timestamp: None,
    };

    let work = temp_dir("tif_dir_multimodal");
    let cfg = ChipConfig {
        recipe: recipe.clone(),
        format: ChipFormat::GeoTiffDir,
        out_dir: work.clone(),
        ..Default::default()
    };
    let summary = run_chip_with_store(store.clone(), std::slice::from_ref(&patch), &cfg)
        .await
        .unwrap();
    assert_eq!(summary.patches_emitted, 1);
    assert!(
        work.join("patch_000000.tif").exists(),
        "missing primary tif"
    );
    assert!(
        work.join("patch_000000.dem.tif").exists(),
        "missing extra modality tif"
    );
    assert!(
        work.join("patch_000000.mask.tif").exists(),
        "missing label mask tif"
    );
    assert!(
        work.join("patch_000000.json").exists(),
        "missing sidecar json"
    );

    // Verify traversal patch_id is rejected before touching disk.
    let mut bad_patch = patch;
    bad_patch.patch_id = "../escape".into();
    let err = run_chip_with_store(store, &[bad_patch], &cfg)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("patch_id"),
        "expected invalid patch_id error, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&work);
}

#[tokio::test]
async fn tar_resume_retries_failed_patch_in_partial_shard_and_distinguishes_min_valid_skips() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert("mem://s2/a.tif", build_const_geo_cog(bounds, 16, 16, 1.0));
    store.insert("mem://s2/b.tif", build_const_geo_cog(bounds, 16, 16, 2.0));

    let item_a = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "item-a",
        "bbox": bounds,
        "properties": { "datetime": "2025-05-10T00:00:00Z" },
        "assets": {
            "B04": { "href": "mem://s2/a.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    let item_b = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "item-b",
        "bbox": bounds,
        "properties": { "datetime": "2025-05-11T00:00:00Z" },
        "assets": {
            "B04": { "href": "mem://s2/b.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    // Initially only item-a is available; item-b is transiently unavailable.
    store.insert("mem://s2/item_a.json", item_a.to_string().into_bytes());

    let patches = vec![
        ManifestPatch {
            patch_id: "patch_a".into(),
            epsg: 4326,
            affine: [1.0 / 8.0, 0.0, -10.0, 0.0, -1.0 / 8.0, 41.0],
            width: 8,
            height: 8,
            bbox: bounds,
            scene_ids: vec!["mem://s2/item_a.json".into()],
            timestamp: None,
        },
        ManifestPatch {
            patch_id: "patch_b".into(),
            epsg: 4326,
            affine: [1.0 / 8.0, 0.0, -10.0, 0.0, -1.0 / 8.0, 41.0],
            width: 8,
            height: 8,
            bbox: bounds,
            scene_ids: vec!["mem://s2/item_b.json".into()],
            timestamp: None,
        },
    ];

    let stac_recipe = DatasetRecipe {
        version: Some(1),
        modalities: vec![ModalitySpec {
            name: "image".into(),
            kind: ModalityKind::Stac,
            uri: String::new(),
            bands: vec![],
            assets: vec!["B04".into()],
            variable: None,
            expression: None,
            sar_filter: None,
            resample: "nearest".into(),
            nodata: None,
            unscale: false,
        }],
        labels: None,
    };

    let work = temp_dir("tar_resume_partial_shard");
    let shard_path = work.join("shard-00000.tar");
    let incomplete_path = work.join(format!("shard-00000.tar{INCOMPLETE_SHARD_SUFFIX}"));

    // Run 1: item-a succeeds, item-b fails transiently under --continue-on-error.
    let cfg_run1 = ChipConfig {
        recipe: stac_recipe.clone(),
        format: ChipFormat::WebDatasetTar,
        out_dir: work.clone(),
        shard_size: 2,
        min_valid: 0.0,
        resume: false,
        continue_on_error: true,
        concurrency: 2,
        ..Default::default()
    };
    let s1 = run_chip_with_store(store.clone(), &patches, &cfg_run1)
        .await
        .unwrap();
    assert_eq!(s1.patches_processed, 2);
    assert_eq!(s1.patches_emitted, 1);
    assert_eq!(s1.patches_failed, 1);
    assert_eq!(s1.patches_skipped_valid, 0);
    assert_eq!(s1.shards_written, 1);
    assert!(shard_path.exists(), "partial tar shard should exist");
    assert!(
        incomplete_path.exists(),
        "partial tar shard must be marked incomplete for --resume"
    );
    let entries1 = parse_tar_entries(&std::fs::read(&shard_path).unwrap()).unwrap();
    let names1: Vec<&str> = entries1.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names1.contains(&"patch_a.image.safetensors"));
    assert!(names1.contains(&"patch_a.json"));
    assert!(!names1.contains(&"patch_b.json"));

    // Restore item-b at the same URI and re-run with --resume.
    store.insert("mem://s2/item_b.json", item_b.to_string().into_bytes());
    let cfg_resume = ChipConfig {
        resume: true,
        ..cfg_run1.clone()
    };
    let s2 = run_chip_with_store(store.clone(), &patches, &cfg_resume)
        .await
        .unwrap();
    assert_eq!(s2.patches_skipped_resume, 1);
    assert_eq!(s2.patches_processed, 1);
    assert_eq!(s2.patches_emitted, 1);
    assert_eq!(s2.patches_failed, 0);
    assert_eq!(s2.shards_written, 1);
    assert!(
        !incomplete_path.exists(),
        "incomplete marker must be removed once shard completes"
    );

    // Completed archive must contain each successful record exactly once.
    let entries2 = parse_tar_entries(&std::fs::read(&shard_path).unwrap()).unwrap();
    let names2: Vec<&str> = entries2.iter().map(|(n, _)| n.as_str()).collect();
    let unique_names2: HashSet<&str> = names2.iter().copied().collect();
    assert_eq!(
        names2.len(),
        unique_names2.len(),
        "duplicate entries in tar: {names2:?}"
    );
    assert_eq!(
        names2.len(),
        4,
        "expected 2 patches * 2 entries, got: {names2:?}"
    );
    assert!(unique_names2.contains("patch_a.image.safetensors"));
    assert!(unique_names2.contains("patch_a.json"));
    assert!(unique_names2.contains("patch_b.image.safetensors"));
    assert!(unique_names2.contains("patch_b.json"));

    // Subsequent --resume must skip both patches cleanly with no writes.
    let s3 = run_chip_with_store(store.clone(), &patches, &cfg_resume)
        .await
        .unwrap();
    assert_eq!(s3.patches_skipped_resume, 2);
    assert_eq!(s3.patches_processed, 0);
    assert_eq!(s3.patches_emitted, 0);
    assert_eq!(s3.patches_failed, 0);
    assert_eq!(s3.shards_written, 0);

    // Control: intentional min_valid skip (no failures) must mark shard complete and NOT retry on --resume.
    store.insert(
        "mem://s2/nan.tif",
        build_const_geo_cog(bounds, 16, 16, f32::NAN),
    );
    let item_nan = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "item-nan",
        "bbox": bounds,
        "properties": { "datetime": "2025-05-12T00:00:00Z" },
        "assets": {
            "B04": { "href": "mem://s2/nan.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    store.insert("mem://s2/item_nan.json", item_nan.to_string().into_bytes());

    let work_mv = temp_dir("tar_resume_min_valid_control");
    let shard_mv = work_mv.join("shard-00000.tar");
    let incomplete_mv = work_mv.join(format!("shard-00000.tar{INCOMPLETE_SHARD_SUFFIX}"));
    let mv_patches = vec![
        ManifestPatch {
            patch_id: "valid_patch".into(),
            epsg: 4326,
            affine: [1.0 / 8.0, 0.0, -10.0, 0.0, -1.0 / 8.0, 41.0],
            width: 8,
            height: 8,
            bbox: bounds,
            scene_ids: vec!["mem://s2/item_a.json".into()],
            timestamp: None,
        },
        // All-NaN raster -> 0% valid pixels -> intentionally skipped by min_valid.
        ManifestPatch {
            patch_id: "empty_patch".into(),
            epsg: 4326,
            affine: [1.0 / 8.0, 0.0, -10.0, 0.0, -1.0 / 8.0, 41.0],
            width: 8,
            height: 8,
            bbox: bounds,
            scene_ids: vec!["mem://s2/item_nan.json".into()],
            timestamp: None,
        },
    ];
    let cfg_mv = ChipConfig {
        recipe: stac_recipe,
        format: ChipFormat::WebDatasetTar,
        out_dir: work_mv.clone(),
        shard_size: 2,
        min_valid: 0.5,
        resume: false,
        continue_on_error: true,
        concurrency: 2,
        ..Default::default()
    };
    let mv1 = run_chip_with_store(store.clone(), &mv_patches, &cfg_mv)
        .await
        .unwrap();
    assert_eq!(mv1.patches_processed, 2);
    assert_eq!(mv1.patches_emitted, 1);
    assert_eq!(mv1.patches_skipped_valid, 1);
    assert_eq!(mv1.patches_failed, 0);
    assert_eq!(mv1.shards_written, 1);
    assert!(shard_mv.exists());
    assert!(
        !incomplete_mv.exists(),
        "intentional min_valid skip must not mark shard incomplete"
    );

    let mv2 = run_chip_with_store(
        store,
        &mv_patches,
        &ChipConfig {
            resume: true,
            ..cfg_mv
        },
    )
    .await
    .unwrap();
    assert_eq!(mv2.patches_skipped_resume, 2);
    assert_eq!(mv2.patches_processed, 0);
    assert_eq!(mv2.patches_emitted, 0);
    assert_eq!(mv2.patches_skipped_valid, 0);
    assert_eq!(mv2.patches_failed, 0);
    assert_eq!(mv2.shards_written, 0);

    let _ = std::fs::remove_dir_all(&work);
    let _ = std::fs::remove_dir_all(&work_mv);
}
