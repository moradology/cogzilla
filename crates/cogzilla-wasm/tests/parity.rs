//! Host unit & parity tests for `cogzilla-wasm` migrated onto `cogzilla-tiler<WasmByteStore>`.
//!
//! Verifies:
//! 1. Exact #818 default agreement with `cogzilla_tiler::algorithms` (all DEM & speckle algorithms,
//!    unknown algorithm error rejection, catalog `gray` vs identity `Grayscale`).
//! 2. Options & `sel` shorthand parsing (`dim=latest` / `dim=first`) + non-Mercator TMS `GeoBox`.
//! 3. `WasmByteStore` `local://` overlay, cache invalidation on re-registration, and telemetry.
//! 4. End-to-end `CogReader`, `MultiCogReader`, `MosaicReader`, and `ZarrReader` tile rendering
//!    parity over `WasmByteStore` (`MemoryByteStore` host backend).

#[cfg(feature = "zarr")]
use std::time::Duration;

use bytes::Bytes;
#[cfg(feature = "mosaic")]
use cogzilla_tiler::Selection;
use cogzilla_tiler::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_tiler::{
    ALGORITHMS, AlgorithmId, ColormapName, CurvatureKind, DemAlgorithm, DemParams, RenderStyle,
    ResampleMode, SampleType, SpeckleAlgorithm, lookup_algorithm, resolve_dem_spec,
};
#[cfg(feature = "mosaic")]
use cogzilla_wasm::parse_pixel_selection;
use cogzilla_wasm::{
    RenderOptions, WasmByteStore, WasmEngine, WasmError, build_dem_params, parse_colormap,
    parse_resample, resolve_render_style, resolve_tile_geobox,
};
#[cfg(feature = "zarr")]
use cogzilla_wasm::{ZarrRenderOptions, split_zarr_sel_shorthands};

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

fn make_synthetic_geotiff(width: u32, height: u32, bands: usize, base_val: f32) -> Bytes {
    let n = (width as usize) * (height as usize);
    let mut raw = Vec::with_capacity(bands * n * 4);
    for b in 0..bands {
        for i in 0..n {
            let v = base_val + (b as f32) * 10.0 + ((i % width as usize) as f32) * 0.5;
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    // World extent in EPSG:3857 covering tile (0, 0, 0) cleanly.
    let half = 20_037_508.342_789_244;
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        cogzilla_tiler::geotiff::GeoTiffGridSpec {
            width,
            height,
            bbox: [-half, -half, half, half],
            epsg: 3857,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
}

#[test]
fn dem_defaults_match_cogzilla_tiler_algorithms_818() {
    let default_params = DemParams::default();
    let dem_names = [
        "hillshade",
        "multidirectional_hillshade",
        "shaded_relief",
        "slope",
        "aspect",
        "curvature",
        "tri",
        "roughness",
        "tpi",
        "svf",
        "openness",
        "shadows",
        "terrarium",
        "terrainrgb",
        "contours",
    ];

    for name in dem_names {
        let def = lookup_algorithm(name).expect("algorithm must exist in registry");
        let (expected_alg, expected_defs) =
            resolve_dem_spec(def.id, &default_params).expect("must resolve as DEM algorithm");
        let opts = RenderOptions {
            algorithm: Some(name.to_string()),
            ..RenderOptions::default()
        };
        let style = resolve_render_style(&opts, 1, 1).expect("DEM style must resolve");

        if expected_defs.is_direct_terrain {
            match style {
                RenderStyle::Terrain {
                    band_1based,
                    algorithm,
                    math,
                } => {
                    assert_eq!(band_1based, 1);
                    assert_eq!(algorithm, expected_alg, "mismatch for {name}");
                    assert!(math.is_none());
                }
                other => panic!("expected Terrain for {name}, got {other:?}"),
            }
        } else {
            match style {
                RenderStyle::Dem {
                    band_1based,
                    algorithm,
                    rescale,
                    colormap,
                    math,
                } => {
                    assert_eq!(band_1based, 1);
                    assert_eq!(algorithm, expected_alg, "algorithm mismatch for {name}");
                    assert_eq!(
                        rescale, expected_defs.rescale,
                        "rescale mismatch for {name}"
                    );
                    assert_eq!(
                        colormap,
                        expected_defs.colormap.unwrap_or(ColormapName::Grayscale),
                        "colormap mismatch for {name}"
                    );
                    assert!(math.is_none());
                }
                other => panic!("expected Dem for {name}, got {other:?}"),
            }
        }
    }

    // Spot-check key #818 drift fixes explicitly:
    // 1. hillshade uses catalog `gray` (NOT identity `Grayscale`) and z_factor=1.0.
    let hs = resolve_render_style(
        &RenderOptions {
            algorithm: Some("hillshade".into()),
            ..Default::default()
        },
        1,
        1,
    )
    .unwrap();
    if let RenderStyle::Dem {
        algorithm,
        colormap,
        rescale,
        ..
    } = hs
    {
        assert_eq!(
            algorithm,
            DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            }
        );
        assert_eq!(rescale, (0.0, 255.0));
        assert_eq!(colormap, "gray".parse::<ColormapName>().unwrap());
        assert_ne!(colormap, ColormapName::Grayscale);
    } else {
        panic!("expected Dem");
    }

    // 2. curvature defaults to CurvatureKind::Mean and (-0.05, 0.05) rescale (was 0..4400).
    let curv = resolve_render_style(
        &RenderOptions {
            algorithm: Some("curvature".into()),
            ..Default::default()
        },
        1,
        1,
    )
    .unwrap();
    if let RenderStyle::Dem {
        algorithm, rescale, ..
    } = curv
    {
        assert_eq!(
            algorithm,
            DemAlgorithm::Curvature {
                kind: CurvatureKind::Mean,
                z_factor: 1.0,
            }
        );
        assert_eq!(rescale, (-0.05, 0.05));
    } else {
        panic!("expected Dem");
    }

    // 3. shaded_relief defaults match DemParams::default (shadow_radius=32, penumbra_deg=0.53, terrain cmap).
    let sr = resolve_render_style(
        &RenderOptions {
            algorithm: Some("shaded_relief".into()),
            ..Default::default()
        },
        1,
        1,
    )
    .unwrap();
    if let RenderStyle::Dem {
        algorithm,
        rescale,
        colormap,
        ..
    } = sr
    {
        assert_eq!(
            algorithm,
            DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                blend_intensity: 0.6,
                multidirectional: false,
                cast_shadows: false,
                ambient_svf: 0.0,
                shadow_radius: 32,
                penumbra_deg: 0.53,
            }
        );
        assert_eq!(rescale, (0.0, 4000.0));
        assert_eq!(colormap, "terrain".parse::<ColormapName>().unwrap());
    } else {
        panic!("expected Dem");
    }

    // 4. Unknown algorithm name must return an error, never silently drop to plain band.
    let err = resolve_render_style(
        &RenderOptions {
            algorithm: Some("definitely_not_an_algorithm".into()),
            ..Default::default()
        },
        1,
        1,
    )
    .unwrap_err();
    assert!(err.contains("unknown algorithm"), "unexpected error: {err}");

    // Ensure registry sanity.
    assert!(ALGORITHMS.iter().any(|a| a.id == AlgorithmId::Hillshade));
}

#[test]
fn speckle_and_demo_options_parsing() {
    // Default speckle has to_db = false (matching server #818).
    let default_lee = resolve_render_style(
        &RenderOptions {
            algorithm: Some("lee".into()),
            ..Default::default()
        },
        1,
        1,
    )
    .unwrap();
    if let RenderStyle::Speckle {
        algorithm,
        rescale_min,
        rescale_max,
        ..
    } = default_lee
    {
        assert_eq!(
            algorithm,
            SpeckleAlgorithm::Lee {
                window: 7,
                looks: 1.0,
                to_db: false,
            }
        );
        assert_eq!(rescale_min, [0.0; 3]);
        assert_eq!(rescale_max, [1.0; 3]);
    } else {
        panic!("expected Speckle");
    }

    // With to_db = true and no explicit rescale, server default is (-25.0, 0.0).
    let db_lee = resolve_render_style(
        &RenderOptions {
            algorithm: Some("lee".into()),
            to_db: Some(true),
            ..Default::default()
        },
        1,
        1,
    )
    .unwrap();
    if let RenderStyle::Speckle {
        rescale_min,
        rescale_max,
        ..
    } = db_lee
    {
        assert_eq!(rescale_min, [-25.0; 3]);
        assert_eq!(rescale_max, [0.0; 3]);
    } else {
        panic!("expected Speckle");
    }

    // Live demo TPI JSON options.
    let tpi_opts: RenderOptions = serde_json::from_str(
        r#"{"algorithm":"tpi","radius_m":600,"normalize":true,"colormap_name":"rdbu_r","rescale":[-0.18,0.18]}"#,
    )
    .unwrap();
    let p = build_dem_params(&tpi_opts);
    assert_eq!(p.tpi_radius_m, Some(600.0));
    assert!(p.dem_normalize);

    #[cfg(feature = "mosaic")]
    {
        // Pixel selection delegates to cogzilla_kernel::pixel_selection::Selection::parse.
        assert_eq!(
            parse_pixel_selection(Some("p25")).unwrap(),
            Some(Selection::Percentile(25))
        );
        assert_eq!(
            parse_pixel_selection(Some("medoid")).unwrap(),
            Some(Selection::Medoid)
        );
        assert_eq!(
            parse_pixel_selection(Some("lowest")).unwrap(),
            Some(Selection::Lowest)
        );
    }
    assert_eq!(
        parse_resample(Some("lanczos")).unwrap(),
        ResampleMode::Lanczos
    );
    assert_eq!(
        parse_colormap(Some("viridis"), ColormapName::Grayscale).unwrap(),
        ColormapName::Viridis
    );

    #[cfg(feature = "zarr")]
    {
        // Zarr options & `latest`/`first` shorthands.
        let zopts: ZarrRenderOptions = serde_json::from_str(
            r#"{"variable":"temperature_2m","sel":["init_time=latest","lead_time=first","level=nearest::500"],"rescale":[-25,40],"colormap_name":"rdylbu_r"}"#,
        )
        .unwrap();
        let split = split_zarr_sel_shorthands(&zopts.sel);
        assert_eq!(split.latest_dims, vec!["init_time"]);
        assert_eq!(split.first_dims, vec!["lead_time"]);
        assert_eq!(split.explicit_sel, vec!["level=nearest::500"]);
    }

    // Non-Mercator TMS GeoBox support.
    let gb_merc = resolve_tile_geobox(None, 0, 0, 0, 256).unwrap();
    assert_eq!((gb_merc.width, gb_merc.height), (256, 256));
    let gb_wgs = resolve_tile_geobox(Some("WorldCRS84Quad"), 0, 0, 0, 256).unwrap();
    assert_eq!((gb_wgs.width, gb_wgs.height), (256, 256));
}

#[tokio::test]
async fn local_cog_overlay_invalidation_and_telemetry() {
    let engine = WasmEngine::default();
    let tif_v1 = make_synthetic_geotiff(32, 32, 1, 100.0);
    engine.register_local_cog("local://rainier.tif".into(), tif_v1);

    let meta1 = engine.open_cog("local://rainier.tif").await.unwrap();
    assert_eq!(
        (meta1.width, meta1.height, meta1.bands, meta1.epsg),
        (32, 32, 1, 3857)
    );

    let png = engine
        .render_tile(
            "local://rainier.tif",
            0,
            0,
            0,
            &RenderOptions {
                algorithm: Some("hillshade".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(png.starts_with(PNG_MAGIC), "expected PNG output");

    let stats = engine.cache_stats();
    assert_eq!(stats.opened_cogs, 1);
    assert_eq!(stats.tiles_rendered, 1);
    assert_eq!(
        stats.remote_bytes_fetched, 0,
        "local:// reads must not inflate remote_bytes_fetched"
    );

    // Re-registering under the same `local://` name must invalidate cached metadata.
    let tif_v2 = make_synthetic_geotiff(64, 48, 3, 20.0);
    engine.register_local_cog("local://rainier.tif".into(), tif_v2);
    let meta2 = engine.open_cog("local://rainier.tif").await.unwrap();
    assert_eq!((meta2.width, meta2.height, meta2.bands), (64, 48, 3));
}

#[tokio::test]
async fn remote_cog_multi_cog_and_mosaic_parity_over_memory_store() {
    let store = WasmByteStore::new();
    store.insert_remote(
        "https://example.test/b08.tif",
        make_synthetic_geotiff(32, 32, 1, 800.0),
    );
    store.insert_remote(
        "https://example.test/b04.tif",
        make_synthetic_geotiff(32, 32, 1, 300.0),
    );
    store.insert_remote(
        "https://example.test/b11_20m.tif",
        make_synthetic_geotiff(16, 16, 1, 200.0),
    );
    store.insert_remote(
        "https://example.test/rgb1.tif",
        make_synthetic_geotiff(32, 32, 3, 40.0),
    );
    store.insert_remote(
        "https://example.test/rgb2.tif",
        make_synthetic_geotiff(32, 32, 3, 180.0),
    );

    let engine = WasmEngine::new(store);

    // 1. Multi-COG NDVI expression.
    let ndvi_png = engine
        .render_tile(
            "https://example.test/b08.tif",
            0,
            0,
            0,
            &RenderOptions {
                extra_urls: vec!["https://example.test/b04.tif".into()],
                expression: Some("ndvi".into()),
                colormap_name: Some("rdylgn".into()),
                rescale: Some([-0.2, 0.8]),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(ndvi_png.starts_with(PNG_MAGIC));

    // 2. Dual-pol SAR RGB expression.
    let sar_png = engine
        .render_tile(
            "https://example.test/b08.tif",
            0,
            0,
            0,
            &RenderOptions {
                extra_urls: vec!["https://example.test/b04.tif".into()],
                expression: Some("sar_rgb".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(sar_png.starts_with(PNG_MAGIC));

    // 2b. Cross-resolution multi-COG (32x32 + 16x16) routed through MultiCogReader::render.
    let mixed_res_png = engine
        .render_tile(
            "https://example.test/b08.tif",
            0,
            0,
            0,
            &RenderOptions {
                extra_urls: vec!["https://example.test/b11_20m.tif".into()],
                expression: Some("(b1-b2)/(b1+b2)".into()),
                colormap_name: Some("rdylgn".into()),
                rescale: Some([-1.0, 1.0]),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(mixed_res_png.starts_with(PNG_MAGIC));

    #[cfg(feature = "mosaic")]
    {
        // 3. Multi-scene mosaic via MosaicReader<WasmByteStore, InMemoryCatalog>.
        let mosaic_png = engine
            .render_tile(
                "https://example.test/rgb1.tif",
                0,
                0,
                0,
                &RenderOptions {
                    extra_urls: vec!["https://example.test/rgb2.tif".into()],
                    pixel_selection: Some("lowest".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(mosaic_png.starts_with(PNG_MAGIC));
    }

    let stats = engine.cache_stats();
    assert_eq!(
        stats.tiles_rendered,
        3 + u64::from(cfg!(feature = "mosaic"))
    );
    assert!(stats.remote_bytes_fetched > 0);
    assert!(stats.opened_cogs >= 3 + usize::from(cfg!(feature = "mosaic")));
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn zarr_v3_open_shorthands_and_render_parity() {
    let store = WasmByteStore::new();
    let base = "https://example.test/gfs.zarr";
    let chunk0: Vec<f32> = (0..16).map(|i| 5.0_f32 + i as f32).collect();
    let chunk1: Vec<f32> = (0..16).map(|i| 20.0_f32 + i as f32).collect();
    seed_zarr_v3_3d(
        &store,
        base,
        2,
        r#""data_type":"int64","fill_value":0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"attributes":{"units":"seconds since 1970-01-01T00:00:00Z"}"#,
        [1_700_000_000_i64, 1_700_021_600_i64]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect(),
        &[&chunk0, &chunk1],
    );

    let engine = WasmEngine::new(store);
    let meta_latest = engine
        .open_zarr(base, "temperature_2m", &["init_time=latest".into()])
        .await
        .unwrap();
    assert_eq!(meta_latest.variable, "temperature_2m");
    assert_eq!((meta_latest.width, meta_latest.height), (4, 4));
    assert_eq!(meta_latest.time_steps, 2);
    assert_eq!(meta_latest.selected_time_idx, 1);

    let meta_first = engine
        .open_zarr(base, "temperature_2m", &["init_time=first".into()])
        .await
        .unwrap();
    assert_eq!(meta_first.selected_time_idx, 0);

    // Direct `ZarrOpenOpts` selector without shorthands (1_700_021_600 = 2023-11-15T04:13:20Z).
    let meta_explicit = engine
        .open_zarr(
            base,
            "temperature_2m",
            &["init_time=nearest::2023-11-15T04:13:20Z".into()],
        )
        .await
        .unwrap();
    assert_eq!(meta_explicit.selected_time_idx, 1);

    let png = engine
        .render_zarr_tile(
            base,
            0,
            0,
            0,
            &ZarrRenderOptions {
                variable: "temperature_2m".into(),
                sel: vec!["init_time=latest".into()],
                colormap_name: Some("rdylbu_r".into()),
                rescale: Some([-25.0, 40.0]),
                reproject: Some("bilinear".into()),
                tms: None,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(png.starts_with(PNG_MAGIC));
    assert_eq!(engine.cache_stats().tiles_rendered, 1);
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn zarr_v3_subgroup_shorthands_resolve_in_asset_group_path() {
    let store = WasmByteStore::new();
    let base = "https://example.test/subgroup.zarr";
    let (lat_json, lon_json) = zarr_v3_lat_lon_jsons();
    let var_json = zarr_v3_array_json(
        "[2,4,4]",
        "[1,4,4]",
        r#"["init_time","latitude","longitude"]"#,
        r#""data_type":"float32","fill_value":"NaN","codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"attributes":{}"#,
    );
    let time_json = zarr_v3_array_json(
        "[2]",
        "[2]",
        r#"["init_time"]"#,
        r#""data_type":"int64","fill_value":0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"attributes":{"units":"seconds since 1970-01-01T00:00:00Z"}"#,
    );
    let subgroup_json = r#"{"zarr_format":3,"node_type":"group","attributes":{}}"#;
    let root_json = format!(
        r#"{{"zarr_format":3,"node_type":"group","attributes":{{}},"consolidated_metadata":{{"kind":"inline","must_understand":false,"metadata":{{"subgroup":{subgroup_json},"subgroup/temperature_2m":{var_json},"subgroup/latitude":{lat_json},"subgroup/longitude":{lon_json},"subgroup/init_time":{time_json}}}}}}}"#
    );
    store.insert_remote(format!("{base}/zarr.json"), Bytes::from(root_json));
    let lats: Vec<u8> = [60.0_f64, 20.0, -20.0, -60.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let lons: Vec<u8> = [-120.0_f64, -40.0, 40.0, 120.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let times: Vec<u8> = [1_700_000_000_i64, 1_700_021_600_i64]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let chunk0: Vec<u8> = (0..16)
        .map(|i| 5.0_f32 + i as f32)
        .flat_map(f32::to_le_bytes)
        .collect();
    let chunk1: Vec<u8> = (0..16)
        .map(|i| 20.0_f32 + i as f32)
        .flat_map(f32::to_le_bytes)
        .collect();
    store.insert_remote(format!("{base}/subgroup/latitude/c/0"), Bytes::from(lats));
    store.insert_remote(format!("{base}/subgroup/longitude/c/0"), Bytes::from(lons));
    store.insert_remote(format!("{base}/subgroup/init_time/c/0"), Bytes::from(times));
    store.insert_remote(
        format!("{base}/subgroup/temperature_2m/c/0/0/0"),
        Bytes::from(chunk0),
    );
    store.insert_remote(
        format!("{base}/subgroup/temperature_2m/c/1/0/0"),
        Bytes::from(chunk1),
    );

    let engine = WasmEngine::new(store);
    let meta_latest = engine
        .open_zarr(
            base,
            "subgroup/temperature_2m",
            &["init_time=latest".into()],
        )
        .await
        .unwrap();
    assert_eq!(meta_latest.variable, "subgroup/temperature_2m");
    assert_eq!(meta_latest.selected_time_idx, 1);
    assert_eq!(meta_latest.time_steps, 2);
    assert_eq!(meta_latest.selection["init_time"].index, 1);
    assert_eq!(
        meta_latest.selection["init_time"].label,
        "2023-11-15T04:13:20"
    );

    let meta_first = engine
        .open_zarr(base, "subgroup/temperature_2m", &["init_time=first".into()])
        .await
        .unwrap();
    assert_eq!(meta_first.variable, "subgroup/temperature_2m");
    assert_eq!(meta_first.selected_time_idx, 0);
    assert_eq!(meta_first.selection["init_time"].index, 0);
    assert_eq!(
        meta_first.selection["init_time"].label,
        "2023-11-14T22:13:20"
    );

    let render = |sel: &str| ZarrRenderOptions {
        variable: meta_latest.variable.clone(),
        sel: vec![sel.into()],
        colormap_name: Some("rdylbu_r".into()),
        rescale: Some([-25.0, 40.0]),
        reproject: Some("bilinear".into()),
        tms: None,
        ..Default::default()
    };
    let png_latest = engine
        .render_zarr_tile(base, 0, 0, 0, &render("init_time=latest"))
        .await
        .unwrap();
    let png_explicit = engine
        .render_zarr_tile(
            base,
            0,
            0,
            0,
            &render("init_time=nearest::2023-11-15T04:13:20Z"),
        )
        .await
        .unwrap();
    let png_first = engine
        .render_zarr_tile(base, 0, 0, 0, &render("init_time=first"))
        .await
        .unwrap();
    assert_eq!(png_latest, png_explicit);
    assert_ne!(png_latest, png_first);

    // Malformed variable paths with empty segments must be rejected.
    for bad_var in [
        "/",
        "/temperature_2m",
        "subgroup/",
        "subgroup//temperature_2m",
    ] {
        let err = engine
            .open_zarr(base, bad_var, &["init_time=latest".into()])
            .await
            .unwrap_err();
        assert_eq!(err.code, WasmError::BAD_REQUEST, "for '{bad_var}': {err:?}");
    }
}

#[tokio::test]
async fn validation_rejects_unknown_keys_and_enums_and_supports_aliases_and_clear_caches() {
    // 1. Unknown option keys are rejected rather than silently ignored (#971).
    assert!(serde_json::from_str::<RenderOptions>(r#"{"bogus_key": 1}"#).is_err());
    #[cfg(feature = "zarr")]
    assert!(
        serde_json::from_str::<ZarrRenderOptions>(r#"{"variable":"t2m","bogus_key": 1}"#).is_err()
    );

    // 2. Canonical aliases (`colormap`, `resample`) and legacy keys (`colormap_name`, `reproject`)
    //    both deserialize cleanly.
    let canonical: RenderOptions =
        serde_json::from_str(r#"{"colormap":"viridis","resample":"cubic"}"#).unwrap();
    assert_eq!(canonical.colormap_name.as_deref(), Some("viridis"));
    assert_eq!(canonical.reproject.as_deref(), Some("cubic"));

    let legacy: RenderOptions =
        serde_json::from_str(r#"{"colormap_name":"viridis","reproject":"cubic"}"#).unwrap();
    assert_eq!(legacy.colormap_name.as_deref(), Some("viridis"));
    assert_eq!(legacy.reproject.as_deref(), Some("cubic"));

    // 3. Unknown enum strings return structured BAD_REQUEST errors instead of silent fallbacks.
    assert!(parse_resample(Some("not_a_filter")).is_err());
    assert!(parse_colormap(Some("not_a_cmap"), ColormapName::Viridis).is_err());
    #[cfg(feature = "mosaic")]
    assert!(parse_pixel_selection(Some("not_a_selector")).is_err());

    let engine = WasmEngine::default();
    engine.register_local_cog(
        "local://test.tif".into(),
        make_synthetic_geotiff(32, 32, 1, 50.0),
    );

    let err_resample = engine
        .render_tile(
            "local://test.tif",
            0,
            0,
            0,
            &RenderOptions {
                reproject: Some("bogus_resample".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err_resample.code, WasmError::BAD_REQUEST);

    let err_cmap = engine
        .render_tile(
            "local://test.tif",
            0,
            0,
            0,
            &RenderOptions {
                colormap_name: Some("bogus_cmap".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err_cmap.code, WasmError::BAD_REQUEST);

    #[cfg(feature = "mosaic")]
    {
        let err_sel = engine
            .render_tile(
                "local://test.tif",
                0,
                0,
                0,
                &RenderOptions {
                    pixel_selection: Some("bogus_sel".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(err_sel.code, WasmError::BAD_REQUEST);
    }

    #[cfg(feature = "zarr")]
    {
        let err_zarr_cmap = engine
            .render_zarr_tile(
                "https://example.test/unused.zarr",
                0,
                0,
                0,
                &ZarrRenderOptions {
                    variable: "t2m".into(),
                    colormap_name: Some("bogus_cmap".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(err_zarr_cmap.code, WasmError::BAD_REQUEST);

        let err_zarr_resample = engine
            .render_zarr_tile(
                "https://example.test/unused.zarr",
                0,
                0,
                0,
                &ZarrRenderOptions {
                    variable: "t2m".into(),
                    reproject: Some("bogus_resample".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(err_zarr_resample.code, WasmError::BAD_REQUEST);
    }

    // 4. Canonical alias options render a valid PNG, and clear_caches() evicts local + opened state.
    let png = engine
        .render_tile("local://test.tif", 0, 0, 0, &canonical)
        .await
        .unwrap();
    assert!(png.starts_with(PNG_MAGIC));
    assert_eq!(engine.cache_stats().opened_cogs, 1);

    engine.clear_caches();
    assert_eq!(engine.cache_stats().opened_cogs, 0);
    assert!(engine.open_cog("local://test.tif").await.is_err());
}

#[cfg(feature = "zarr")]
fn encode_vlen_utf8(items: &[&str]) -> Bytes {
    let mut out = Vec::new();
    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for s in items {
        let b = s.as_bytes();
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    Bytes::from(out)
}

#[cfg(feature = "zarr")]
fn zarr_v3_array_json(shape: &str, chunks: &str, dims: &str, body_fields: &str) -> String {
    format!(
        r#"{{"zarr_format":3,"node_type":"array","shape":{shape},"chunk_grid":{{"name":"regular","configuration":{{"chunk_shape":{chunks}}}}},"chunk_key_encoding":{{"name":"default","configuration":{{"separator":"/"}}}},"dimension_names":{dims},{body_fields}}}"#
    )
}

#[cfg(feature = "zarr")]
fn zarr_v3_lat_lon_jsons() -> (String, String) {
    let f64_tail = r#""data_type":"float64","fill_value":"NaN","codecs":[{"name":"bytes","configuration":{"endian":"little"}}]"#;
    (
        zarr_v3_array_json(
            "[4]",
            "[4]",
            r#"["latitude"]"#,
            &format!(r#"{f64_tail},"attributes":{{"standard_name":"latitude"}}"#),
        ),
        zarr_v3_array_json(
            "[4]",
            "[4]",
            r#"["longitude"]"#,
            &format!(r#"{f64_tail},"attributes":{{"standard_name":"longitude"}}"#),
        ),
    )
}

#[cfg(feature = "zarr")]
fn seed_zarr_v3_3d(
    store: &WasmByteStore,
    base: &str,
    n: usize,
    time_fields: &str,
    time_bytes: Bytes,
    slices: &[&[f32]],
) {
    assert_eq!(n, slices.len());
    let (lat_json, lon_json) = zarr_v3_lat_lon_jsons();
    let var_json = zarr_v3_array_json(
        &format!("[{n},4,4]"),
        "[1,4,4]",
        r#"["init_time","latitude","longitude"]"#,
        r#""data_type":"float32","fill_value":"NaN","codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"attributes":{}"#,
    );
    let time_json = zarr_v3_array_json(
        &format!("[{n}]"),
        &format!("[{n}]"),
        r#"["init_time"]"#,
        time_fields,
    );
    let root_json = format!(
        r#"{{"zarr_format":3,"node_type":"group","attributes":{{}},"consolidated_metadata":{{"kind":"inline","must_understand":false,"metadata":{{"temperature_2m":{var_json},"latitude":{lat_json},"longitude":{lon_json},"init_time":{time_json}}}}}}}"#
    );
    store.insert_remote(format!("{base}/zarr.json"), Bytes::from(root_json));
    let lats: Vec<u8> = [60.0_f64, 20.0, -20.0, -60.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let lons: Vec<u8> = [-120.0_f64, -40.0, 40.0, 120.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    store.insert_remote(format!("{base}/latitude/c/0"), Bytes::from(lats));
    store.insert_remote(format!("{base}/longitude/c/0"), Bytes::from(lons));
    store.insert_remote(format!("{base}/init_time/c/0"), time_bytes);
    for (idx, vals) in slices.iter().enumerate() {
        let chunk: Vec<u8> = vals.iter().copied().flat_map(f32::to_le_bytes).collect();
        store.insert_remote(
            format!("{base}/temperature_2m/c/{idx}/0/0"),
            Bytes::from(chunk),
        );
    }
}

#[cfg(feature = "zarr")]
fn seed_zarr_v3_numeric_time(
    store: &WasmByteStore,
    base: &str,
    times: &[i64],
    slice_values: &[f32],
) {
    let slices: Vec<[f32; 16]> = slice_values.iter().map(|&v| [v; 16]).collect();
    let refs: Vec<&[f32]> = slices.iter().map(|s| s.as_slice()).collect();
    seed_zarr_v3_3d(
        store,
        base,
        times.len(),
        r#""data_type":"int64","fill_value":0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"attributes":{"units":"seconds since 1970-01-01T00:00:00Z"}"#,
        times.iter().copied().flat_map(i64::to_le_bytes).collect(),
        &refs,
    );
}

#[cfg(feature = "zarr")]
fn seed_zarr_v3_string_time(
    store: &WasmByteStore,
    base: &str,
    times: &[&str],
    slice_values: &[f32],
) {
    let slices: Vec<[f32; 16]> = slice_values.iter().map(|&v| [v; 16]).collect();
    let refs: Vec<&[f32]> = slices.iter().map(|s| s.as_slice()).collect();
    seed_zarr_v3_3d(
        store,
        base,
        times.len(),
        r#""data_type":"string","fill_value":"","codecs":[{"name":"vlen-utf8"}],"attributes":{}"#,
        encode_vlen_utf8(times),
        &refs,
    );
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn zarr_v3_latest_resolves_most_recent_on_ascending_and_descending_numeric_and_string_axes() {
    let store = WasmByteStore::new();

    // 1. Ascending numeric CF time: [1000, 2000, 3000] -> newest is index 2 (3000s = 1970-01-01T00:50:00).
    let num_asc = "https://example.test/num-asc.zarr";
    seed_zarr_v3_numeric_time(&store, num_asc, &[1000, 2000, 3000], &[5.0, 20.0, 35.0]);

    // 2. Descending numeric CF time: [3000, 2000, 1000] -> newest is index 0 (3000s = 1970-01-01T00:50:00).
    let num_desc = "https://example.test/num-desc.zarr";
    seed_zarr_v3_numeric_time(&store, num_desc, &[3000, 2000, 1000], &[35.0, 20.0, 5.0]);

    // 3. Ascending ISO-8601/RFC-3339 string time -> newest is index 2.
    let str_asc = "https://example.test/str-asc.zarr";
    seed_zarr_v3_string_time(
        &store,
        str_asc,
        &[
            "2026-01-01T00:00:00Z",
            "2026-01-02T00:00:00Z",
            "2026-01-03T00:00:00Z",
        ],
        &[5.0, 20.0, 35.0],
    );

    // 4. Descending ISO-8601/RFC-3339 string time -> newest is index 0.
    let str_desc = "https://example.test/str-desc.zarr";
    seed_zarr_v3_string_time(
        &store,
        str_desc,
        &[
            "2026-01-03T00:00:00Z",
            "2026-01-02T00:00:00Z",
            "2026-01-01T00:00:00Z",
        ],
        &[35.0, 20.0, 5.0],
    );

    // 5. Non-monotonic numeric and unsupported string axes must be rejected explicitly.
    let num_nonmono = "https://example.test/num-nonmono.zarr";
    seed_zarr_v3_numeric_time(&store, num_nonmono, &[1000, 3000, 2000], &[5.0, 35.0, 20.0]);
    let str_unsupported = "https://example.test/str-unsupported.zarr";
    seed_zarr_v3_string_time(
        &store,
        str_unsupported,
        &["alpha", "beta", "gamma"],
        &[5.0, 20.0, 35.0],
    );

    let engine = WasmEngine::new(store);
    let render_opts = |sel: &str| ZarrRenderOptions {
        variable: "temperature_2m".into(),
        sel: vec![sel.into()],
        colormap_name: Some("viridis".into()),
        rescale: Some([0.0, 40.0]),
        reproject: Some("nearest".into()),
        tms: None,
        ..Default::default()
    };

    // Numeric ascending: latest == index 2, pixel-identical to explicit newest timestamp.
    let m_num_asc = engine
        .open_zarr(num_asc, "temperature_2m", &["init_time=latest".into()])
        .await
        .unwrap();
    assert_eq!((m_num_asc.time_steps, m_num_asc.selected_time_idx), (3, 2));
    let png_num_asc_latest = engine
        .render_zarr_tile(num_asc, 0, 0, 0, &render_opts("init_time=latest"))
        .await
        .unwrap();
    let png_num_asc_newest = engine
        .render_zarr_tile(
            num_asc,
            0,
            0,
            0,
            &render_opts("init_time=1970-01-01T00:50:00"),
        )
        .await
        .unwrap();
    let png_num_asc_oldest = engine
        .render_zarr_tile(
            num_asc,
            0,
            0,
            0,
            &render_opts("init_time=1970-01-01T00:16:40"),
        )
        .await
        .unwrap();
    assert_eq!(png_num_asc_latest, png_num_asc_newest);
    assert_ne!(png_num_asc_latest, png_num_asc_oldest);

    // Numeric descending: latest == index 0 (newest!), NOT index 2 (oldest!).
    let m_num_desc = engine
        .open_zarr(num_desc, "temperature_2m", &["init_time=latest".into()])
        .await
        .unwrap();
    assert_eq!(
        (m_num_desc.time_steps, m_num_desc.selected_time_idx),
        (3, 0)
    );
    let png_num_desc_latest = engine
        .render_zarr_tile(num_desc, 0, 0, 0, &render_opts("init_time=latest"))
        .await
        .unwrap();
    assert_eq!(png_num_desc_latest, png_num_asc_newest);
    assert_ne!(png_num_desc_latest, png_num_asc_oldest);

    // String ascending: latest == index 2.
    let m_str_asc = engine
        .open_zarr(str_asc, "temperature_2m", &["init_time=latest".into()])
        .await
        .unwrap();
    assert_eq!((m_str_asc.time_steps, m_str_asc.selected_time_idx), (3, 2));
    let png_str_asc_latest = engine
        .render_zarr_tile(str_asc, 0, 0, 0, &render_opts("init_time=latest"))
        .await
        .unwrap();
    let png_str_asc_newest = engine
        .render_zarr_tile(
            str_asc,
            0,
            0,
            0,
            &render_opts("init_time=2026-01-03T00:00:00Z"),
        )
        .await
        .unwrap();
    assert_eq!(png_str_asc_latest, png_str_asc_newest);

    // String descending: latest == index 0.
    let m_str_desc = engine
        .open_zarr(str_desc, "temperature_2m", &["init_time=latest".into()])
        .await
        .unwrap();
    assert_eq!(
        (m_str_desc.time_steps, m_str_desc.selected_time_idx),
        (3, 0)
    );
    let png_str_desc_latest = engine
        .render_zarr_tile(str_desc, 0, 0, 0, &render_opts("init_time=latest"))
        .await
        .unwrap();
    assert_eq!(png_str_desc_latest, png_str_asc_newest);

    // Reject non-monotonic and unsupported string time axes with BAD_REQUEST.
    let err_nonmono = engine
        .open_zarr(num_nonmono, "temperature_2m", &["init_time=latest".into()])
        .await
        .unwrap_err();
    assert_eq!(err_nonmono.code, WasmError::BAD_REQUEST);

    let err_unsup = engine
        .open_zarr(
            str_unsupported,
            "temperature_2m",
            &["init_time=latest".into()],
        )
        .await
        .unwrap_err();
    assert_eq!(err_unsup.code, WasmError::BAD_REQUEST);
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn zarr_refresh_updates_index_pinned_render_at_same_position() {
    let base = "https://example.test/refresh-pinned.zarr";
    let store = WasmByteStore::new();
    let engine = WasmEngine::new(store.clone());
    let latest = ["init_time=latest".into()];
    let opts = ZarrRenderOptions {
        variable: "temperature_2m".into(),
        sel: vec!["init_time=index::1".into()],
        colormap_name: Some("grayscale".into()),
        rescale: Some([0., 255.]),
        reproject: Some("nearest".into()),
        ..Default::default()
    };
    seed_zarr_v3_numeric_time(&store, base, &[1, 2], &[5., 15.]);
    let old = engine
        .open_zarr(base, &opts.variable, &latest)
        .await
        .unwrap();
    assert_eq!(old.selection["init_time"].index, 1);
    let before = engine
        .render_zarr_tile_rgba(base, 0, 0, 0, &opts)
        .await
        .unwrap();

    // Keep the same latest index and label but narrow the footprint and replace the chunk.
    seed_zarr_v3_numeric_time(&store, base, &[1, 2], &[5., 95.]);
    let lons: Bytes = [-30.0_f64, -10., 10., 30.]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    store.insert_remote(format!("{base}/longitude/c/0"), lons);
    store.clear_reload_uris();
    let refreshed = engine
        .open_zarr_with_reload(base, &opts.variable, &latest, true)
        .await
        .unwrap();
    assert_eq!(refreshed.selection, old.selection);
    assert_ne!(refreshed.bounds, old.bounds);
    let after = engine
        .render_zarr_tile_rgba(base, 0, 0, 0, &opts)
        .await
        .unwrap();
    let fresh = WasmEngine::new(store.clone());
    let expected = fresh
        .render_zarr_tile_rgba(base, 0, 0, 0, &opts)
        .await
        .unwrap();
    let center = (128 * 256 + 128) * 4;
    let west = (128 * 256 + 64) * 4;
    assert_eq!(&before[west..west + 4], &[15, 15, 15, 255]);
    assert_eq!(after[west + 3], 0);
    assert_eq!(&after[center..center + 4], &[95, 95, 95, 255]);
    assert_eq!(after, expected);
    assert!(
        store
            .reload_uris()
            .contains(&format!("{base}/temperature_2m/c/1/0/0"))
    );
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn zarr_explicit_metadata_reload_bypasses_warm_readers_without_changing_ttl() {
    let base = "https://example.test/refresh.zarr";
    let ttl = Duration::from_secs(3600);
    for (selector, expected) in [("latest", 2), ("first", 0), ("index::1", 1)] {
        let store = WasmByteStore::new();
        let engine = WasmEngine::new(store.clone()).with_zarr_latest_ttl(ttl);
        let sel = [format!("init_time={selector}")];
        let variable = "temperature_2m";
        seed_zarr_v3_numeric_time(&store, base, &[1, 2], &[5., 15.]);
        let old = engine.open_zarr(base, variable, &sel).await.unwrap();
        assert_eq!(old.time_steps, 2);
        seed_zarr_v3_numeric_time(&store, base, &[1, 2, 3], &[5., 15., 35.]);
        store.clear_reload_uris();
        assert_eq!(engine.open_zarr(base, variable, &sel).await.unwrap(), old);
        assert!(store.reload_uris().is_empty());

        let fresh = engine
            .open_zarr_with_reload(base, variable, &sel, true)
            .await
            .unwrap();
        assert_eq!((fresh.time_steps, fresh.selected_time_idx), (3, expected));
        assert!(store.reload_uris().contains(&format!("{base}/zarr.json")));
        assert!(
            store
                .reload_uris()
                .contains(&format!("{base}/init_time/c/0"))
        );
        assert_eq!(engine.zarr_latest_ttl(), ttl);
        store.clear_reload_uris();
        assert_eq!(engine.open_zarr(base, variable, &sel).await.unwrap(), fresh);
        assert!(store.reload_uris().is_empty());
    }
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn zarr_v3_latest_discovers_appended_slice_at_same_url_while_caching_immutable_and_within_ttl()
 {
    let store = WasmByteStore::new();
    let base = "https://example.test/live-gfs.zarr";
    let t0 = 1_700_000_000_i64; // 2023-11-14T22:13:20Z
    let t1 = 1_700_021_600_i64; // 2023-11-15T04:13:20Z
    let t2 = 1_700_043_200_i64; // 2023-11-15T10:13:20Z

    // Initial store: 2 time steps (t0=5.0, t1=15.0).
    seed_zarr_v3_numeric_time(&store, base, &[t0, t1], &[5.0, 15.0]);

    let engine = WasmEngine::new(store.clone());
    let render_latest = ZarrRenderOptions {
        variable: "temperature_2m".into(),
        sel: vec!["init_time=latest".into()],
        colormap_name: Some("viridis".into()),
        rescale: Some([0.0, 40.0]),
        reproject: Some("nearest".into()),
        tms: None,
        ..Default::default()
    };

    let meta_v1 = engine
        .open_zarr(base, "temperature_2m", &["init_time=latest".into()])
        .await
        .unwrap();
    assert_eq!((meta_v1.time_steps, meta_v1.selected_time_idx), (2, 1));
    let png_v1 = engine
        .render_zarr_tile(base, 0, 0, 0, &render_latest)
        .await
        .unwrap();
    assert!(png_v1.starts_with(PNG_MAGIC));

    // Repeated open within default freshness TTL must hit cache with zero extra remote bytes.
    let bytes_after_v1 = engine.cache_stats().remote_bytes_fetched;
    let meta_v1_cached = engine
        .open_zarr(base, "temperature_2m", &["init_time=latest".into()])
        .await
        .unwrap();
    assert_eq!(meta_v1_cached, meta_v1);
    assert_eq!(
        engine.cache_stats().remote_bytes_fetched,
        bytes_after_v1,
        "repeated latest open within TTL must stay cached"
    );

    // Immutable selector (no `latest`) also opens and caches cleanly without cache: "reload".
    store.clear_reload_uris();
    let imm_sel = vec!["init_time=2023-11-15T04:13:20".to_string()];
    let meta_imm1 = engine
        .open_zarr(base, "temperature_2m", &imm_sel)
        .await
        .unwrap();
    assert_eq!((meta_imm1.time_steps, meta_imm1.selected_time_idx), (2, 1));
    assert!(
        store.reload_uris().is_empty(),
        "static selector must not issue cache: reload fetches"
    );

    // Append a 3rd time step (t2=35.0) at the exact same URL, updating consolidated metadata.
    seed_zarr_v3_numeric_time(&store, base, &[t0, t1, t2], &[5.0, 15.0, 35.0]);

    // Still within default 60s TTL -> cached open stays fast without revalidating yet.
    let meta_within_ttl = engine
        .open_zarr(base, "temperature_2m", &["init_time=latest".into()])
        .await
        .unwrap();
    assert_eq!(meta_within_ttl.time_steps, 2);

    // Expire freshness window (TTL = 0) to revalidate `latest` immediately without sleeping.
    engine.set_zarr_latest_ttl(Duration::ZERO);
    assert_eq!(engine.zarr_latest_ttl(), Duration::ZERO);

    // Immutable selector MUST remain cached even when latest TTL is zero.
    let bytes_before_imm = engine.cache_stats().remote_bytes_fetched;
    let meta_imm2 = engine
        .open_zarr(base, "temperature_2m", &imm_sel)
        .await
        .unwrap();
    assert_eq!(meta_imm2, meta_imm1);
    assert_eq!(
        engine.cache_stats().remote_bytes_fetched,
        bytes_before_imm,
        "immutable selector must remain cached regardless of latest TTL"
    );

    // Same WasmEngine session discovers the appended slice for `init_time=latest`:
    // BOTH metadata (time_steps=3, selected_time_idx=2) AND rendered PNG pixels update,
    // and the probe issues `cache: "reload"` on metadata + coordinate fetches (not data chunks).
    store.clear_reload_uris();
    let meta_v2 = engine
        .open_zarr(base, "temperature_2m", &["init_time=latest".into()])
        .await
        .unwrap();
    assert_eq!((meta_v2.time_steps, meta_v2.selected_time_idx), (3, 2));
    let reload_uris = store.reload_uris();
    assert!(
        reload_uris.iter().any(|u| u.ends_with("/zarr.json")),
        "latest probe must fetch root zarr.json with cache: reload, got {reload_uris:?}"
    );
    assert!(
        reload_uris.iter().any(|u| u.contains("/init_time/")),
        "latest probe must fetch init_time coordinate with cache: reload, got {reload_uris:?}"
    );
    assert!(
        !reload_uris.iter().any(|u| u.contains("/temperature_2m/c/")),
        "latest probe must not fetch data chunks with cache: reload, got {reload_uris:?}"
    );

    let png_v2 = engine
        .render_zarr_tile(base, 0, 0, 0, &render_latest)
        .await
        .unwrap();
    assert!(png_v2.starts_with(PNG_MAGIC));
    assert_ne!(
        png_v2, png_v1,
        "rendered pixels must update to the newly appended latest slice"
    );

    // Ground-truth pixel parity: `latest` PNG matches explicit t2 slice PNG byte-for-byte.
    let png_t2_explicit = engine
        .render_zarr_tile(
            base,
            0,
            0,
            0,
            &ZarrRenderOptions {
                sel: vec!["init_time=2023-11-15T10:13:20".into()],
                ..render_latest
            },
        )
        .await
        .unwrap();
    assert_eq!(png_v2, png_t2_explicit);
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn zarr_v3_latest_rollover_reused_chunk_url_reloads_once_and_updates_pixels() {
    let store = WasmByteStore::new();
    let base = "https://example.test/rolling-gfs.zarr";
    let sibling_base = "https://example.test/rolling-gfs.zarr2";
    let t0 = 1_700_000_000_i64;
    let t1 = 1_700_021_600_i64;
    let t2 = 1_700_043_200_i64;
    let t3 = 1_700_064_800_i64;

    // Fixed-length rolling window [t0, t1] (shape [2, 4, 4]) where latest is chunk index 1 = 21.
    seed_zarr_v3_numeric_time(&store, base, &[t0, t1], &[11.0, 21.0]);
    seed_zarr_v3_numeric_time(&store, sibling_base, &[t0, t1], &[11.0, 55.0]);

    let engine = WasmEngine::new(store.clone());
    engine.set_zarr_latest_ttl(Duration::ZERO);
    let render_latest = ZarrRenderOptions {
        variable: "temperature_2m".into(),
        sel: vec!["init_time=latest".into()],
        colormap_name: Some("grayscale".into()),
        rescale: Some([0.0, 255.0]),
        reproject: Some("nearest".into()),
        tms: None,
        ..Default::default()
    };

    let center = (128 * 256 + 128) * 4;
    let chunk_url = format!("{base}/temperature_2m/c/1/0/0");

    // Initial cold-worker render: center RGBA must reflect 21 and reload the chunk once
    // (protecting against stale `SharedFetchPool` entries from another worker), then cache.
    store.clear_reload_uris();
    let rgba_v1 = engine
        .render_zarr_tile_rgba(base, 0, 0, 0, &render_latest)
        .await
        .unwrap();
    assert_eq!(&rgba_v1[center..center + 4], &[21, 21, 21, 255]);
    assert_eq!(
        store
            .reload_uris()
            .into_iter()
            .filter(|u| u == &chunk_url)
            .count(),
        1,
        "cold worker opening a latest store must reload the selected chunk once"
    );
    store.clear_reload_uris();
    let _ = cogzilla_tiler::ByteStore::get_bytes_capped(&store, &chunk_url, 1024 * 1024)
        .await
        .unwrap();
    assert!(
        store.reload_uris().is_empty(),
        "subsequent fetch in v1 must return to normal cached mode"
    );

    // Roll the fixed-length window forward to [t1, t2], reusing `temperature_2m/c/1/0/0` with 121.
    seed_zarr_v3_numeric_time(&store, base, &[t1, t2], &[21.0, 121.0]);

    store.clear_reload_uris();
    let rgba_v2 = engine
        .render_zarr_tile_rgba(base, 0, 0, 0, &render_latest)
        .await
        .unwrap();
    assert_eq!(
        &rgba_v2[center..center + 4],
        &[121, 121, 121, 255],
        "rolled-over reused chunk URL must update rendered pixels from 21 to 121"
    );
    let chunk_reloads = store
        .reload_uris()
        .into_iter()
        .filter(|u| u == &chunk_url)
        .count();
    assert_eq!(
        chunk_reloads, 1,
        "reused chunk URL must issue cache: reload exactly once on rollover"
    );

    // Subsequent fetch of the same chunk URL in the same revision returns to normal cached mode,
    // and an unrelated sibling prefix (`rolling-gfs.zarr2`) is unaffected.
    store.clear_reload_uris();
    let _ = cogzilla_tiler::ByteStore::get_bytes_capped(&store, &chunk_url, 1024 * 1024)
        .await
        .unwrap();
    let sibling_chunk = format!("{sibling_base}/temperature_2m/c/1/0/0");
    let _ = cogzilla_tiler::ByteStore::get_bytes_capped(&store, &sibling_chunk, 1024 * 1024)
        .await
        .unwrap();
    assert!(
        store.reload_uris().is_empty(),
        "revalidated chunk and sibling prefix must use normal cached fetches, got {:?}",
        store.reload_uris()
    );

    // A second rollover [t2, t3] with value 221 at the same chunk URL reloads once again.
    seed_zarr_v3_numeric_time(&store, base, &[t2, t3], &[121.0, 221.0]);
    store.clear_reload_uris();
    let rgba_v3 = engine
        .render_zarr_tile_rgba(base, 0, 0, 0, &render_latest)
        .await
        .unwrap();
    assert_eq!(&rgba_v3[center..center + 4], &[221, 221, 221, 255]);
    assert_eq!(
        store
            .reload_uris()
            .into_iter()
            .filter(|u| u == &chunk_url)
            .count(),
        1,
        "second rollover must reload the reused chunk URL once again"
    );
}

#[tokio::test]
async fn compiled_render_options_handle_lifecycle_and_parity() {
    let store = WasmByteStore::new();
    let engine = WasmEngine::new(store);
    engine.register_local_cog(
        "local://handle.tif".into(),
        make_synthetic_geotiff(32, 32, 1, 100.0),
    );

    let opts = RenderOptions {
        algorithm: Some("hillshade".into()),
        reproject: Some("bilinear".into()),
        ..Default::default()
    };
    let handle = engine.compile_render_options(opts.clone()).unwrap();
    let direct = engine
        .render_tile("local://handle.tif", 0, 0, 0, &opts)
        .await
        .unwrap();
    let via_handle = engine
        .render_tile_with_handle("local://handle.tif", 0, 0, 0, handle)
        .await
        .unwrap();
    assert_eq!(direct, via_handle);

    engine.drop_render_options(handle);
    let err = engine
        .render_tile_with_handle("local://handle.tif", 0, 0, 0, handle)
        .await
        .unwrap_err();
    assert_eq!(err.code, WasmError::BAD_REQUEST);

    // Invalid option strings are rejected upfront at compile time.
    let bad = engine
        .compile_render_options(RenderOptions {
            reproject: Some("not_a_resampler".into()),
            ..Default::default()
        })
        .unwrap_err();
    assert_eq!(bad.code, WasmError::BAD_REQUEST);
}

#[tokio::test]
async fn wasm_object_replaced_mid_session_self_heals_1626_1820() {
    let store = WasmByteStore::new();
    let uri = "https://example.test/replaced_mid_session_1626.tif";
    store.insert_remote(uri, make_synthetic_geotiff(32, 32, 1, 20.0));

    let engine = WasmEngine::new(store.clone());
    // Open object A, pinning its ETag validator in the cached OpenedCog.
    let meta = engine.open_cog(uri).await.unwrap();
    assert_eq!((meta.width, meta.height, meta.bands), (32, 32, 1));

    // Confirm a pinned CogReader directly refuses to decode B under A's IFD (#1626 invariant).
    use cogzilla_tiler::DatasetReader as _;
    let ctx = std::sync::Arc::new(cogzilla_tiler::TilerContext::new(
        store.clone(),
        4 * 1024 * 1024,
    ));
    let pinned_reader = cogzilla_tiler::CogReader::open(std::sync::Arc::clone(&ctx), uri)
        .await
        .unwrap();

    // Replace object A (val ~20) with object B (val ~200) at the same URI (mints a new ETag).
    store.insert_remote(uri, make_synthetic_geotiff(32, 32, 1, 200.0));

    let plan = cogzilla_tiler::RenderPlan::default();
    let geobox = resolve_tile_geobox(None, 0, 0, 0, 256).unwrap();
    let pinned_err = pinned_reader.render(&geobox, &plan).await.unwrap_err();
    assert!(
        pinned_err.is_source_changed(),
        "pinned CogReader must fail with SourceChanged rather than decoding B under A's IFD, got: {pinned_err:?}"
    );

    // High-level WasmEngine catches SourceChanged, evicts A from cog_cache, reopens B,
    // and transparently renders B's pixels on the first call (#1820).
    let opts = RenderOptions {
        rescale: Some([0.0, 255.0]),
        ..Default::default()
    };
    let rgba = engine
        .render_tile_rgba(uri, 0, 0, 0, &opts)
        .await
        .expect("WasmEngine should self-heal on SourceChanged and render gen-B");
    assert_eq!(rgba.len(), 256 * 256 * 4);
    // Center pixel in RGBA grayscale should reflect gen-B (~200..216), not gen-A (~20..36).
    let center = (128 * 256 + 128) * 4;
    assert_eq!(rgba[center + 3], 255, "center pixel must be opaque");
    assert!(
        rgba[center] >= 180,
        "expected gen-B pixel >= 180 after ETag rotation self-heal, got {}",
        rgba[center]
    );
}

#[tokio::test]
async fn wasm_multi_cog_self_heal_on_etag_rotation_1820() {
    let store = WasmByteStore::new();
    let uri_a = "https://example.test/rot_a.tif";
    let uri_b = "https://example.test/rot_b.tif";
    store.insert_remote(uri_a, make_synthetic_geotiff(32, 32, 1, 20.0));
    store.insert_remote(uri_b, make_synthetic_geotiff(32, 32, 1, 30.0));

    let engine = WasmEngine::new(store.clone());
    engine.open_cog(uri_a).await.unwrap();
    engine.open_cog(uri_b).await.unwrap();

    // Rotate uri_b in place from ~30 to ~210.
    store.insert_remote(uri_b, make_synthetic_geotiff(32, 32, 1, 210.0));

    // Multi-COG expression selecting b2 must self-heal and render ~210.
    let multi_opts = RenderOptions {
        extra_urls: vec![uri_b.to_string()],
        expression: Some("b2".into()),
        rescale: Some([0.0, 255.0]),
        ..Default::default()
    };
    let multi_rgba = engine
        .render_tile_rgba(uri_a, 0, 0, 0, &multi_opts)
        .await
        .expect("MultiCogReader path should self-heal on SourceChanged");
    let center = (128 * 256 + 128) * 4;
    assert_eq!(multi_rgba[center + 3], 255);
    assert!(
        multi_rgba[center] >= 190,
        "expected rotated b2 >= 190, got {}",
        multi_rgba[center]
    );
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn wasm_mosaic_self_heals_on_etag_rotation_1820() {
    let store = WasmByteStore::new();
    let engine = WasmEngine::new(store.clone());
    let center = (128 * 256 + 128) * 4;
    // Separate mosaic test: open uri_c & uri_d (headers cached, blocks not yet cached),
    // rotate uri_c from ~20 to ~230, and verify MosaicReader (`highest`) self-heals.
    let uri_c = "https://example.test/rot_c.tif";
    let uri_d = "https://example.test/rot_d.tif";
    store.insert_remote(uri_c, make_synthetic_geotiff(32, 32, 1, 20.0));
    store.insert_remote(uri_d, make_synthetic_geotiff(32, 32, 1, 100.0));
    engine.open_cog(uri_c).await.unwrap();
    engine.open_cog(uri_d).await.unwrap();

    store.insert_remote(uri_c, make_synthetic_geotiff(32, 32, 1, 230.0));
    let mosaic_opts = RenderOptions {
        extra_urls: vec![uri_d.to_string()],
        pixel_selection: Some("highest".into()),
        rescale: Some([0.0, 255.0]),
        ..Default::default()
    };
    let mosaic_rgba = engine
        .render_tile_rgba(uri_c, 0, 0, 0, &mosaic_opts)
        .await
        .expect("MosaicReader path should self-heal on SourceChanged");
    assert_eq!(mosaic_rgba[center + 3], 255);
    assert!(
        mosaic_rgba[center] >= 220,
        "expected rotated highest mosaic >= 220, got {}",
        mosaic_rgba[center]
    );

    // `pixel_selection: "first"` must NOT silently skip rotated higher-priority scene (#1820 P1).
    let uri_e = "https://example.test/rot_first_e.tif";
    let uri_f = "https://example.test/rot_first_f.tif";
    store.insert_remote(uri_e, make_synthetic_geotiff(32, 32, 1, 20.0));
    store.insert_remote(uri_f, make_synthetic_geotiff(32, 32, 1, 50.0));
    engine.open_cog(uri_e).await.unwrap();
    engine.open_cog(uri_f).await.unwrap();
    store.insert_remote(uri_e, make_synthetic_geotiff(32, 32, 1, 200.0));
    let first_opts = RenderOptions {
        extra_urls: vec![uri_f.to_string()],
        pixel_selection: Some("first".into()),
        rescale: Some([0.0, 255.0]),
        ..Default::default()
    };
    let first_rgba = engine
        .render_tile_rgba(uri_e, 0, 0, 0, &first_opts)
        .await
        .expect("first-selection mosaic must self-heal rotated priority scene");
    assert_eq!(first_rgba[center + 3], 255);
    assert!(
        first_rgba[center] >= 190,
        "expected rotated first-selection scene >= 190 (not fallback 50), got {}",
        first_rgba[center]
    );

    // Replacing a 1-band primary COG with a 3-band RGB COG must rebuild the mosaic RenderPlan (#1820 P1).
    let uri_g = "https://example.test/rot_bands_g.tif";
    let uri_h = "https://example.test/rot_bands_h.tif";
    store.insert_remote(uri_g, make_synthetic_geotiff(32, 32, 1, 20.0));
    store.insert_remote(uri_h, make_synthetic_geotiff(32, 32, 3, 10.0));
    engine.open_cog(uri_g).await.unwrap();
    engine.open_cog(uri_h).await.unwrap();
    store.insert_remote(uri_g, make_synthetic_geotiff(32, 32, 3, 200.0));
    let bands_opts = RenderOptions {
        extra_urls: vec![uri_h.to_string()],
        pixel_selection: Some("highest".into()),
        rescale: Some([0.0, 255.0]),
        ..Default::default()
    };
    let bands_rgba = engine
        .render_tile_rgba(uri_g, 0, 0, 0, &bands_opts)
        .await
        .expect("mosaic must rebuild plan when primary rotates 1-band -> 3-band");
    assert_eq!(bands_rgba[center + 3], 255);
    // 3-band synthetic GeoTIFF has R=base, G=base+10, B=base+20 -> distinct RGB channels!
    assert!(
        bands_rgba[center + 1] > bands_rgba[center]
            && bands_rgba[center + 2] > bands_rgba[center + 1],
        "expected distinct RGB channels after 1-band -> 3-band rotation, got {:?}",
        &bands_rgba[center..center + 4]
    );
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn wasm_opens_and_renders_non_consolidated_zarr_v3_store_1830() {
    let store = WasmByteStore::new();
    let base = "https://example.test/unconsolidated.zarr";

    // Unconsolidated Zarr v3 root group (NO `consolidated_metadata`!)
    let (lat_json, lon_json) = zarr_v3_lat_lon_jsons();
    let temp_json = zarr_v3_array_json(
        "[4,4]",
        "[4,4]",
        r#"["latitude","longitude"]"#,
        r#""data_type":"float32","fill_value":"NaN","codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"attributes":{}"#,
    );
    store.insert_remote(
        format!("{base}/zarr.json"),
        Bytes::from_static(br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#),
    );
    store.insert_remote(format!("{base}/temp/zarr.json"), Bytes::from(temp_json));
    store.insert_remote(format!("{base}/latitude/zarr.json"), Bytes::from(lat_json));
    store.insert_remote(format!("{base}/longitude/zarr.json"), Bytes::from(lon_json));
    let lat_bytes: Vec<u8> = [60.0_f64, 20.0, -20.0, -60.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let lon_bytes: Vec<u8> = [-135.0_f64, -45.0, 45.0, 135.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let data_bytes: Vec<u8> = std::iter::repeat_n(128.0_f32, 16)
        .flat_map(f32::to_le_bytes)
        .collect();
    store.insert_remote(format!("{base}/latitude/c/0"), lat_bytes);
    store.insert_remote(format!("{base}/longitude/c/0"), lon_bytes);
    store.insert_remote(format!("{base}/temp/c/0/0"), data_bytes);

    let engine = WasmEngine::new(store);
    let meta = engine.open_zarr(base, "temp", &[]).await.unwrap();
    assert_eq!((meta.width, meta.height), (4, 4));
    assert_eq!(meta.variable, "temp");

    let opts = ZarrRenderOptions {
        variable: "temp".into(),
        colormap_name: Some("grayscale".into()),
        rescale: Some([0.0, 255.0]),
        ..Default::default()
    };
    let rgba = engine
        .render_zarr_tile_rgba(base, 0, 0, 0, &opts)
        .await
        .unwrap();
    assert_eq!(rgba.len(), 256 * 256 * 4);
    let center = (128 * 256 + 128) * 4;
    assert_eq!(rgba[center + 3], 255);
    assert!(
        (rgba[center] as i32 - 128).abs() <= 2,
        "got {}",
        rgba[center]
    );
}

#[cfg(feature = "vector")]
#[tokio::test]
async fn dem_operations_require_one_elevation_band() {
    use cogzilla_wasm::{TerrainTileOptions, ViewshedOptions};
    let engine = WasmEngine::default();
    let url = "local://multiband-dem.tif";
    engine.register_local_cog(url.into(), make_synthetic_geotiff(64, 64, 3, 100.0));
    for bidx in [None, Some(0), Some(2)] {
        let terrain = TerrainTileOptions {
            bidx,
            grid_size: Some(33),
            ..Default::default()
        };
        let viewshed: ViewshedOptions = serde_json::from_value(serde_json::json!({
            "lon":0, "lat":0, "radius":12000, "width":32, "height":32, "bidx":bidx,
        }))
        .unwrap();
        let mesh = engine.render_terrain_tile(url, 6, 64, 32, &terrain).await;
        let mask = engine.compute_viewshed_cog(url, &viewshed).await;
        if bidx == Some(2) {
            assert!(mesh.unwrap().unwrap().len() > 92);
            assert!(mask.unwrap().starts_with(PNG_MAGIC));
        } else {
            assert_eq!(mesh.unwrap_err().code, WasmError::BAD_REQUEST);
            assert_eq!(mask.unwrap_err().code, WasmError::BAD_REQUEST);
        }
    }
}

#[cfg(feature = "zarr")]
#[test]
fn compile_rejects_invalid_vector_options_before_opening_zarr() {
    let engine = WasmEngine::default();
    let base = serde_json::json!({"algorithm":"quiver", "variables":["u","v"]});
    for patch in [
        serde_json::json!({"algorithm":"bogus"}),
        serde_json::json!({"algorithm":null}),
        serde_json::json!({"variables":["u"]}),
        serde_json::json!({"variable":"u"}),
        serde_json::json!({"uv_frame":"screen"}),
        serde_json::json!({"units":"mphh"}),
        serde_json::json!({"custom_colormap":"0:#000000ff,255:#ffffffff"}),
    ] {
        let mut value = base.clone();
        value
            .as_object_mut()
            .unwrap()
            .extend(patch.as_object().unwrap().clone());
        let opts = serde_json::from_value(value).unwrap();
        assert_eq!(
            engine.compile_zarr_options(opts).unwrap_err().code,
            WasmError::BAD_REQUEST
        );
    }
    assert!(
        engine
            .compile_zarr_options(serde_json::from_value(base).unwrap())
            .is_ok()
    );
}

#[tokio::test]
async fn render_tiles_batch_parity_across_formats_multiband_tms_and_partial_errors() {
    use cogzilla_wasm::{BatchTileFormat, MAX_BATCH_TILES};

    let store = WasmByteStore::new();
    let engine = WasmEngine::new(store);
    engine.register_local_cog(
        "local://batch_dem.tif".into(),
        make_synthetic_geotiff(64, 64, 1, 120.0),
    );
    engine.register_local_cog(
        "local://batch_rgb.tif".into(),
        make_synthetic_geotiff(64, 64, 3, 40.0),
    );

    // 1. Unknown TMS must fail upfront at compile_render_options time (#1323).
    let bad_tms_err = engine
        .compile_render_options(RenderOptions {
            tms: Some("NotARealTms".into()),
            ..Default::default()
        })
        .unwrap_err();
    assert_eq!(bad_tms_err.code, WasmError::BAD_REQUEST);

    // 2. Empty batch validates handle/options upfront and performs zero dataset reads.
    let dem_opts = RenderOptions {
        algorithm: Some("hillshade".into()),
        reproject: Some("bilinear".into()),
        ..Default::default()
    };
    let h_dem = engine.compile_render_options(dem_opts.clone()).unwrap();
    let empty_batch = engine
        .render_tiles_batch_with_handle(
            "local://missing_never_opened.tif",
            &[],
            h_dem,
            BatchTileFormat::Rgba,
        )
        .await
        .unwrap();
    assert_eq!(empty_batch.len(), 0);
    assert_eq!(empty_batch.ok_count(), 0);
    assert_eq!(empty_batch.error_count(), 0);
    assert!(empty_batch.payload_bytes().unwrap().is_empty());

    // Invalid raw options on an empty batch still reject upfront.
    let bad_raw_empty = engine
        .render_tiles_batch(
            "local://batch_dem.tif",
            &[],
            &RenderOptions {
                reproject: Some("bogus_filter".into()),
                ..Default::default()
            },
            BatchTileFormat::Png,
        )
        .await
        .unwrap_err();
    assert_eq!(bad_raw_empty.code, WasmError::BAD_REQUEST);

    // 3. 16-tile z=2 grid + duplicate coordinate byte-for-byte parity across PNG, RGBA, and F32.
    let mut coords = Vec::with_capacity(17);
    for y in 0..4_u32 {
        for x in 0..4_u32 {
            coords.push([2, x, y]);
        }
    }
    coords.push([2, 1, 2]); // intentional duplicate coordinate

    for fmt in [
        BatchTileFormat::Png,
        BatchTileFormat::Rgba,
        BatchTileFormat::F32,
    ] {
        let batch = engine
            .render_tiles_batch_with_handle("local://batch_dem.tif", &coords, h_dem, fmt)
            .await
            .unwrap();
        assert_eq!(batch.len(), coords.len());
        assert_eq!(batch.ok_count(), coords.len());
        assert_eq!(batch.error_count(), 0);
        assert_eq!(batch.format(), fmt.as_str());

        for (i, &[z_u32, x, y]) in coords.iter().enumerate() {
            let z = z_u32 as u8;
            let single = match fmt {
                BatchTileFormat::Png => engine
                    .render_tile_with_handle("local://batch_dem.tif", z, x, y, h_dem)
                    .await
                    .unwrap(),
                BatchTileFormat::Rgba => engine
                    .render_tile_rgba_with_handle("local://batch_dem.tif", z, x, y, h_dem)
                    .await
                    .unwrap(),
                BatchTileFormat::F32 => engine
                    .render_tile_f32_with_handle("local://batch_dem.tif", z, x, y, h_dem)
                    .await
                    .unwrap(),
            };
            let slice = batch.tile_bytes(i).unwrap();
            assert_eq!(slice, single.as_ref(), "mismatch at slot {i} ({fmt:?})");
            assert!(
                (slice.as_ptr() as usize).is_multiple_of(4),
                "slot {i} ({fmt:?}) must be 4-byte aligned"
            );
        }
        // Duplicate coordinate slot 16 matches slot (2*4 + 1) = 9 identically.
        assert_eq!(batch.tile_bytes(16).unwrap(), batch.tile_bytes(9).unwrap());
    }

    // 4. Multi-band F32 (3 bands -> 786,432 bytes/tile) + non-default TMS (`WorldCRS84Quad`).
    let mb_opts: RenderOptions =
        serde_json::from_str(r#"{"bidx":[1,2,3],"tms":"WorldCRS84Quad"}"#).unwrap();
    let h_mb = engine.compile_render_options(mb_opts).unwrap();
    let crs84_coords = [[0, 0, 0], [0, 1, 0]];
    let mb_batch = engine
        .render_tiles_batch_with_handle(
            "local://batch_rgb.tif",
            &crs84_coords,
            h_mb,
            BatchTileFormat::F32,
        )
        .await
        .unwrap();
    assert_eq!(mb_batch.ok_count(), 2);
    for (i, &[z, x, y]) in crs84_coords.iter().enumerate() {
        let single = engine
            .render_tile_f32_with_handle("local://batch_rgb.tif", z as u8, x, y, h_mb)
            .await
            .unwrap();
        assert_eq!(single.len(), 256 * 256 * 4 * 3);
        assert_eq!(mb_batch.tile_bytes(i).unwrap(), single.as_ref());
        assert!((mb_batch.tile_bytes(i).unwrap().as_ptr() as usize).is_multiple_of(4));
    }

    // 5. Partial per-slot coordinate errors (z > 255 and out-of-matrix x) do not abort valid siblings,
    //    and tiles_rendered counts only successful slots.
    let rendered_before = engine.cache_stats().tiles_rendered;
    let mixed_coords = [
        [1_u32, 0, 0], // slot 0: valid
        [300, 0, 0],   // slot 1: z > 255 -> BAD_REQUEST
        [1, 99, 0],    // slot 2: x out of range for z=1 -> BAD_REQUEST
        [1, 1, 1],     // slot 3: valid
    ];
    let mixed_batch = engine
        .render_tiles_batch_with_handle(
            "local://batch_dem.tif",
            &mixed_coords,
            h_dem,
            BatchTileFormat::Rgba,
        )
        .await
        .unwrap();
    assert_eq!(mixed_batch.len(), 4);
    assert_eq!(mixed_batch.ok_count(), 2);
    assert_eq!(mixed_batch.error_count(), 2);
    // JS status contract: 0 = OK, 1 = BAD_REQUEST.
    assert_eq!(mixed_batch.statuses_slice(), &[0, 1, 1, 0]);
    assert_eq!(
        engine.cache_stats().tiles_rendered - rendered_before,
        2,
        "tiles_rendered must only count ok_count() slots"
    );
    assert_eq!(mixed_batch.tile_bytes(0).unwrap().len(), 256 * 256 * 4);
    assert_eq!(mixed_batch.tile_bytes(3).unwrap().len(), 256 * 256 * 4);
    assert_eq!(
        mixed_batch.tile_bytes(1).unwrap_err().code,
        WasmError::BAD_REQUEST
    );
    assert_eq!(
        mixed_batch.tile_error(2).unwrap().unwrap().code,
        WasmError::BAD_REQUEST
    );

    // 6. Batch tile cap and aggregate output byte cap enforcement.
    let over_tiles = vec![[0_u32, 0, 0]; MAX_BATCH_TILES + 1];
    assert_eq!(
        engine
            .render_tiles_batch_with_handle(
                "local://batch_dem.tif",
                &over_tiles,
                h_dem,
                BatchTileFormat::Rgba
            )
            .await
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );

    // 180 tiles * 3 bands * 262,144 B = 141.55 MiB > MAX_BATCH_OUTPUT_BYTES (128 MiB).
    let over_bytes_coords = vec![[0_u32, 0, 0]; 180];
    let over_bytes_err = engine
        .render_tiles_batch_with_handle(
            "local://batch_rgb.tif",
            &over_bytes_coords,
            h_mb,
            BatchTileFormat::F32,
        )
        .await
        .unwrap_err();
    assert_eq!(over_bytes_err.code, WasmError::OUTPUT_LIMIT_EXCEEDED);
}

#[tokio::test]
async fn render_tiles_batch_self_heals_transactional_source_changed_1323() {
    use cogzilla_wasm::BatchTileFormat;

    let store = WasmByteStore::new();
    let engine = WasmEngine::new(store.clone());
    let handle = engine
        .compile_render_options(RenderOptions {
            rescale: Some([0.0, 255.0]),
            ..Default::default()
        })
        .unwrap();

    let mut grid = Vec::with_capacity(16);
    for y in 0..4_u32 {
        for x in 0..4_u32 {
            grid.push([2, x, y]);
        }
    }
    let center = (128 * 256 + 128) * 4;

    // Rotate object in place to gen-B (~210) while only header was opened (forcing mid-render SourceChanged):
    let rot_uri = "https://example.test/batch_rotate_mid_1323.tif";
    store.insert_remote(rot_uri, make_synthetic_geotiff(64, 64, 1, 20.0));
    engine.open_cog(rot_uri).await.unwrap();
    store.insert_remote(rot_uri, make_synthetic_geotiff(64, 64, 1, 210.0));

    let rendered_before_rot = engine.cache_stats().tiles_rendered;
    let healed = engine
        .render_tiles_batch_with_handle(rot_uri, &grid, handle, BatchTileFormat::Rgba)
        .await
        .expect("batch must self-heal transactionally on SourceChanged");
    assert_eq!(healed.ok_count(), 16);
    assert_eq!(
        engine.cache_stats().tiles_rendered - rendered_before_rot,
        16,
        "retried attempt must not double-count tiles_rendered"
    );
    for i in 0..16 {
        let px = healed.tile_bytes(i).unwrap();
        assert!(
            px.iter().step_by(4).any(|&r| r >= 190),
            "every tile in healed batch must reflect gen-B (slot {i})"
        );
    }

    // Mosaic 1-band -> 3-band rotation inside render_tiles_batch_with_handle must rebuild RenderPlan!
    #[cfg(feature = "mosaic")]
    {
        let m_primary = "https://example.test/batch_mos_1to3_a.tif";
        let m_secondary = "https://example.test/batch_mos_1to3_b.tif";
        store.insert_remote(m_primary, make_synthetic_geotiff(32, 32, 1, 20.0));
        store.insert_remote(m_secondary, make_synthetic_geotiff(32, 32, 3, 10.0));
        engine.open_cog(m_primary).await.unwrap();
        engine.open_cog(m_secondary).await.unwrap();

        let h_mos = engine
            .compile_render_options(RenderOptions {
                extra_urls: vec![m_secondary.to_string()],
                pixel_selection: Some("highest".into()),
                rescale: Some([0.0, 255.0]),
                ..Default::default()
            })
            .unwrap();

        // Rotate primary from 1-band (~20) to 3-band RGB (~200, ~210, ~220).
        store.insert_remote(m_primary, make_synthetic_geotiff(32, 32, 3, 200.0));
        let mos_batch = engine
            .render_tiles_batch_with_handle(m_primary, &[[0, 0, 0]], h_mos, BatchTileFormat::Rgba)
            .await
            .expect("mosaic batch must rebuild plan on 1-band -> 3-band rotation");
        let px = mos_batch.tile_bytes(0).unwrap();
        assert!(
            px[center + 1] > px[center] && px[center + 2] > px[center + 1],
            "expected distinct RGB channels after 1-band -> 3-band batch rotation, got {:?}",
            &px[center..center + 4]
        );
    }
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn zarr_batch_parity_across_formats_and_latest_rollover() {
    use cogzilla_wasm::BatchTileFormat;

    let store = WasmByteStore::new();
    let base = "https://example.test/batch-zarr-1323.zarr";
    let t0 = 1_700_000_000_i64;
    let t1 = 1_700_021_600_i64;
    let t2 = 1_700_043_200_i64;
    seed_zarr_v3_numeric_time(&store, base, &[t0, t1], &[25.0, 125.0]);

    let engine = WasmEngine::new(store.clone()).with_zarr_latest_ttl(Duration::ZERO);
    assert_eq!(
        engine
            .compile_zarr_options(ZarrRenderOptions {
                variable: "temperature_2m".into(),
                tms: Some("InvalidZarrTms".into()),
                ..Default::default()
            })
            .unwrap_err()
            .code,
        WasmError::BAD_REQUEST
    );

    let zopts = ZarrRenderOptions {
        variable: "temperature_2m".into(),
        sel: vec!["init_time=latest".into()],
        colormap_name: Some("grayscale".into()),
        rescale: Some([0.0, 255.0]),
        reproject: Some("nearest".into()),
        ..Default::default()
    };
    let zh = engine.compile_zarr_options(zopts).unwrap();
    let coords = [[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]];

    for fmt in [
        BatchTileFormat::Png,
        BatchTileFormat::Rgba,
        BatchTileFormat::F32,
    ] {
        let batch = engine
            .render_zarr_tiles_batch_with_handle(base, &coords, zh, fmt)
            .await
            .unwrap();
        assert_eq!(batch.ok_count(), 4);
        for (i, &[z, x, y]) in coords.iter().enumerate() {
            let slice = batch.tile_bytes(i).unwrap();
            assert!((slice.as_ptr() as usize).is_multiple_of(4));
            match fmt {
                BatchTileFormat::Png => {
                    let single = engine
                        .render_zarr_tile_with_handle(base, z as u8, x, y, zh)
                        .await
                        .unwrap();
                    assert_eq!(slice, single.as_ref());
                }
                BatchTileFormat::Rgba => {
                    let single = engine
                        .render_zarr_tile_rgba_with_handle(base, z as u8, x, y, zh)
                        .await
                        .unwrap();
                    assert_eq!(slice, single.as_ref());
                }
                BatchTileFormat::F32 => {
                    assert_eq!(slice.len(), 256 * 256 * 4);
                }
            }
        }
    }

    // Append t2=225.0 and confirm Zarr batch resolves `latest` once and renders updated pixels.
    seed_zarr_v3_numeric_time(&store, base, &[t0, t1, t2], &[25.0, 125.0, 225.0]);
    let batch_v2 = engine
        .render_zarr_tiles_batch_with_handle(base, &[[0, 0, 0]], zh, BatchTileFormat::Rgba)
        .await
        .unwrap();
    let center = (128 * 256 + 128) * 4;
    assert_eq!(
        &batch_v2.tile_bytes(0).unwrap()[center..center + 4],
        &[225, 225, 225, 255]
    );
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn zarr_vector_batch_parity_with_single_tile() {
    use cogzilla_wasm::BatchTileFormat;

    let store = WasmByteStore::new();
    let base = "https://example.test/batch-vector-2702.zarr";
    seed_zarr_v3_numeric_time(&store, base, &[1_700_000_000_i64], &[12.0]);

    let engine = WasmEngine::new(store);
    let opts = ZarrRenderOptions {
        variables: vec!["temperature_2m".into(), "temperature_2m".into()],
        algorithm: Some("quiver".into()),
        sel: vec!["init_time=latest".into()],
        reproject: Some("nearest".into()),
        ..Default::default()
    };
    let handle = engine.compile_zarr_options(opts).unwrap();
    let coords = [[0, 0, 0]];
    let single = engine
        .render_zarr_tile_rgba_with_handle(base, 0, 0, 0, handle)
        .await
        .unwrap();
    let batch = engine
        .render_zarr_tiles_batch_with_handle(base, &coords, handle, BatchTileFormat::Rgba)
        .await
        .unwrap();
    assert_eq!(batch.ok_count(), 1);
    assert_eq!(batch.tile_bytes(0).unwrap(), single.as_ref());
}
