//! Integration tests for #871: `DatasetReader::render` always takes the fastest applicable path
//! (`RenderPath::Passthrough`, `RenderPath::Gpu`, `RenderPath::FusedCpu`, or `RenderPath::Generic`
//! only when no faster path exists) and produces byte-identical output to `TilerContext::render_tile`.

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use cogzilla_catalog::pixel_selection::Selection;
use cogzilla_catalog::{
    CatalogError, CatalogQuery, CatalogScene, InMemoryCatalog, SceneCatalog, SceneEntry,
};
use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_kernel::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_kernel::{ColormapName, DemAlgorithm, ExprProgram, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_raster::{Affine2D, SampleType};
use cogzilla_tiff::{
    ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, PlanarConfig, Predictor,
};
use cogzilla_tiler::{
    AssetSpec, BandRequest, CogReader, DatasetReader, MosaicDiffReader, MosaicQuery, MosaicReader,
    MosaicWindowSpec, MultiCogReader, RenderPath, RenderPlan, RenderStyle, StacMultiEpochReader,
    StacReader, TileRequest, TilerContext, TilerOutputFormat, ZarrOpenOpts, stac_item_from_json,
};
use cogzilla_tms::{GeoBox, lookup_tms};

fn make_aligned_jpeg_cog(tile: TileCoord, uri: &str, payload: &[u8]) -> (MemoryByteStore, Arc<OpenedCog>) {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
    let tile_px = 256u32;
    let tiles_across = 2u32;
    let tiles_down = 2u32;
    let res_x = (max_x - min_x) / f64::from(tile_px);
    let res_y = (max_y - min_y) / f64::from(tile_px);
    let origin_x = min_x - (max_x - min_x);
    let origin_y = max_y + (max_y - min_y);
    let pixel_to_crs = Affine2D {
        a: res_x,
        b: 0.0,
        c: origin_x,
        d: 0.0,
        e: -res_y,
        f: origin_y,
    };
    let crs_to_pixel = pixel_to_crs.invert().unwrap();
    let ifd = IfdMeta {
        width: tiles_across * tile_px,
        height: tiles_down * tile_px,
        tile_width: tile_px,
        tile_height: tile_px,
        tiles_across,
        tiles_down,
        samples_per_pixel: 3,
        sample_type: SampleType::Uint8,
        compression: Compression::Jpeg,
        predictor: Predictor::None,
        planar_config: PlanarConfig::Chunky,
        photometric: 6, // YCbCr JPEG
        is_stripped: false,
        extra_samples: Vec::new(),
        pixel_to_crs,
        crs_to_pixel,
        gcp_poly: None,
        tile_offsets: vec![0, 0, 0, 0].into_boxed_slice(),
        tile_byte_counts: vec![0, 0, 0, payload.len() as u32].into_boxed_slice(),
        jpeg_tables: None,
        mask_ifd: None,
    };
    let index = CogIndex {
        byte_order: ByteOrder::Little,
        is_bigtiff: false,
        is_georeferenced: true,
        has_geo_transform: true,
        has_rpc: false,
        rpc: None,
        main_ifd_offset: 8,
        ifd_offsets: vec![8],
        gcp_residual_px: None,
        geo_keys: GeoKeys {
            model_type: Some(1),
            projected_cs_type: Some(3857),
            ..GeoKeys::default()
        },
        nodata: None,
        nodata_f64: None,
        scales: vec![1.0; 3],
        offsets: vec![0.0; 3],
        scales_f64: vec![1.0; 3],
        offsets_f64: vec![0.0; 3],
        band_metadata: vec![Vec::new(); 3],
        band_descriptions: vec![String::new(); 3],
        color_map: None,
        ifds: vec![ifd].into(),
    };
    let store = MemoryByteStore::new();
    store.insert(uri, payload.to_vec());
    let cog = Arc::new(OpenedCog::from_index(424242, uri, index));
    (store, cog)
}

fn make_3band_3857_cog(tile: TileCoord) -> Vec<u8> {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
    let w = 64u32;
    let h = 64u32;
    let pixels = (w * h) as usize;
    let mut raw = Vec::with_capacity(3 * pixels * 4);
    for b in 0..3usize {
        for y in 0..h as usize {
            for x in 0..w as usize {
                let v = (b as f32) * 50.0 + (x as f32) * 2.0 + (y as f32) * 1.5 + 10.0;
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        w,
        h,
        SampleType::Float32,
        None,
        [min_x, min_y, max_x, max_y],
        3857,
        false,
        None,
        |v| v,
        GeoTiffWriteOptions::default(),
    )
    .to_vec()
}

fn make_1band_3857_cog(tile: TileCoord, offset: f32) -> Vec<u8> {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
    let w = 64u32;
    let h = 64u32;
    let pixels = (w * h) as usize;
    let mut raw = Vec::with_capacity(pixels * 4);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let v = offset + (x as f32) * 1.5 + (y as f32) * 2.0;
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        w,
        h,
        SampleType::Float32,
        None,
        [min_x, min_y, max_x, max_y],
        3857,
        false,
        None,
        |v| v,
        GeoTiffWriteOptions::default(),
    )
    .to_vec()
}

fn make_const_wgs84_cog(bounds: [f64; 4], val: f32) -> Vec<u8> {
    let w = 16u32;
    let h = 16u32;
    let mut raw = Vec::with_capacity((w * h) as usize * 4);
    for _ in 0..(w * h) {
        raw.extend_from_slice(&val.to_le_bytes());
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        w,
        h,
        SampleType::Float32,
        None,
        bounds,
        4326,
        false,
        None,
        |v| v,
        GeoTiffWriteOptions::default(),
    )
    .to_vec()
}

fn insert_minimal_zarr_v2(store: &MemoryByteStore, prefix: &str) {
    let arr = serde_json::json!({
        "chunks": [4, 4], "compressor": null, "dtype": "<f4", "fill_value": null,
        "filters": null, "order": "C", "shape": [4, 4], "zarr_format": 2
    });
    let coord = serde_json::json!({
        "chunks": [4], "compressor": null, "dtype": "<f8", "fill_value": null,
        "filters": null, "order": "C", "shape": [4], "zarr_format": 2
    });
    let zmetadata = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "temp/.zarray": arr,
            "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["lat", "lon"] },
            "lat/.zarray": coord,
            "lat/.zattrs": { "_ARRAY_DIMENSIONS": ["lat"] },
            "lon/.zarray": coord,
            "lon/.zattrs": { "_ARRAY_DIMENSIONS": ["lon"] }
        }
    });
    store.insert(format!("{prefix}/.zmetadata"), zmetadata.to_string().into_bytes());
    let data: Vec<u8> = (0..16).flat_map(|i| (20.0f32 + i as f32).to_le_bytes()).collect();
    store.insert(format!("{prefix}/temp/0.0"), data);
    let lats: Vec<u8> = [41.0f64, 40.7, 40.3, 40.0].into_iter().flat_map(f64::to_le_bytes).collect();
    store.insert(format!("{prefix}/lat/0"), lats);
    let lons: Vec<u8> = [-10.0f64, -9.7, -9.3, -9.0].into_iter().flat_map(f64::to_le_bytes).collect();
    store.insert(format!("{prefix}/lon/0"), lons);
}

#[tokio::test]
async fn cog_reader_takes_passthrough_and_matches_render_tile_byte_for_byte() {
    let tile = TileCoord { z: 12, x: 655, y: 1583 };
    let payload = b"\xFF\xD8\xFF\xE0\x00\x10JFIF_READER_PASSTHROUGH_871\xFF\xD9";
    let (store, cog) = make_aligned_jpeg_cog(tile, "mem://aligned_jpeg.tif", payload);
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::from_opened(Arc::clone(&ctx), Arc::clone(&cog));

    let tms = lookup_tms("WebMercatorQuad").unwrap();
    let geobox = GeoBox::from_tms_tile(tms, tile.z, tile.x, tile.y, Some(256)).unwrap();
    let plan = RenderPlan::new(
        RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [255.0, 255.0, 255.0],
        },
        TilerOutputFormat::Raster(OutputFormat::Jpeg { quality: 85 }),
    );

    let out = reader.render(&geobox, &plan).await.unwrap();
    assert_eq!(out.path, RenderPath::Passthrough);
    assert_eq!(out.content_type, "image/jpeg");
    assert_eq!(out.bytes.as_ref(), payload);
    assert_eq!(ctx.stats.passthrough_hits.load(Ordering::Relaxed), 1);
    assert_eq!(ctx.block_cache.hits.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.block_cache.misses.load(Ordering::Relaxed), 0);

    // Byte-identical to TilerContext::render_tile_with_ortho
    let direct = ctx
        .render_tile_with_ortho(
            &cog,
            &TileRequest {
                tile,
                tile_size: 256,
                bands: BandRequest::Rgb {
                    bands_1based: [1, 2, 3],
                    rescale_min: [0.0, 0.0, 0.0],
                    rescale_max: [255.0, 255.0, 255.0],
                },
                resample: ResampleMode::Bilinear,
                format: OutputFormat::Jpeg { quality: 85 },
                unscale: false,
            },
            &cogzilla_tiler::OrthoOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(out.bytes, direct);
}

#[tokio::test]
async fn cog_reader_styled_tiles_never_generic_and_byte_identical_to_render_tile() {
    let tile = TileCoord { z: 10, x: 163, y: 395 };
    let store = MemoryByteStore::new();
    store.insert("mem://scene3.tif", make_3band_3857_cog(tile));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(Arc::clone(&ctx), "mem://scene3.tif").await.unwrap();

    let tms = lookup_tms("WebMercatorQuad").unwrap();
    let geobox = GeoBox::from_tms_tile(tms, tile.z, tile.x, tile.y, Some(256)).unwrap();

    // 1. SingleBand
    let sb_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 300.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let sb_out = reader.render(&geobox, &sb_plan).await.unwrap();
    assert!(matches!(sb_out.path, RenderPath::FusedCpu | RenderPath::Gpu));
    let sb_direct = ctx
        .render_tile_with_ortho(
            &reader.cog,
            &TileRequest {
                tile,
                tile_size: 256,
                bands: BandRequest::Single {
                    band_1based: 1,
                    rescale: (0.0, 300.0),
                    colormap: ColormapName::Viridis,
                },
                resample: ResampleMode::Bilinear,
                format: OutputFormat::Png,
                unscale: false,
            },
            &cogzilla_tiler::OrthoOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(sb_out.bytes, sb_direct);

    // 2. RGB
    let rgb_plan = RenderPlan::new(
        RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [400.0, 400.0, 400.0],
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let rgb_out = reader.render(&geobox, &rgb_plan).await.unwrap();
    assert!(matches!(rgb_out.path, RenderPath::FusedCpu | RenderPath::Gpu));
    let rgb_direct = ctx
        .render_tile_with_ortho(
            &reader.cog,
            &TileRequest {
                tile,
                tile_size: 256,
                bands: BandRequest::Rgb {
                    bands_1based: [1, 2, 3],
                    rescale_min: [0.0, 0.0, 0.0],
                    rescale_max: [400.0, 400.0, 400.0],
                },
                resample: ResampleMode::Bilinear,
                format: OutputFormat::Png,
                unscale: false,
            },
            &cogzilla_tiler::OrthoOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(rgb_out.bytes, rgb_direct);

    // 3. ExprVm
    let prog = ExprProgram::compile("(b2 - b1) / (b2 + b1)").unwrap();
    let expr_plan = RenderPlan::new(
        RenderStyle::ExprVm {
            prog: prog.clone(),
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let expr_out = reader.render(&geobox, &expr_plan).await.unwrap();
    assert!(matches!(expr_out.path, RenderPath::FusedCpu | RenderPath::Gpu));
    let expr_direct = ctx
        .render_tile_with_ortho(
            &reader.cog,
            &TileRequest {
                tile,
                tile_size: 256,
                bands: BandRequest::CustomExpr {
                    prog,
                    rescale: (-1.0, 1.0),
                    colormap: ColormapName::Viridis,
                },
                resample: ResampleMode::Bilinear,
                format: OutputFormat::Png,
                unscale: false,
            },
            &cogzilla_tiler::OrthoOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(expr_out.bytes, expr_direct);

    // 4. DEM (Hillshade)
    let dem_alg = DemAlgorithm::Hillshade {
        azimuth_deg: 315.0,
        altitude_deg: 45.0,
        z_factor: 1.0,
    };
    let dem_plan = RenderPlan::new(
        RenderStyle::Dem {
            band_1based: 1,
            algorithm: dem_alg,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
            math: None,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let dem_out = reader.render(&geobox, &dem_plan).await.unwrap();
    assert!(matches!(dem_out.path, RenderPath::FusedCpu | RenderPath::Gpu));
    let dem_direct = ctx
        .render_tile_with_ortho(
            &reader.cog,
            &TileRequest {
                tile,
                tile_size: 256,
                bands: BandRequest::Dem {
                    band_1based: 1,
                    algorithm: dem_alg,
                    rescale: (0.0, 255.0),
                    colormap: ColormapName::Grayscale,
                    math: None,
                },
                resample: ResampleMode::Bilinear,
                format: OutputFormat::Png,
                unscale: false,
            },
            &cogzilla_tiler::OrthoOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(dem_out.bytes, dem_direct);

    // 5. ExprRgb on XYZ tile (falls through to fused CRS bbox, still never Generic!)
    let p1 = ExprProgram::compile("b1").unwrap();
    let p2 = ExprProgram::compile("b2").unwrap();
    let p3 = ExprProgram::compile("b3").unwrap();
    let expr_rgb_plan = RenderPlan::new(
        RenderStyle::ExprRgb {
            progs: [p1, p2, p3],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [400.0, 400.0, 400.0],
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let expr_rgb_out = reader.render(&geobox, &expr_rgb_plan).await.unwrap();
    assert!(matches!(expr_rgb_out.path, RenderPath::FusedCpu | RenderPath::Gpu));
}

#[tokio::test]
async fn multi_cog_reader_takes_fast_paths_and_passthrough_for_single_cog() {
    let tile = TileCoord { z: 10, x: 163, y: 395 };
    let tms = lookup_tms("WebMercatorQuad").unwrap();
    let geobox = GeoBox::from_tms_tile(tms, tile.z, tile.x, tile.y, Some(256)).unwrap();

    // 3 co-registered COGs -> FusedCpu or Gpu (never Generic)
    let store = MemoryByteStore::new();
    store.insert("mem://b1.tif", make_1band_3857_cog(tile, 10.0));
    store.insert("mem://b2.tif", make_1band_3857_cog(tile, 50.0));
    store.insert("mem://b3.tif", make_1band_3857_cog(tile, 90.0));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let cogs = vec![
        ctx.open_cog("mem://b1.tif").await.unwrap(),
        ctx.open_cog("mem://b2.tif").await.unwrap(),
        ctx.open_cog("mem://b3.tif").await.unwrap(),
    ];
    let reader = MultiCogReader::new(Arc::clone(&ctx), cogs);
    let plan = RenderPlan::new(
        RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [300.0, 300.0, 300.0],
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let out = reader.render(&geobox, &plan).await.unwrap();
    assert!(matches!(out.path, RenderPath::FusedCpu | RenderPath::Gpu));

    // Single aligned JPEG COG in MultiCogReader -> Passthrough
    let payload = b"\xFF\xD8\xFF\xE0\x00\x10JFIF_MULTICOG_PASSTHROUGH\xFF\xD9";
    let (jstore, jcog) = make_aligned_jpeg_cog(tile, "mem://j1.tif", payload);
    let jctx = Arc::new(TilerContext::new(jstore, 16 * 1024 * 1024));
    let jreader = MultiCogReader::new(jctx, vec![jcog]);
    let jplan = RenderPlan::new(
        RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [255.0, 255.0, 255.0],
        },
        TilerOutputFormat::Raster(OutputFormat::Jpeg { quality: 85 }),
    );
    let jout = jreader.render(&geobox, &jplan).await.unwrap();
    assert_eq!(jout.path, RenderPath::Passthrough);
    assert_eq!(jout.bytes.as_ref(), payload);
}

#[tokio::test]
async fn zarr_reader_takes_fused_or_gpu_path_never_generic() {
    let store = MemoryByteStore::new();
    insert_minimal_zarr_v2(&store, "mem://climate.zarr");
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = ctx
        .open_zarr("mem://climate.zarr", Some("temp"), None, &ZarrOpenOpts::default())
        .await
        .unwrap();
    let geobox = GeoBox::from_bbox(reader.info().bounds_wgs84, CrsModel::Geographic, 16, 16).unwrap();

    let plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (20.0, 40.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let out = reader.render(&geobox, &plan).await.unwrap();
    assert!(matches!(out.path, RenderPath::FusedCpu | RenderPath::Gpu));
    assert_eq!(out.content_type, "image/png");
    assert!(out.bytes.starts_with(b"\x89PNG"));
}

#[tokio::test]
async fn stac_reader_and_stac_multi_epoch_reader_render_paths() {
    let tile = TileCoord { z: 10, x: 163, y: 395 };
    let tms = lookup_tms("WebMercatorQuad").unwrap();
    let geobox = GeoBox::from_tms_tile(tms, tile.z, tile.x, tile.y, Some(256)).unwrap();

    // 1. StacReader with single-COG item -> FusedCpu / Gpu (never Generic)
    let store = MemoryByteStore::new();
    store.insert("mem://red.tif", make_1band_3857_cog(tile, 20.0));
    store.insert("mem://nir.tif", make_1band_3857_cog(tile, 80.0));
    let item_json = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "item-1",
        "bbox": [-123.0, 37.0, -122.0, 38.0],
        "geometry": null,
        "properties": { "datetime": "2024-06-01T00:00:00Z" },
        "assets": {
            "red": { "href": "mem://red.tif", "type": "image/tiff; application=geotiff" },
            "nir": { "href": "mem://nir.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    let item = Arc::new(stac_item_from_json(&item_json, "mem://item-1.json"));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let stac_reader = StacReader::from_item(
        Arc::clone(&ctx),
        Arc::clone(&item),
        &["red".to_string(), "nir".to_string()],
        None,
        None,
    )
    .await
    .unwrap();

    let prog = ExprProgram::compile("(b2 - b1) / (b2 + b1)").unwrap();
    let plan = RenderPlan::new(
        RenderStyle::ExprVm {
            prog,
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let out = stac_reader.render(&geobox, &plan).await.unwrap();
    assert!(matches!(out.path, RenderPath::FusedCpu | RenderPath::Gpu));
    assert!(out.bytes.starts_with(b"\x89PNG"));

    // 2. StacMultiEpochReader -> explicit Generic (render_via_read)
    let store2 = MemoryByteStore::new();
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    store2.insert("mem://t1.tif", make_const_wgs84_cog(bounds, 100.0));
    store2.insert("mem://t2.tif", make_const_wgs84_cog(bounds, 140.0));
    let mk_item = |id: &str, href: &str, dt: &str| {
        let v = serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": id,
            "bbox": bounds,
            "geometry": null,
            "properties": { "datetime": dt },
            "assets": { "b1": { "href": href, "type": "image/tiff; application=geotiff" } }
        });
        Arc::new(stac_item_from_json(&v, &format!("mem://{id}.json")))
    };
    let ctx2 = Arc::new(TilerContext::new(store2, 16 * 1024 * 1024));
    let multi_epoch = StacMultiEpochReader::from_items(
        ctx2,
        vec![
            mk_item("e1", "mem://t1.tif", "2024-01-01T00:00:00Z"),
            mk_item("e2", "mem://t2.tif", "2024-06-01T00:00:00Z"),
        ],
        &[AssetSpec::named("b1")],
        &[],
        Some("t2_b1 - t1_b1"),
        &[],
        None,
        true,
    )
    .await
    .unwrap();
    let gb2 = GeoBox::from_bbox(bounds, CrsModel::Geographic, 8, 8).unwrap();
    let ep_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let ep_out = multi_epoch.render(&gb2, &ep_plan).await.unwrap();
    assert_eq!(ep_out.path, RenderPath::Generic);
    assert!(ep_out.bytes.starts_with(b"\x89PNG"));
}

struct TimedTestCatalog {
    entries: Vec<(String, String)>,
}

impl SceneCatalog for TimedTestCatalog {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
        self.entries.iter().map(|(_, u)| u.clone()).collect()
    }

    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> Pin<Box<dyn std::future::Future<Output = Result<Vec<CatalogScene>, CatalogError>> + Send + 'a>>
    {
        let dt = q.datetime.clone();
        let matched: Vec<CatalogScene> = self
            .entries
            .iter()
            .filter(|(tag, _)| dt.as_deref().is_none_or(|d| d == tag))
            .map(|(_, uri)| {
                let mut assets = BTreeMap::new();
                assets.insert("data".into(), uri.clone());
                CatalogScene {
                    id: None,
                    collection: None,
                    bbox_wgs84: None,
                    assets,
                }
            })
            .collect();
        Box::pin(async move { Ok(matched) })
    }
}

#[tokio::test]
async fn mosaic_reader_fast_xyz_path_and_mosaic_diff_reader_explicit_path() {
    let tile = TileCoord { z: 10, x: 163, y: 395 };
    let tms = lookup_tms("WebMercatorQuad").unwrap();
    let geobox = GeoBox::from_tms_tile(tms, tile.z, tile.x, tile.y, Some(256)).unwrap();
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);

    let store = MemoryByteStore::new();
    store.insert("mem://m1.tif", make_1band_3857_cog(tile, 10.0));
    store.insert("mem://m2.tif", make_1band_3857_cog(tile, 80.0));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let catalog = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://m1.tif".into(),
            bbox_3857: [min_x, min_y, max_x, max_y],
            priority: 1,
        },
        SceneEntry {
            uri: "mem://m2.tif".into(),
            bbox_3857: [min_x, min_y, max_x, max_y],
            priority: 2,
        },
    ]));

    // 1. MosaicReader with Selection::First on XYZ tile -> FusedCpu / Gpu (never Generic!)
    let query = MosaicQuery {
        pixel_selection: Selection::First,
        ..MosaicQuery::default()
    };
    let mosaic = MosaicReader::new(Arc::clone(&ctx), Arc::clone(&catalog), query.clone());
    let plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let out = mosaic.render(&geobox, &plan).await.unwrap();
    assert!(matches!(out.path, RenderPath::FusedCpu | RenderPath::Gpu));
    assert!(out.bytes.starts_with(b"\x89PNG"));

    // 2. MosaicDiffReader -> explicit Generic (render_via_read)
    let bounds_wgs = [-10.0, 40.0, -9.0, 41.0];
    let store_diff = MemoryByteStore::new();
    store_diff.insert("mem://d1.tif", make_const_wgs84_cog(bounds_wgs, 10.0));
    store_diff.insert("mem://d2.tif", make_const_wgs84_cog(bounds_wgs, 60.0));
    let ctx_diff = Arc::new(TilerContext::new(store_diff, 16 * 1024 * 1024));
    let cat_diff = Arc::new(TimedTestCatalog {
        entries: vec![
            ("2024-01".into(), "mem://d1.tif".into()),
            ("2024-06".into(), "mem://d2.tif".into()),
        ],
    });
    let diff = MosaicDiffReader::new(
        ctx_diff,
        cat_diff,
        MosaicQuery {
            pixel_selection: Selection::First,
            assets: vec!["data".into()],
            ..MosaicQuery::default()
        },
        vec![
            MosaicWindowSpec::new("2024-01", Selection::First),
            MosaicWindowSpec::new("2024-06", Selection::First),
        ],
        "t2_b1 - t1_b1",
    )
    .unwrap();
    let gb_diff = GeoBox::from_bbox(bounds_wgs, CrsModel::Geographic, 8, 8).unwrap();
    let diff_out = diff.render(&gb_diff, &plan).await.unwrap();
    assert_eq!(diff_out.path, RenderPath::Generic);
    assert!(diff_out.bytes.starts_with(b"\x89PNG"));
}
