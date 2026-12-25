use super::*;
use crate::test_support::{band_style, open_mem_cog, rgb_style};
use cogzilla_kernel::ResampleMode;
use std::sync::atomic::Ordering;

use crate::bbox::{BboxRenderRequest, render_bbox_with_request};
use cogzilla_io::MemoryByteStore;
use cogzilla_proj::tile_bounds_3857;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

#[tokio::test]
async fn bilinear_identity_utm_i16_3017() {
    // Rasterio bilinear reprojection to the source transform preserves every sample.
    let src: [i16; 16] = [
        2103, 821, 66, -1382, -300, 0, 100, 500, 12, -900, 37, 800, -22, 73, 400, -1000,
    ];
    let (x, y) = (611_335.5, 5_157_500.0);
    for res in [0.5, 10.0] {
        let bounds = [x, y - 4.0 * res, x + 4.0 * res, y];
        let store = MemoryByteStore::new();
        store.insert(
            "mem://utm.tif",
            GeoTiffBuilder::new(4, 4)
                .bounds(bounds)
                .epsg(32633)
                .build_typed_f64(SampleType::Int16, 1, &src.map(f64::from)),
        );
        let ctx = Arc::new(TilerContext::new(store, 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://utm.tif").await.unwrap();
        let grid = GeoBox::from_bbox_epsg(bounds, 32633, 4, 4).unwrap();
        let info = reader.try_info().unwrap();
        assert_eq!(info.sample_type, SampleType::Int16);
        assert_eq!(info.native_affine, Some(grid.affine));
        let opts = ReadOpts {
            resample: ResampleMode::Bilinear,
            ..Default::default()
        };
        let buf = reader.read(&grid, &opts).await.unwrap();
        assert!(buf.mask().is_all_valid());
        assert_eq!(buf.band_to_f32(0).unwrap(), src.map(f32::from), "{res} m");
    }
}

fn make_3857_tile_cog_bytes(tc: TileCoord, nodata: Option<f64>) -> Vec<u8> {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tc).to_array();
    GeoTiffBuilder::new(64, 64)
        .bounds([min_x, min_y, max_x, max_y])
        .epsg(3857)
        .nodata(nodata)
        .build_f32_fn(1, |_, x, y| {
            if x < 16 && y < 16 {
                nodata.map(|nd| nd as f32).unwrap_or(0.0)
            } else {
                (x as f32) * 3.25 + (y as f32) * 1.75 + 12.5
            }
        })
}

#[tokio::test]
async fn nodata_matching_file_stays_on_xyz_fast_path_and_matches_none() {
    let tc = TileCoord::new(6, 33, 24);
    let store = MemoryByteStore::new();
    store.insert("mem://nd.tif", make_3857_tile_cog_bytes(tc, Some(-9999.0)));
    store.insert("mem://plain.tif", make_3857_tile_cog_bytes(tc, None));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader_nd = CogReader::open(Arc::clone(&ctx), "mem://nd.tif")
        .await
        .unwrap();
    let reader_plain = CogReader::open(Arc::clone(&ctx), "mem://plain.tif")
        .await
        .unwrap();

    assert_eq!(
        normalize_nodata_override(&reader_nd.cog, Some(-9999.0)),
        None
    );
    assert_eq!(
        normalize_nodata_override(&reader_nd.cog, Some(0.0)),
        Some(0.0)
    );
    assert_eq!(
        normalize_nodata_override(&reader_plain.cog, Some(f64::NAN)),
        None
    );
    assert_eq!(
        normalize_nodata_override(&reader_plain.cog, Some(0.0)),
        Some(0.0)
    );

    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let geobox = GeoBox::from_tms_tile(tms, tc.z, tc.x, tc.y, Some(256)).unwrap();
    assert_eq!(match_webmercator_xyz_tile(&geobox), Some(tc));

    let base_plan = RenderPlan {
        style: band_style(1, (0.0, 400.0), ColormapName::Viridis),
        format: TilerOutputFormat::Raster(OutputFormat::Png),
        resample: ResampleMode::Bilinear,
        unscale: false,
        nodata_override: None,
        return_mask: true,
        buffer_px: 0,
        custom_colormap: None,
        custom_algorithm: None,
        color_formula: None,
        ortho: OrthoOptions::default(),
    };

    let served_0 = ctx.stats.tiles_served.load(Ordering::Relaxed);
    let out_none = reader_nd.render(&geobox, &base_plan).await.unwrap();
    let served_1 = ctx.stats.tiles_served.load(Ordering::Relaxed);
    assert_eq!(served_1, served_0 + 1, "nodata=None must hit XYZ fast path");

    let mut same_plan = base_plan.clone();
    same_plan.nodata_override = Some(-9999.0);
    let out_same = reader_nd.render(&geobox, &same_plan).await.unwrap();
    let served_2 = ctx.stats.tiles_served.load(Ordering::Relaxed);
    assert_eq!(
        served_2,
        served_1 + 1,
        "nodata=<file's nodata> must stay on XYZ fast path"
    );
    assert_eq!(out_same.path, out_none.path);
    assert!(matches!(
        out_same.path,
        RenderPath::FusedCpu | RenderPath::Gpu | RenderPath::Passthrough
    ));
    assert_eq!(out_same.bytes, out_none.bytes);
}

#[tokio::test]
async fn read_xyz_fused_fast_path_bit_identical_to_crs_bbox() {
    let tc = TileCoord::new(6, 33, 24);
    let store = MemoryByteStore::new();
    store.insert(
        "mem://xyz_read.tif",
        make_3857_tile_cog_bytes(tc, Some(-9999.0)),
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(Arc::clone(&ctx), "mem://xyz_read.tif")
        .await
        .unwrap();

    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let geobox = GeoBox::from_tms_tile(tms, tc.z, tc.x, tc.y, Some(256)).unwrap();
    let bbox = geobox.bounds();
    let pixels = (geobox.width as usize) * (geobox.height as usize);

    for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
        for (bands, nodata_override) in [
            (BandSelection::All, None),
            (BandSelection::Indices(vec![1]), None),
            (BandSelection::Indices(vec![1]), Some(-9999.0)),
        ] {
            let opts = ReadOpts {
                bands,
                resample,
                unscale: false,
                nodata_override,
                return_mask: true,
                ortho: OrthoOptions::default(),
            };
            let served_before = ctx.stats.tiles_served.load(Ordering::Relaxed);
            let fast_buf = reader.read(&geobox, &opts).await.unwrap();
            let served_after = ctx.stats.tiles_served.load(Ordering::Relaxed);
            assert_eq!(
                served_after,
                served_before + 1,
                "CogReader::read on XYZ tile must take fused tile fast path ({resample:?})"
            );

            let style = band_style(1, (0.0, 1.0), ColormapName::Grayscale);
            let bbox_raw = render_bbox_with_request(
                &ctx,
                std::slice::from_ref(&reader.cog),
                &BboxRenderRequest::new(
                    bbox,
                    geobox.width,
                    geobox.height,
                    &style,
                    OutputFormat::RawF32,
                )
                .dst_crs(&geobox.crs)
                .resample(resample)
                .return_mask(true),
            )
            .await
            .unwrap();
            let (expected_slab, expected_mask) =
                raw_f32_bytes_to_contiguous_slab(&bbox_raw, 1, pixels, true).unwrap();

            let RasterStorage::ContiguousChw {
                bands: got_bands,
                data: RasterPlanes::F32(ref got_slab),
            } = fast_buf.storage
            else {
                panic!("expected ContiguousChw F32 storage");
            };
            assert_eq!(got_bands, 1);
            assert_eq!(fast_buf.mask, expected_mask);
            let got_vals = got_slab.as_slice();
            let exp_vals = expected_slab.as_slice();
            assert_eq!(got_vals.len(), exp_vals.len());
            for (i, (&g, &e)) in got_vals.iter().zip(exp_vals.iter()).enumerate() {
                if g.is_nan() && e.is_nan() {
                    continue;
                }
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "pixel {i} mismatch for {resample:?}: got {g} vs expected {e}"
                );
            }
        }
    }
}

#[tokio::test]
async fn auto_format_zero_decode_jpeg_passthrough_matches_explicit_jpeg_and_guards_edge_cases() {
    use cogzilla_raster::Affine2D;
    use cogzilla_tiff::{Compression, IfdMeta};

    let tile = TileCoord::new(12, 655, 1583);
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let tile_size = 256u32;
    let res_x = (max_x - min_x) / tile_size as f64;
    let res_y = (max_y - min_y) / tile_size as f64;
    // Anchor COG 1 tile west and 1 tile north so `tile` maps 1:1 to internal tile (1, 1) (index 3).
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
    let payload = b"\xFF\xD8\xFF\xE0\x00\x10JFIF_AUTO_PASSTHROUGH_PAYLOAD\xFF\xD9";
    let base_ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(tile_size * 2, tile_size * 2)
        .tile_size(tile_size, tile_size)
        .bands(3)
        .compression(Compression::Jpeg)
        .photometric(6)
        .pixel_to_crs(pixel_to_crs)
        .offsets_and_counts(vec![0, 0, 0, 0], vec![0, 0, 0, payload.len() as u32])
        .build();

    let make_index = |ifd: IfdMeta, nodata: Option<f32>| {
        let mut b = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd).epsg(3857);
        if let Some(nd) = nodata {
            b = b.nodata(f64::from(nd));
        }
        let mut idx = b.build();
        idx.nodata_i64 = nodata.and_then(|v| cogzilla_raster::exact_i64_from_f64(f64::from(v)));
        idx.nodata_u64 = nodata.and_then(|v| cogzilla_raster::exact_u64_from_f64(f64::from(v)));
        idx
    };

    let store = MemoryByteStore::new();
    store.insert("mem://auto_passthrough.tif", payload.to_vec());
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let cog = Arc::new(OpenedCog::from_index(
        1001,
        "mem://auto_passthrough.tif",
        make_index(base_ifd.clone(), None),
    ));
    let reader = CogReader::from_opened(Arc::clone(&ctx), cog);

    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let geobox = GeoBox::from_tms_tile(tms, tile.z, tile.x, tile.y, Some(tile_size)).unwrap();
    let identity_rgb = rgb_style([1, 2, 3], [0.0, 0.0, 0.0], [255.0, 255.0, 255.0]);
    let auto_plan = RenderPlan {
        style: identity_rgb.clone(),
        format: TilerOutputFormat::Auto,
        resample: ResampleMode::Bilinear,
        unscale: false,
        nodata_override: None,
        return_mask: true,
        buffer_px: 0,
        custom_colormap: None,
        custom_algorithm: None,
        color_formula: None,
        ortho: OrthoOptions::default(),
    };
    let jpeg_plan = RenderPlan {
        format: TilerOutputFormat::Raster(OutputFormat::Jpeg { quality: 85 }),
        ..auto_plan.clone()
    };

    let out_auto = reader.render(&geobox, &auto_plan).await.unwrap();
    let out_jpeg = reader.render(&geobox, &jpeg_plan).await.unwrap();

    assert_eq!(out_auto.path, RenderPath::Passthrough);
    assert_eq!(out_auto.content_type, "image/jpeg");
    assert_eq!(out_auto.bytes.as_ref(), payload);
    assert_eq!(out_auto.bytes, out_jpeg.bytes);
    assert_eq!(ctx.stats.passthrough_hits.load(Ordering::Relaxed), 2);
    assert_eq!(ctx.block_cache.hits.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.block_cache.misses.load(Ordering::Relaxed), 0);

    // Guard 1: sparse empty internal tile (tile (0, 0) has byte_count=0) must NOT passthrough under Auto.
    let sparse_geobox =
        GeoBox::from_tms_tile(tms, tile.z, tile.x - 1, tile.y - 1, Some(tile_size)).unwrap();
    assert!(
        reader
            .try_auto_jpeg_passthrough(&sparse_geobox, &auto_plan)
            .await
            .unwrap()
            .is_none(),
        "sparse empty tile must not passthrough as opaque JPEG under Auto"
    );

    // Guard 2: partial-edge tile (raster height clipped short of full tile) must NOT passthrough.
    let mut partial_ifd = base_ifd.clone();
    partial_ifd.height = tile_size * 2 - 10;
    let partial_reader = CogReader::from_opened(
        Arc::clone(&ctx),
        Arc::new(OpenedCog::from_index(
            1002,
            "mem://auto_passthrough.tif",
            make_index(partial_ifd, None),
        )),
    );
    assert!(
        partial_reader
            .try_auto_jpeg_passthrough(&geobox, &auto_plan)
            .await
            .unwrap()
            .is_none(),
        "partial-edge tile must not passthrough under Auto"
    );

    // Guard 3: COG with nodata set must NOT passthrough.
    let nodata_reader = CogReader::from_opened(
        Arc::clone(&ctx),
        Arc::new(OpenedCog::from_index(
            1003,
            "mem://auto_passthrough.tif",
            make_index(base_ifd.clone(), Some(0.0)),
        )),
    );
    assert!(
        nodata_reader
            .try_auto_jpeg_passthrough(&geobox, &auto_plan)
            .await
            .unwrap()
            .is_none(),
        "COG with nodata must not passthrough under Auto"
    );

    // Guard 4: color_formula or non-identity rescale must NOT passthrough.
    let mut formula_plan = auto_plan.clone();
    formula_plan.color_formula = Some(
        "gamma RGB 1.5"
            .parse::<cogzilla_kernel::ColorFormula>()
            .unwrap(),
    );
    assert!(
        reader
            .try_auto_jpeg_passthrough(&geobox, &formula_plan)
            .await
            .unwrap()
            .is_none(),
        "color_formula must disable Auto JPEG passthrough"
    );
    let mut rescaled_plan = auto_plan;
    rescaled_plan.style = rgb_style([1, 2, 3], [10.0, 10.0, 10.0], [240.0, 240.0, 240.0]);
    assert!(
        reader
            .try_auto_jpeg_passthrough(&geobox, &rescaled_plan)
            .await
            .unwrap()
            .is_none(),
        "rescaled RGB must disable Auto JPEG passthrough"
    );
}

#[test]
fn cog_reader_info_populates_crs_for_projected_geographic_utm_and_ungeoreferenced() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::{Affine2D, SampleType};
    use cogzilla_tiff::GeoKeys;

    let make_reader = |id: u64, is_georeferenced: bool, geo_keys: GeoKeys| {
        let pixel_to_crs = Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -10.0,
            f: 4_500_000.0,
        };
        let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(64, 64)
            .sample_type(SampleType::Float32)
            .pixel_to_crs(pixel_to_crs)
            .build();
        let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
            .geo_keys(geo_keys)
            .georeferenced(is_georeferenced)
            .build();
        let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 1024 * 1024));
        let cog = Arc::new(OpenedCog::from_index(id, "mem://crs_test.tif", index));
        CogReader::from_opened(ctx, cog)
    };

    // EPSG:3857 (Web Mercator)
    let r_3857 = make_reader(2001, true, {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(1);
        gk.projected_cs_type = Some(3857);
        gk
    });
    assert_eq!(r_3857.info().crs, Some(CrsModel::WEB_MERCATOR));

    // EPSG:4326 (WGS84 Geographic)
    let r_4326 = make_reader(2002, true, {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(2);
        gk.geographic_type = Some(4326);
        gk
    });
    assert_eq!(r_4326.info().crs, Some(CrsModel::WGS84));

    // EPSG:32632 (WGS84 / UTM zone 32N)
    let r_utm = make_reader(2003, true, {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(1);
        gk.projected_cs_type = Some(32632);
        gk
    });
    assert!(
        matches!(
            r_utm.info().crs.as_ref().map(|c| c.projection()),
            Some(cogzilla_proj::Projection::TransverseMercator(_))
        ),
        "expected TransverseMercator for EPSG:32632, got {:?}",
        r_utm.info().crs
    );

    // Ungeoreferenced COG -> crs is None
    let r_none = make_reader(2004, false, GeoKeys::default());
    assert_eq!(r_none.info().crs, None);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn statistics_categorical_preserves_categories_and_histogram() {
    let w = 4u32;
    let h = 4u32;
    // 4x4 uint8 raster with categories: 1 (x6), 2 (x6), 3 (x4)
    let data: Vec<u8> = vec![
        1, 1, 1, 1, //
        1, 1, 2, 2, //
        2, 2, 2, 2, //
        3, 3, 3, 3, //
    ];
    let bytes = GeoTiffBuilder::new(w, h)
        .bounds([0.0, 0.0, 4.0, 4.0])
        .build_u8_planes(&[data]);
    let store = MemoryByteStore::new();
    store.insert("mem://cat.tif", bytes);
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://cat.tif").await.unwrap();

    let mut opts = DatasetStatsOpts::default();
    opts.stats.categorical = true;

    let stats = reader.statistics(&opts).await.unwrap();
    let b1 = stats.bands.get("b1").expect("b1 stats present");

    let cats = b1
        .categories
        .as_ref()
        .expect("categories must be preserved when categorical=true");
    assert_eq!(cats.get("1").and_then(|v| v.as_u64()), Some(6));
    assert_eq!(cats.get("2").and_then(|v| v.as_u64()), Some(6));
    assert_eq!(cats.get("3").and_then(|v| v.as_u64()), Some(4));
    assert!(
        matches!(b1.histogram, cogzilla_zonal::BandHistogram::Categorical(_)),
        "expected categorical histogram, got {:?}",
        b1.histogram
    );

    // Verify parity with direct JSON statistics output (GET /cog/statistics?categorical=true).
    let direct_json = compute_statistics_with_options_and_ortho(
        &reader.ctx,
        &reader.cog,
        opts.max_size,
        None,
        opts.unscale,
        None,
        &opts.stats,
        &opts.ortho,
    )
    .await
    .unwrap();
    assert_eq!(
        b1.to_json().get("categories"),
        direct_json["b1"].get("categories")
    );
    assert_eq!(
        b1.to_json().get("histogram"),
        direct_json["b1"].get("histogram")
    );
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn statistics_nodata_override_replaces_declared_file_nodata() {
    let w = 4u32;
    let h = 4u32;
    // File declares nodata = -9999.0.
    // Pixels: 4x (-9999.0), 4x (0.0), 4x (10.0), 4x (20.0).
    let vals: [f32; 16] = [
        -9999.0, -9999.0, -9999.0, -9999.0, //
        0.0, 0.0, 0.0, 0.0, //
        10.0, 10.0, 10.0, 10.0, //
        20.0, 20.0, 20.0, 20.0, //
    ];
    let bytes = GeoTiffBuilder::new(w, h)
        .bounds([0.0, 0.0, 4.0, 4.0])
        .nodata(Some(-9999.0))
        .build_f32_planes(&[vals.to_vec()]);
    let store = MemoryByteStore::new();
    store.insert("mem://nd_override.tif", bytes);
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://nd_override.tif").await.unwrap();

    // Without override: -9999.0 is masked (4 masked, 12 valid: 0, 10, 20).
    let base = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .unwrap();
    let base_json = base.bands["b1"].to_json();
    assert_eq!(base_json["valid_pixels"].as_u64(), Some(12));
    assert_eq!(base_json["masked_pixels"].as_u64(), Some(4));
    assert_eq!(base_json["min"].as_f64(), Some(0.0));

    // With nodata_override = Some(0.0): 0.0 replaces -9999.0 as nodata
    // (matching GET /cog/statistics?nodata=0 via with_nodata).
    // So 0.0 is masked (4 masked) and -9999.0 is valid (12 valid, min == -9999.0).
    let opts = DatasetStatsOpts {
        nodata_override: Some(0.0),
        ..Default::default()
    };
    let overridden = reader.statistics(&opts).await.unwrap();
    let ov_json = overridden.bands["b1"].to_json();
    assert_eq!(ov_json["valid_pixels"].as_u64(), Some(12));
    assert_eq!(ov_json["masked_pixels"].as_u64(), Some(4));
    assert_eq!(ov_json["min"].as_f64(), Some(-9999.0));
    assert_eq!(ov_json["max"].as_f64(), Some(20.0));

    // Exact parity with server path (`with_nodata` + `compute_statistics_with_options_and_ortho`).
    let server_cog = reader.ctx.with_nodata(&reader.cog, Some(0.0));
    let server_json = compute_statistics_with_options_and_ortho(
        &reader.ctx,
        &server_cog,
        opts.max_size,
        None,
        opts.unscale,
        None,
        &opts.stats,
        &opts.ortho,
    )
    .await
    .unwrap();
    assert_eq!(ov_json["valid_pixels"], server_json["b1"]["valid_pixels"]);
    assert_eq!(ov_json["masked_pixels"], server_json["b1"]["masked_pixels"]);
    assert_eq!(ov_json["min"], server_json["b1"]["min"]);
    assert_eq!(ov_json["max"], server_json["b1"]["max"]);
    assert_eq!(ov_json["sum"], server_json["b1"]["sum"]);
}

#[test]
fn try_info_reports_explicit_errors_for_unsupported_crs_and_missing_bounds() {
    let make_cog = |id: u64, is_georeferenced: bool, geo_keys: cogzilla_tiff::GeoKeys| {
        let pixel_to_crs = cogzilla_tiff::Affine2D::from_gdal([10.0, 0.5, 0.0, 20.0, 0.0, -0.5]);
        let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(16, 16)
            .pixel_to_crs(pixel_to_crs)
            .default_tile_byte_count(256)
            .build();
        let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
            .geo_keys(geo_keys)
            .georeferenced(is_georeferenced)
            .build();
        Arc::new(OpenedCog::from_index(id, "mem://try_info.tif", index))
    };

    let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 1024 * 1024));

    // 1. Valid EPSG:4326 COG -> Ok with exact bounds and Geographic CRS.
    let ok_cog = make_cog(3001, true, {
        let mut gk = cogzilla_tiff::GeoKeys::default();
        gk.model_type = Some(2);
        gk.geographic_type = Some(4326);
        gk
    });
    let ok_reader = CogReader::from_opened(Arc::clone(&ctx), ok_cog);
    let ok_info = ok_reader.try_info().expect("valid COG try_info");
    assert_eq!(ok_info.crs, Some(CrsModel::WGS84));
    assert_eq!(ok_info.bounds_wgs84, [10.0, 12.0, 18.0, 20.0]);

    // 2. Ungeoreferenced COG -> explicit BadRequest error (never silent [-180, -90, 180, 90]).
    let ungeo_cog = make_cog(3002, false, cogzilla_tiff::GeoKeys::default());
    let ungeo_reader = CogReader::from_opened(Arc::clone(&ctx), Arc::clone(&ungeo_cog));
    let ungeo_err = ungeo_reader
        .try_info()
        .expect_err("ungeoreferenced COG try_info must fail");
    assert!(
        matches!(ungeo_err, TilerError::BadRequest(_)),
        "expected BadRequest for ungeoreferenced COG, got {ungeo_err:?}"
    );

    // 3. Unsupported CRS code -> explicit Proj error (never silent EPSG:4326).
    let bad_crs_cog = make_cog(3003, true, {
        let mut gk = cogzilla_tiff::GeoKeys::default();
        gk.model_type = Some(1);
        gk.projected_cs_type = Some(65000);
        gk
    });
    let bad_crs_reader = CogReader::from_opened(Arc::clone(&ctx), Arc::clone(&bad_crs_cog));
    let crs_err = bad_crs_reader
        .try_info()
        .expect_err("unsupported CRS try_info must fail");
    assert!(
        matches!(crs_err, TilerError::Proj(_)),
        "expected Proj error for unsupported EPSG, got {crs_err:?}"
    );

    // 4. MultiCogReader::try_info propagates the same explicit errors.
    let multi_empty = crate::MultiCogReader::new(Arc::clone(&ctx), vec![]);
    assert!(matches!(
        multi_empty.try_info(),
        Err(TilerError::BadRequest(_))
    ));

    let multi_ungeo = crate::MultiCogReader::new(Arc::clone(&ctx), vec![ungeo_cog]);
    assert!(matches!(
        multi_ungeo.try_info(),
        Err(TilerError::BadRequest(_))
    ));

    let multi_bad_crs = crate::MultiCogReader::new(ctx, vec![bad_crs_cog]);
    assert!(matches!(multi_bad_crs.try_info(), Err(TilerError::Proj(_))));
}

fn make_2band_wgs84_cog_bytes(w: u32, h: u32, nodata: Option<&str>) -> Vec<u8> {
    let nd_f64 = nodata.map(|s| s.parse::<f64>().expect("numeric nodata"));
    GeoTiffBuilder::new(w, h)
        .bounds([0.0, 0.0, w as f64, h as f64])
        .nodata(nd_f64)
        .build_f32_fn(2, |band, x, y| {
            if nodata.is_some() && x == 0 && y == 0 {
                -9999.0f32
            } else {
                (band as f32) * 100.0 + (y * 10 + x) as f32
            }
        })
}

#[tokio::test]
async fn cog_reader_open_valid_invalid_truncated_and_missing() {
    let valid_bytes = make_2band_wgs84_cog_bytes(8, 8, None);
    let truncated = valid_bytes[..valid_bytes.len().min(32)].to_vec();

    let store = MemoryByteStore::new();
    store.insert("mem://valid.tif", valid_bytes);
    store.insert("mem://garbage.tif", b"not a valid geotiff header".to_vec());
    store.insert("mem://truncated.tif", truncated);
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));

    // Valid GeoTIFF opens cleanly
    let reader = CogReader::open(ctx.clone(), "mem://valid.tif")
        .await
        .unwrap();
    assert_eq!(reader.info().width, 8);

    // Missing object fails
    assert!(
        CogReader::open(ctx.clone(), "mem://does_not_exist.tif")
            .await
            .is_err()
    );

    // Invalid/garbage bytes fail
    assert!(
        CogReader::open(ctx.clone(), "mem://garbage.tif")
            .await
            .is_err()
    );

    // Truncated bytes fail
    assert!(CogReader::open(ctx, "mem://truncated.tif").await.is_err());
}

#[tokio::test]
async fn cog_reader_info_reports_dimensions_bounds_nodata_and_zoom_range() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://info.tif",
        make_2band_wgs84_cog_bytes(8, 8, Some("-9999")),
    );
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://info.tif").await.unwrap();

    let info = reader.info();
    assert_eq!(info.width, 8);
    assert_eq!(info.height, 8);
    assert_eq!(info.band_count, 2);
    assert_eq!(info.sample_type, SampleType::Float32);
    assert_eq!(info.nodata, Some(-9999.0));
    assert_eq!(info.crs, Some(CrsModel::WGS84));
    assert!(info.minzoom <= info.maxzoom);
    assert!((info.bounds_wgs84[0] - 0.0).abs() < 1e-6);
    assert!((info.bounds_wgs84[1] - 0.0).abs() < 1e-6);
    assert!((info.bounds_wgs84[2] - 8.0).abs() < 1e-6);
    assert!((info.bounds_wgs84[3] - 8.0).abs() < 1e-6);
}

#[tokio::test]
async fn cog_reader_read_windowing_and_band_subsetting() {
    let store = MemoryByteStore::new();
    store.insert("mem://win.tif", make_2band_wgs84_cog_bytes(8, 8, None));
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://win.tif").await.unwrap();

    // Full-extent 8x8 read
    let full_box = GeoBox::from_bbox([0.0, 0.0, 8.0, 8.0], CrsModel::WGS84, 8, 8).unwrap();
    let full = reader.read(&full_box, &ReadOpts::default()).await.unwrap();
    assert_eq!((full.bands(), full.height(), full.width()), (2, 8, 8));
    let b0 = full.band_f32_slice(0).expect("f32 band 0");
    let b1 = full.band_f32_slice(1).expect("f32 band 1");
    assert!((b0[0] - 0.0).abs() < 1e-5);
    assert!((b1[0] - 100.0).abs() < 1e-5);
    assert!((b0[7 * 8 + 7] - 77.0).abs() < 1e-5);
    assert!((b1[7 * 8 + 7] - 177.0).abs() < 1e-5);

    // Sub-window [2, 2, 6, 6] at 4x4 with band 2 only
    let sub_box = GeoBox::from_bbox([2.0, 2.0, 6.0, 6.0], CrsModel::WGS84, 4, 4).unwrap();
    let opts = ReadOpts {
        bands: BandSelection::Indices(vec![2]),
        ..ReadOpts::default()
    };
    let sub = reader.read(&sub_box, &opts).await.unwrap();
    assert_eq!((sub.bands(), sub.height(), sub.width()), (1, 4, 4));
    let sub_b0 = sub.band_f32_slice(0).expect("f32 sub band 0");
    // Top-left of [2, 2, 6, 6] is lon=2.5, lat=5.5 => col=2, row=2 => band 2 = 122.0
    assert!((sub_b0[0] - 122.0).abs() < 1e-5, "got {}", sub_b0[0]);
    // Bottom-right of [2, 2, 6, 6] is lon=5.5, lat=2.5 => col=5, row=5 => band 2 = 155.0
    assert!((sub_b0[15] - 155.0).abs() < 1e-5, "got {}", sub_b0[15]);
}

#[tokio::test]
async fn cog_reader_point_in_bounds_out_of_bounds_and_nodata() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://pt.tif",
        make_2band_wgs84_cog_bytes(8, 8, Some("-9999")),
    );
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://pt.tif").await.unwrap();

    // In-bounds pixel (col=3, row=2) -> lon=3.5, lat=5.5 -> band1=23.0, band2=123.0
    let pt = reader.point(3.5, 5.5, &PointOpts::default()).await.unwrap();
    assert_eq!(pt.values.len(), 2);
    assert!((pt.values[0].unwrap() - 23.0).abs() < 1e-5);
    assert!((pt.values[1].unwrap() - 123.0).abs() < 1e-5);

    // Nodata pixel (col=0, row=0) -> lon=0.5, lat=7.5 -> masked as None
    let nd_pt = reader.point(0.5, 7.5, &PointOpts::default()).await.unwrap();
    assert_eq!(nd_pt.values, vec![None, None]);

    // Out-of-bounds point returns NotFound
    let oob = reader.point(50.0, 50.0, &PointOpts::default()).await;
    assert!(
        matches!(oob, Err(TilerError::OutOfBounds(_))),
        "got {oob:?}"
    );

    // Non-finite longitude returns NotFound
    let bad_lon = reader.point(f64::NAN, 4.0, &PointOpts::default()).await;
    assert!(
        matches!(bad_lon, Err(TilerError::OutOfBounds(_))),
        "got {bad_lon:?}"
    );
}

#[tokio::test]
async fn wide_nodata_is_exact_in_single_and_multi_cog_metadata() {
    let store = MemoryByteStore::new();
    let nd = 16_777_217.0;
    store.insert(
        "mem://wide.tif",
        GeoTiffBuilder::new(2, 1).nodata(Some(nd)).build_typed_f64(
            SampleType::Uint32,
            1,
            &[nd - 1.0, nd],
        ),
    );
    let ctx = Arc::new(TilerContext::new(store, 1 << 20));
    let reader = CogReader::open(ctx.clone(), "mem://wide.tif")
        .await
        .unwrap();
    let multi = crate::MultiCogReader::new(ctx, vec![reader.cog.clone()]);
    let grid = GeoBox::from_bbox([0., 0., 2., 1.], CrsModel::WGS84, 2, 1).unwrap();
    for nodata_override in [Some(nd - 1.0), None] {
        let opts = ReadOpts {
            nodata_override,
            resample: ResampleMode::Nearest,
            ..Default::default()
        };
        let single = reader.read(&grid, &opts).await.unwrap();
        let stack = multi.read(&grid, &opts).await.unwrap();
        for buf in [single, stack] {
            assert_eq!(buf.band_meta()[0].nodata, nodata_override.or(Some(nd)));
            let expected = if nodata_override.is_some() {
                [0, 255]
            } else {
                [255, 0]
            };
            assert_eq!(buf.mask().to_alpha_vec(2), expected);
        }
    }
    assert_eq!(reader.try_info().unwrap().nodata, Some(nd));
    assert_eq!(multi.try_info().unwrap().nodata, Some(nd));
}

#[tokio::test]
async fn nearest_preview_ceil_preserves_both_rows() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://preview.tif",
        GeoTiffBuilder::new(3, 2).build_typed_f64(SampleType::Uint8, 1, &[0., 1., 2., 3., 4., 5.]),
    );
    let ctx = Arc::new(TilerContext::new(store, 1 << 20));
    let reader = CogReader::open(ctx, "mem://preview.tif").await.unwrap();
    let mut info = reader.try_info().unwrap();
    let preview = crate::plan::Target::preview(2);
    let grid = preview.geobox(|| Ok(info.clone())).unwrap();
    assert_eq!((grid.width, grid.height), (2, 2));
    assert_eq!(grid.bounds(), info.bounds_wgs84);
    info.native_affine = None;
    assert_eq!(preview.geobox(|| Ok(info)).unwrap(), grid);
    let opts = ReadOpts {
        resample: ResampleMode::Nearest,
        ..Default::default()
    };
    let buf = reader.read(&grid, &opts).await.unwrap();
    assert_eq!(buf.band_f32_slice(0).unwrap(), [0., 2., 3., 5.]);
}

#[tokio::test]
async fn read_band_meta_tracks_effective_nodata_without_mutating_source() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://bands.tif",
        make_2band_wgs84_cog_bytes(2, 1, Some("-9999")),
    );
    let ctx = Arc::new(TilerContext::new(store, 1 << 20));
    let reader = CogReader::open(ctx, "mem://bands.tif").await.unwrap();
    let grid = GeoBox::from_bbox([0., 0., 2., 1.], CrsModel::WGS84, 2, 1).unwrap();
    for nodata_override in [Some(1.), Some(16_777_217.), None] {
        let opts = ReadOpts {
            nodata_override,
            resample: ResampleMode::Nearest,
            ..Default::default()
        };
        let buf = reader.read(&grid, &opts).await.unwrap();
        assert_eq!(buf.band_meta().len(), 2);
        for meta in buf.band_meta() {
            assert_eq!(meta.nodata, nodata_override.or(Some(-9999.)));
        }
        let first = buf.band_f32_slice(0).unwrap();
        assert_eq!(first[0].is_nan(), nodata_override.is_none());
        assert_eq!(first[1].is_nan(), nodata_override == Some(1.));
    }
    assert_eq!(reader.info().nodata, Some(-9999.));
}

#[tokio::test]
async fn cog_reader_scale_offset_unscale_and_nodata_override() {
    let (ctx, opened) = open_mem_cog(
        "mem://scale.tif",
        make_2band_wgs84_cog_bytes(8, 8, Some("-9999")),
    )
    .await;
    let ctx = Arc::new(ctx);

    // Attach scale=0.5, offset=10.0 to band 1 and scale=2.0, offset=-5.0 to band 2
    let mut idx = (*opened.index).clone();
    idx.scales = vec![0.5, 2.0];
    idx.offsets = vec![10.0, -5.0];
    idx.scales_f64 = vec![0.5, 2.0];
    idx.offsets_f64 = vec![10.0, -5.0];
    let scaled_cog = Arc::new(OpenedCog::from_index(opened.id, opened.uri.clone(), idx));
    let reader = CogReader::from_opened(ctx, scaled_cog);

    // normalize_nodata_override collapses matching file nodata (-9999.0) to None,
    // while keeping distinct overrides
    assert_eq!(normalize_nodata_override(&reader.cog, Some(-9999.0)), None);
    assert_eq!(
        normalize_nodata_override(&reader.cog, Some(23.0)),
        Some(23.0)
    );

    // Raw point at (col=3, row=2) -> (23.0, 123.0)
    let raw_pt = reader.point(3.5, 5.5, &PointOpts::default()).await.unwrap();
    assert!((raw_pt.values[0].unwrap() - 23.0).abs() < 1e-5);
    assert!((raw_pt.values[1].unwrap() - 123.0).abs() < 1e-5);

    // Unscaled point -> (23.0 * 0.5 + 10.0 = 21.5, 123.0 * 2.0 - 5.0 = 241.0)
    let unscaled_pt = reader
        .point(
            3.5,
            5.5,
            &PointOpts {
                unscale: true,
                ..PointOpts::default()
            },
        )
        .await
        .unwrap();
    assert!((unscaled_pt.values[0].unwrap() - 21.5).abs() < 1e-5);
    assert!((unscaled_pt.values[1].unwrap() - 241.0).abs() < 1e-5);

    // Unscaled read() applies the same scale/offset
    let sub_box = GeoBox::from_bbox([3.0, 5.0, 4.0, 6.0], CrsModel::WGS84, 1, 1).unwrap();
    let unscaled_buf = reader
        .read(
            &sub_box,
            &ReadOpts {
                unscale: true,
                ..ReadOpts::default()
            },
        )
        .await
        .unwrap();
    let u_b0 = unscaled_buf.band_f32_slice(0).expect("f32 unscaled band 0");
    let u_b1 = unscaled_buf.band_f32_slice(1).expect("f32 unscaled band 1");
    assert!((u_b0[0] - 21.5).abs() < 1e-4, "got {}", u_b0[0]);
    assert!((u_b1[0] - 241.0).abs() < 1e-4, "got {}", u_b1[0]);

    // nodata_override = Some(23.0) masks band 1 at (3.5, 5.5) while leaving band 2 valid
    let nd_ov = reader
        .point(
            3.5,
            5.5,
            &PointOpts {
                nodata_override: Some(23.0),
                ..PointOpts::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(nd_ov.values[0], None);
    assert!((nd_ov.values[1].unwrap() - 123.0).abs() < 1e-5);
}

#[tokio::test]
async fn cog_reader_read_respects_south_up_and_rotated_geobox_affines() {
    use cogzilla_raster::Affine2D;

    // 4x4 geographic COG covering lon [0, 4], lat [0, 4] (1 deg/px, north-up):
    // source pixel (col=c, row=r) has center (c + 0.5, 4 - (r + 0.5)) and value r * 10 + c.
    let tiff = GeoTiffBuilder::new(4, 4)
        .bounds([0.0, 0.0, 4.0, 4.0])
        .build_typed_f64_fn(SampleType::Float32, 1, |_, c, r| f64::from(r * 10 + c));
    let store = cogzilla_io::MemoryByteStore::new();
    store.insert("mem://ramp.tif", tiff);
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://ramp.tif").await.unwrap();

    let opts = ReadOpts {
        resample: ResampleMode::Nearest,
        ..ReadOpts::default()
    };

    // 1. South-up GeoBox: x = col, y = row (row 0 is southern edge y=0.5 -> source row 3).
    let south_up = GeoBox::new(
        CrsModel::WGS84,
        Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 1.0,
            f: 0.0,
        },
        4,
        4,
    )
    .unwrap();
    let buf_su = reader.read(&south_up, &opts).await.unwrap();
    assert_eq!(buf_su.geobox.affine, south_up.affine);
    let su_data = buf_su.band_f32_slice(0).unwrap();
    for r in 0..4usize {
        for c in 0..4usize {
            let expected = ((3 - r) * 10 + c) as f32;
            let got = su_data[r * 4 + c];
            assert!(
                (got - expected).abs() < 1e-4,
                "south-up ({c}, {r}): expected {expected}, got {got}"
            );
        }
    }

    // 2. 90-degree rotated (transposed) GeoBox:
    //    x = row, y = 4 - col (so output (col, row) samples source (row, col)).
    let rotated = GeoBox::new(
        CrsModel::WGS84,
        Affine2D {
            a: 0.0,
            b: 1.0,
            c: 0.0,
            d: -1.0,
            e: 0.0,
            f: 4.0,
        },
        4,
        4,
    )
    .unwrap();
    let buf_rot = reader.read(&rotated, &opts).await.unwrap();
    assert_eq!(buf_rot.geobox.affine, rotated.affine);
    let rot_data = buf_rot.band_f32_slice(0).unwrap();
    for r in 0..4usize {
        for c in 0..4usize {
            // pixel center (c + 0.5, r + 0.5) -> lon = r + 0.5 (src col = r), lat = 4 - (c + 0.5) (src row = c)
            let expected = (c * 10 + r) as f32;
            let got = rot_data[r * 4 + c];
            assert!(
                (got - expected).abs() < 1e-4,
                "rotated ({c}, {r}): expected {expected}, got {got}"
            );
        }
    }

    // 3. Degenerate GeoBox is rejected before any I/O.
    let bad = GeoBox {
        crs: CrsModel::WGS84,
        affine: Affine2D {
            a: 0.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 4.0,
        },
        width: 4,
        height: 4,
        epsg: Some(4326),
    };
    assert!(matches!(
        reader.read(&bad, &opts).await,
        Err(TilerError::BadRequest(_))
    ));
}

#[cfg(not(target_arch = "wasm32"))]
#[cfg(feature = "writer")]
#[tokio::test]
async fn cog_reader_render_geotiff_roundtrips_south_up_and_rotated_ramps_with_mask_and_overviews() {
    use cogzilla_raster::Affine2D;

    // 4x4 geographic ramp COG over [0, 0, 4, 4] (1 deg/px, north-up), with pixel (0, 0) = NaN
    // to exercise internal 1-bit transparency mask preservation alongside affine placement.
    let src_tiff = GeoTiffBuilder::new(4, 4)
        .bounds([0.0, 0.0, 4.0, 4.0])
        .build_typed_f64_fn(SampleType::Float32, 1, |_, c, r| {
            if r == 0 && c == 0 {
                f64::NAN
            } else {
                f64::from(r * 10 + c)
            }
        });
    let store = cogzilla_io::MemoryByteStore::new();
    store.insert("mem://ramp_src.tif", src_tiff);
    let ctx = Arc::new(TilerContext::new(store.clone(), 4 * 1024 * 1024));
    let reader = CogReader::open(Arc::clone(&ctx), "mem://ramp_src.tif")
        .await
        .unwrap();

    let north_up = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 4).unwrap();
    let south_up = GeoBox::new(
        CrsModel::WGS84,
        Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 1.0,
            f: 0.0,
        },
        4,
        4,
    )
    .unwrap();
    let rotated = GeoBox::new(
        CrsModel::WGS84,
        Affine2D {
            a: 0.0,
            b: 1.0,
            c: 0.0,
            d: -1.0,
            e: 0.0,
            f: 4.0,
        },
        4,
        4,
    )
    .unwrap();

    let style = band_style(1, (0.0, 40.0), ColormapName::Grayscale);
    let gt_opts = GeoTiffWriteOptions::default();
    let mut plan = RenderPlan::new(style.clone(), TilerOutputFormat::GeoTiff(gt_opts));
    plan.resample = ResampleMode::Nearest;
    plan.return_mask = true;

    for (label, uri, target_gb) in [
        ("south_up", "mem://out_south_up.tif", &south_up),
        ("rotated", "mem://out_rotated.tif", &rotated),
    ] {
        let out = reader.render(target_gb, &plan).await.unwrap();
        store.insert(uri, out.bytes.to_vec());
        let reopened = CogReader::open(Arc::clone(&ctx), uri).await.unwrap();

        // 1. Written GeoTIFF preserves exact affine via ModelTransformationTag and internal mask IFD.
        let got_aff = reopened.cog.index.full_res().pixel_to_crs;
        let exp_aff = target_gb.affine;
        assert!(
            (got_aff.a - exp_aff.a).abs() < 1e-9
                && (got_aff.b - exp_aff.b).abs() < 1e-9
                && (got_aff.c - exp_aff.c).abs() < 1e-9
                && (got_aff.d - exp_aff.d).abs() < 1e-9
                && (got_aff.e - exp_aff.e).abs() < 1e-9
                && (got_aff.f - exp_aff.f).abs() < 1e-9,
            "{label}: expected affine {exp_aff:?}, got {got_aff:?}"
        );
        assert!(
            reopened.cog.index.full_res().mask_ifd.is_some(),
            "{label}: expected internal 1-bit transparency mask IFD to be preserved"
        );

        // 2. Reading the re-opened affine GeoTIFF back onto the original north-up grid
        //    recovers the exact source ramp and masked NaN pixel.
        let roundtrip = reopened
            .read(
                &north_up,
                &ReadOpts {
                    resample: ResampleMode::Nearest,
                    ..ReadOpts::default()
                },
            )
            .await
            .unwrap();
        let rt_data = roundtrip.band_f32_slice(0).unwrap();
        assert!(
            rt_data[0].is_nan(),
            "{label}: pixel (0,0) should remain masked/NaN"
        );
        match &roundtrip.mask {
            RasterMask::AlphaU8(alpha) => {
                assert_eq!(
                    alpha[0], 0,
                    "{label}: decoded mask bit at masked pixel (0,0) must be 0"
                );
                assert_ne!(
                    alpha[1], 0,
                    "{label}: decoded mask bit at valid pixel (1,0) must be non-zero"
                );
            }
            other => panic!("{label}: expected RasterMask::AlphaU8, got {other:?}"),
        }
        for r in 0..4usize {
            for c in 0..4usize {
                if r == 0 && c == 0 {
                    continue;
                }
                let expected = (r * 10 + c) as f32;
                let got = rt_data[r * 4 + c];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "{label} round-trip ({c}, {r}): expected {expected}, got {got}"
                );
            }
        }
    }

    // 3. Tiled + overviews + internal mask on a 32x32 rotated grid preserves overviews & mask
    //    and produces accurate downsampled overview pixels.
    let rotated_32 = GeoBox::new(
        CrsModel::WGS84,
        Affine2D {
            a: 0.0,
            b: 0.125,
            c: 0.0,
            d: -0.125,
            e: 0.0,
            f: 4.0,
        },
        32,
        32,
    )
    .unwrap();
    let mut plan_ov = RenderPlan::new(
        style.clone(),
        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions {
            tile_size: Some(16),
            overviews: true,
            ..GeoTiffWriteOptions::default()
        }),
    );
    plan_ov.resample = ResampleMode::Nearest;
    plan_ov.return_mask = true;
    let out_ov = reader.render(&rotated_32, &plan_ov).await.unwrap();
    store.insert("mem://out_rot_ov.tif", out_ov.bytes.to_vec());
    let reopened_ov = CogReader::open(Arc::clone(&ctx), "mem://out_rot_ov.tif")
        .await
        .unwrap();
    assert!(
        reopened_ov.cog.index.full_res().mask_ifd.is_some(),
        "tiled+overviews rotated GeoTIFF must preserve internal mask IFD"
    );
    assert!(
        reopened_ov.cog.index.ifds.len() >= 2,
        "tiled+overviews rotated GeoTIFF must preserve overview IFDs, got {} IFDs",
        reopened_ov.cog.index.ifds.len()
    );
    // Sample at 16x16 (selecting the 2x overview IFD) back onto the north-up extent and verify
    // a known interior pixel value (at north-up col=10, row=10 -> source pixel (2, 2) = 22.0).
    let north_up_16 = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 16, 16).unwrap();
    let ov_read = reopened_ov
        .read(
            &north_up_16,
            &ReadOpts {
                resample: ResampleMode::Nearest,
                ..ReadOpts::default()
            },
        )
        .await
        .unwrap();
    let ov_vals = ov_read.band_f32_slice(0).unwrap();
    let ov_px = ov_vals[10 * 16 + 10];
    assert!(
        (ov_px - 22.0).abs() < 1e-4,
        "rotated GeoTIFF 2x overview pixel (10, 10): expected 22.0, got {ov_px}"
    );

    // 4. Oversized (>4096) GeoTIFF dimensions fail fast with BadRequest instead of misaligning rows.
    let oversized = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4097, 2).unwrap();
    let err = reader.render(&oversized, &plan).await.unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(_)),
        "expected BadRequest for 4097x2 GeoTIFF, got {err:?}"
    );

    // 5. Invalid GeoTIFF write options (non-multiple-of-16 tile_size) return BadRequest without panicking.
    let bad_tile_plan = RenderPlan::new(
        band_style(1, (0.0, 100.0), ColormapName::Grayscale),
        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions {
            tile_size: Some(15),
            ..GeoTiffWriteOptions::default()
        }),
    );
    let err = reader
        .render(&rotated_32, &bad_tile_plan)
        .await
        .unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(_)),
        "expected BadRequest for tile_size=15 GeoTIFF, got {err:?}"
    );

    // 6. render_with_receipt reports non-XYZ bbox GPU decisions (NotAttempted / Declined / Gpu).
    use crate::dispatch::{ExecutionReceipt, GpuDecision};
    let receipt_style = band_style(1, (0.0, 40.0), ColormapName::Grayscale);
    let receipt_plans = [
        RenderPlan::new(
            receipt_style.clone(),
            TilerOutputFormat::Raster(OutputFormat::RawRgba),
        ),
        RenderPlan::new(
            receipt_style.clone(),
            TilerOutputFormat::Raster(OutputFormat::RawF32),
        ),
        RenderPlan::new(
            receipt_style,
            TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
        ),
    ];
    // 600x600 takes the bulk prepare/await path (`w * h > 512 * 512`).
    let bulk = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 600, 600).unwrap();
    #[allow(unused_mut)]
    let mut cases: Vec<(Option<Arc<crate::gpu::GpuBackend>>, ExecutionReceipt)> =
        vec![(None, ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted))];
    #[cfg(feature = "gpu")]
    if let Some(g) = crate::gpu::GpuBackend::try_init(8 * 1024 * 1024) {
        let mut g_never = Arc::try_unwrap(g).expect("unique GpuBackend");
        g_never.policy.override_mode = cogzilla_gpu::PolicyOverride::Never;
        let mut g_always =
            Arc::try_unwrap(crate::gpu::GpuBackend::try_init(8 * 1024 * 1024).expect("gpu init"))
                .expect("unique GpuBackend");
        g_always.policy.override_mode = cogzilla_gpu::PolicyOverride::Always;
        cases.push((
            Some(Arc::new(g_never)),
            ExecutionReceipt::fused_cpu(GpuDecision::Declined),
        ));
        cases.push((Some(Arc::new(g_always)), ExecutionReceipt::gpu()));
    } else {
        assert!(
            std::env::var_os("COGZILLA_REQUIRE_GPU").is_none(),
            "COGZILLA_REQUIRE_GPU is set but GPU backend failed to initialize"
        );
    }
    for (gpu, expected) in cases {
        let mut c = TilerContext::new(store.clone(), 1024 * 1024);
        c.gpu = gpu.clone().into();
        let r = CogReader::open(Arc::new(c), "mem://ramp_src.tif")
            .await
            .unwrap();
        // A declined render counts its policy decline once, even when the bulk path's
        // prepare step declined before the CPU fallback.
        #[cfg(feature = "gpu")]
        let forced_cpu = || {
            gpu.as_ref().map(|g| {
                g.fallback_snapshot().policy_declines
                    [crate::GpuPolicyDeclineReason::PolicyForcedCpu.index()]
            })
        };
        #[cfg(not(feature = "gpu"))]
        let forced_cpu = || None::<u64>;
        for geobox in [&north_up, &bulk] {
            for p in &receipt_plans {
                let before = forced_cpu();
                let (out, receipt) = r.render_with_receipt(geobox, p).await.unwrap();
                assert_eq!(
                    receipt, expected,
                    "{}x{} {:?}",
                    geobox.width, geobox.height, p.format
                );
                assert_eq!(out.path, expected.to_render_path());
                if expected == ExecutionReceipt::fused_cpu(GpuDecision::Declined) {
                    assert_eq!(
                        forced_cpu(),
                        before.map(|n| n + 1),
                        "{}x{} {:?}",
                        geobox.width,
                        geobox.height,
                        p.format
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn read_xyz_bands_to_slab_enforces_working_mem_budget_before_fetch_or_empty_slab() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::fixture::GeoTiffBuilder;

    let store = MemoryByteStore::new();
    store.insert(
        "mem://small_bounds.tif",
        GeoTiffBuilder::new(32, 32)
            .bounds([0.0, 0.0, 2.0, 2.0])
            .build_f32_fn(1, |_, x, y| (x + y) as f32),
    );
    let budget = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(4 * 1024 * 1024));
    let ctx =
        Arc::new(TilerContext::new(store, 4 * 1024 * 1024).with_working_mem(Arc::clone(&budget)));
    let reader = CogReader::open(Arc::clone(&ctx), "mem://small_bounds.tif")
        .await
        .unwrap();
    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();

    // 40 repeated bands * 256^2 * 4 * 2 = ~20 MiB > WORKING_MEM_RESERVE_THRESHOLD (8 MiB) > 4 MiB budget.
    let repeated_opts = ReadOpts {
        bands: crate::BandSelection::Indices(vec![1u16; 40]),
        ..ReadOpts::default()
    };

    // 1. Overlapping XYZ tile fails fast BEFORE fetching blocks.
    let in_bounds_xyz = GeoBox::from_tms_tile(tms, 1, 1, 0, Some(256)).unwrap();
    let err_in = reader
        .read(&in_bounds_xyz, &repeated_opts)
        .await
        .unwrap_err();
    assert!(
        matches!(
            err_in,
            TilerError::Work(cogzilla_rt::WorkError::TooLarge { .. })
        ),
        "expected WorkError::TooLarge on overlapping XYZ tile, got {err_in:?}"
    );
    assert_eq!(ctx.block_cache.misses.load(Ordering::Relaxed), 0);
    assert_eq!(budget.snapshot().live_bytes, 0);

    // 2. Disjoint (empty-short-circuit) XYZ tile ALSO rejects before allocating the NaN slab.
    let empty_xyz = GeoBox::from_tms_tile(tms, 4, 0, 0, Some(256)).unwrap();
    let err_empty = reader.read(&empty_xyz, &repeated_opts).await.unwrap_err();
    assert!(
        matches!(
            err_empty,
            TilerError::Work(cogzilla_rt::WorkError::TooLarge { .. })
        ),
        "expected WorkError::TooLarge on empty XYZ tile, got {err_empty:?}"
    );
    assert_eq!(ctx.stats.tiles_served.load(Ordering::Relaxed), 0);
    assert_eq!(budget.snapshot().live_bytes, 0);
}

#[tokio::test]
async fn direct_to_slab_cog_reader_and_multi_cog_reader_bit_exact_parity() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::fixture::GeoTiffBuilder;

    let store = MemoryByteStore::new();
    // 3-band COG with nodata value -9999.0 at a few pixels.
    store.insert(
        "mem://parity_rgb.tif",
        GeoTiffBuilder::new(64, 64)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .nodata(Some(-9999.0))
            .build_f32_fn(3, |b, x, y| {
                if x < 4 && y < 4 {
                    -9999.0
                } else {
                    (b as f32 + 1.0) * 100.0 + x as f32 * 0.5 + y as f32 * 0.25
                }
            }),
    );
    // Two single-band COGs: same grid + shifted/different-resolution mixed grid.
    store.insert(
        "mem://parity_b1.tif",
        GeoTiffBuilder::new(64, 64)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .build_f32_fn(1, |_, x, y| 10.0 + x as f32 + y as f32 * 0.5),
    );
    store.insert(
        "mem://parity_b2_same.tif",
        GeoTiffBuilder::new(64, 64)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .build_f32_fn(1, |_, x, y| 50.0 + x as f32 * 0.25 + y as f32),
    );
    store.insert(
        "mem://parity_b2_mixed.tif",
        GeoTiffBuilder::new(32, 32)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .build_f32_fn(1, |_, x, y| 200.0 + x as f32 * 2.0 + y as f32),
    );

    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let rgb_reader = CogReader::open(Arc::clone(&ctx), "mem://parity_rgb.tif")
        .await
        .unwrap();
    let geobox = GeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], CrsModel::WGS84, 32, 32).unwrap();

    // 1. CogReader::read (non-WebMercator bbox, nodata_override, return_mask true/false)
    for (nodata_override, return_mask) in [(None, true), (None, false), (Some(100.0), true)] {
        let opts = ReadOpts {
            bands: crate::BandSelection::Indices(vec![1, 2, 3]),
            resample: ResampleMode::Bilinear,
            nodata_override,
            return_mask,
            ..ReadOpts::default()
        };
        let buf = rgb_reader.read(&geobox, &opts).await.unwrap();
        let cog_nd = ctx.with_nodata(&rgb_reader.cog, nodata_override);
        let eff_nd = normalize_nodata_override(&cog_nd, nodata_override);
        let style = rgb_style([1, 2, 3], [0.0; 3], [1.0; 3]);
        let (raw, _) = crate::bbox::core::render_same_grid_bbox_with_ortho_and_affine(
            &ctx,
            std::slice::from_ref(&cog_nd),
            &crate::bbox::BboxRenderRequest {
                dst_crs: &geobox.crs,
                nodata_override: eff_nd,
                return_mask,
                ortho: &OrthoOptions::default(),
                ..crate::bbox::BboxRenderRequest::new(
                    geobox.bounds(),
                    geobox.width,
                    geobox.height,
                    &style,
                    OutputFormat::RawF32,
                )
            },
            None,
        )
        .await
        .unwrap();
        let (ref_slab, ref_mask) =
            raw_f32_bytes_to_contiguous_slab(&raw, 3, 32 * 32, return_mask).unwrap();
        let got_slice = buf.contiguous_f32().unwrap();
        assert_eq!(got_slice.len(), ref_slab.len());
        for (a, b) in got_slice.iter().zip(ref_slab.as_slice().iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "CogReader::read direct-to-slab mismatch (nodata={nodata_override:?}, mask={return_mask})"
            );
        }
        assert_eq!(buf.mask(), &ref_mask);
    }

    // 2. MultiCogReader::read (same-grid AND mixed-grid)
    let c1 = ctx.open_cog("mem://parity_b1.tif").await.unwrap();
    let c2_same = ctx.open_cog("mem://parity_b2_same.tif").await.unwrap();
    let c2_mixed = ctx.open_cog("mem://parity_b2_mixed.tif").await.unwrap();
    for (label, cogs) in [
        ("same_grid", vec![Arc::clone(&c1), c2_same]),
        ("mixed_grid", vec![c1, c2_mixed]),
    ] {
        let multi = crate::MultiCogReader::new(Arc::clone(&ctx), cogs.clone());
        let opts = ReadOpts {
            bands: crate::BandSelection::Indices(vec![1, 2]),
            resample: ResampleMode::Bilinear,
            return_mask: true,
            ..ReadOpts::default()
        };
        let buf = multi.read(&geobox, &opts).await.unwrap();
        let style = RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        };
        let (raw, _) = crate::bbox::render_bbox_style_with_ortho_and_affine(
            &ctx,
            &cogs,
            &crate::bbox::BboxRenderRequest {
                dst_crs: &geobox.crs,
                return_mask: true,
                ortho: &OrthoOptions::default(),
                ..crate::bbox::BboxRenderRequest::new(
                    geobox.bounds(),
                    geobox.width,
                    geobox.height,
                    &style,
                    OutputFormat::RawF32,
                )
            },
            None,
        )
        .await
        .unwrap();
        let (ref_slab, ref_mask) =
            raw_f32_bytes_to_contiguous_slab(&raw, 2, 32 * 32, true).unwrap();
        let got_slice = buf.contiguous_f32().unwrap();
        assert_eq!(got_slice.len(), ref_slab.len(), "{label}");
        for (a, b) in got_slice.iter().zip(ref_slab.as_slice().iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "MultiCogReader::read {label} mismatch"
            );
        }
        assert_eq!(buf.mask(), &ref_mask, "{label} mask mismatch");
    }
}

#[cfg(all(feature = "stac", feature = "zonal"))]
#[test]
fn raster_buffer_to_statistics_streaming_matches_reference_across_dtypes_and_masks() {
    let opts = cogzilla_zonal::StatsOptions::default();

    // 1. F32 with AllValid and AlphaU8 masks
    let gb = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 2).unwrap();
    let vals = [1.0_f32, 2.0, f32::NAN, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut slab = AlignedF32Slab::new_uninit(8);
    slab.as_mut_slice().copy_from_slice(&vals);
    let buf_all_valid = RasterBuffer::try_new(
        gb.clone(),
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::F32(slab),
        },
        RasterMask::AllValid,
        vec![],
    )
    .unwrap();
    let got_av = raster_buffer_to_statistics(&buf_all_valid, &opts);
    let ref_av = cogzilla_zonal::compute_f32_band_stats_typed(&vals, "b1", &opts);
    assert_eq!(got_av.bands["b1"].to_json(), ref_av.to_json());

    let mut slab2 = AlignedF32Slab::new_uninit(8);
    slab2.as_mut_slice().copy_from_slice(&vals);
    let alpha = vec![255, 0, 255, 255, 0, 255, 255, 255];
    let buf_masked = RasterBuffer::try_new(
        gb.clone(),
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::F32(slab2),
        },
        RasterMask::AlphaU8(alpha.clone()),
        vec![],
    )
    .unwrap();
    let masked_vals: Vec<f32> = vals
        .iter()
        .zip(alpha.iter())
        .map(|(&v, &a)| if a != 0 { v } else { f32::NAN })
        .collect();
    let got_m = raster_buffer_to_statistics(&buf_masked, &opts);
    let ref_m = cogzilla_zonal::compute_f32_band_stats_typed(&masked_vals, "b1", &opts);
    assert_eq!(got_m.bands["b1"].to_json(), ref_m.to_json());

    // 2. U8 (HistU8 zero-heap-alloc path) matches reference stats
    let u8_vals = vec![10u8, 20, 30, 40, 50, 60, 70, 80];
    let buf_u8 = RasterBuffer::try_new(
        gb.clone(),
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::U8(u8_vals.clone()),
        },
        RasterMask::AlphaU8(alpha.clone()),
        vec![],
    )
    .unwrap();
    let u8_ref_vals: Vec<f32> = u8_vals
        .iter()
        .zip(alpha.iter())
        .map(|(&v, &a)| if a != 0 { f32::from(v) } else { f32::NAN })
        .collect();
    let got_u8 = raster_buffer_to_statistics(&buf_u8, &opts);
    let ref_u8 = cogzilla_zonal::compute_f32_band_stats_typed(&u8_ref_vals, "b1", &opts);
    let got_u8_j = got_u8.bands["b1"].to_json();
    let ref_u8_j = ref_u8.to_json();
    assert_eq!(got_u8_j["count"], ref_u8_j["count"]);
    assert_eq!(got_u8_j["mean"], ref_u8_j["mean"]);
    assert_eq!(got_u8_j["valid_pixels"], ref_u8_j["valid_pixels"]);
    assert_eq!(got_u8_j["masked_pixels"], ref_u8_j["masked_pixels"]);

    // 3. F64 preserves 64-bit precision without f32 truncation
    let precise = 1_000_000_000.0_f64 + 0.125;
    let f64_vals = vec![
        precise,
        precise + 1.0,
        precise + 2.0,
        precise + 3.0,
        f64::NAN,
        precise + 4.0,
        precise + 5.0,
        precise + 6.0,
    ];
    let buf_f64 = RasterBuffer::try_new(
        gb,
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::F64(f64_vals.clone()),
        },
        RasterMask::AllValid,
        vec![],
    )
    .unwrap();
    let got_f64 = raster_buffer_to_statistics(&buf_f64, &opts);
    let ref_f64 = cogzilla_zonal::compute_f64_band_stats(&f64_vals, "b1", &opts);
    assert_eq!(got_f64.bands["b1"].to_json(), ref_f64);
}

#[cfg(all(feature = "stac", feature = "zonal"))]
#[ignore = "reproducible release-mode benchmark for issue #2720"]
#[tokio::test]
async fn bench_issue_2720_direct_slab_and_stats() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use std::hint::black_box;
    use std::time::Instant;

    let store = MemoryByteStore::new();
    store.insert(
        "mem://bench_rgb.tif",
        GeoTiffBuilder::new(512, 512)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .build_f32_fn(3, |b, x, y| {
                (b as f32 + 1.0) * 100.0 + (x as f32) * 0.25 + (y as f32) * 0.125
            }),
    );
    store.insert(
        "mem://bench_b1.tif",
        GeoTiffBuilder::new(512, 512)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .build_f32_fn(1, |_, x, y| 10.0 + (x as f32) * 0.25 + (y as f32) * 0.125),
    );
    store.insert(
        "mem://bench_b2_same.tif",
        GeoTiffBuilder::new(512, 512)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .build_f32_fn(1, |_, x, y| 50.0 + (x as f32) * 0.125 + (y as f32) * 0.25),
    );
    store.insert(
        "mem://bench_b3_same.tif",
        GeoTiffBuilder::new(512, 512)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .build_f32_fn(1, |_, x, y| {
                90.0 + (x as f32) * 0.0625 + (y as f32) * 0.0625
            }),
    );
    store.insert(
        "mem://bench_b2_mixed.tif",
        GeoTiffBuilder::new(256, 256)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .build_f32_fn(1, |_, x, y| 50.0 + (x as f32) * 0.25 + (y as f32) * 0.5),
    );
    store.insert(
        "mem://bench_b3_mixed.tif",
        GeoTiffBuilder::new(256, 256)
            .bounds([0.0, 0.0, 10.0, 10.0])
            .build_f32_fn(1, |_, x, y| 90.0 + (x as f32) * 0.125 + (y as f32) * 0.125),
    );

    let ctx = Arc::new(TilerContext::new(store, 64 * 1024 * 1024));
    let rgb_reader = CogReader::open(Arc::clone(&ctx), "mem://bench_rgb.tif")
        .await
        .unwrap();
    let c1 = ctx.open_cog("mem://bench_b1.tif").await.unwrap();
    let c2_same = ctx.open_cog("mem://bench_b2_same.tif").await.unwrap();
    let c3_same = ctx.open_cog("mem://bench_b3_same.tif").await.unwrap();
    let c2_mixed = ctx.open_cog("mem://bench_b2_mixed.tif").await.unwrap();
    let c3_mixed = ctx.open_cog("mem://bench_b3_mixed.tif").await.unwrap();

    let geobox = GeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], CrsModel::WGS84, 512, 512).unwrap();
    let opts = ReadOpts {
        bands: crate::BandSelection::Indices(vec![1, 2, 3]),
        resample: ResampleMode::Bilinear,
        return_mask: true,
        ..ReadOpts::default()
    };
    let style_rgb = rgb_style([1, 2, 3], [0.0; 3], [1.0; 3]);
    let style_multi = RenderStyle::MultiBand {
        bands_1based: vec![1, 2, 3],
    };
    let ortho = OrthoOptions::default();

    // Warm block cache
    let f32_buf = rgb_reader.read(&geobox, &opts).await.unwrap();
    let same_cogs = vec![Arc::clone(&c1), c2_same, c3_same];
    let mixed_cogs = vec![c1, c2_mixed, c3_mixed];
    let multi_same = crate::MultiCogReader::new(Arc::clone(&ctx), same_cogs.clone());
    let multi_mixed = crate::MultiCogReader::new(Arc::clone(&ctx), mixed_cogs.clone());
    let _ = multi_same.read(&geobox, &opts).await.unwrap();
    let _ = multi_mixed.read(&geobox, &opts).await.unwrap();

    let iters = 30usize;
    let npix = 512 * 512;

    // 1. CogReader::read (512x512 3-band bbox)
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(rgb_reader.read(&geobox, &opts).await.unwrap());
    }
    let cog_new_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t0 = Instant::now();
    for _ in 0..iters {
        let (raw, _) = crate::bbox::core::render_same_grid_bbox_with_ortho_and_affine(
            &ctx,
            std::slice::from_ref(&rgb_reader.cog),
            &crate::bbox::BboxRenderRequest {
                dst_crs: &geobox.crs,
                return_mask: true,
                ortho: &ortho,
                ..crate::bbox::BboxRenderRequest::new(
                    geobox.bounds(),
                    512,
                    512,
                    &style_rgb,
                    OutputFormat::RawF32,
                )
            },
            None,
        )
        .await
        .unwrap();
        black_box(raw_f32_bytes_to_contiguous_slab(&raw, 3, npix, true).unwrap());
    }
    let cog_old_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 2. MultiCogReader::read same-grid (512x512 3-band)
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(multi_same.read(&geobox, &opts).await.unwrap());
    }
    let msame_new_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t0 = Instant::now();
    for _ in 0..iters {
        let (raw, _) = crate::bbox::render_bbox_style_with_ortho_and_affine(
            &ctx,
            &same_cogs,
            &crate::bbox::BboxRenderRequest {
                dst_crs: &geobox.crs,
                return_mask: true,
                ortho: &ortho,
                ..crate::bbox::BboxRenderRequest::new(
                    geobox.bounds(),
                    512,
                    512,
                    &style_multi,
                    OutputFormat::RawF32,
                )
            },
            None,
        )
        .await
        .unwrap();
        black_box(raw_f32_bytes_to_contiguous_slab(&raw, 3, npix, true).unwrap());
    }
    let msame_old_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 3. MultiCogReader::read mixed-grid (512x512 3-band)
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(multi_mixed.read(&geobox, &opts).await.unwrap());
    }
    let mmix_new_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t0 = Instant::now();
    for _ in 0..iters {
        let (raw, _) = crate::bbox::render_bbox_style_with_ortho_and_affine(
            &ctx,
            &mixed_cogs,
            &crate::bbox::BboxRenderRequest {
                dst_crs: &geobox.crs,
                return_mask: true,
                ortho: &ortho,
                ..crate::bbox::BboxRenderRequest::new(
                    geobox.bounds(),
                    512,
                    512,
                    &style_multi,
                    OutputFormat::RawF32,
                )
            },
            None,
        )
        .await
        .unwrap();
        black_box(raw_f32_bytes_to_contiguous_slab(&raw, 3, npix, true).unwrap());
    }
    let mmix_old_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 4. raster_buffer_to_statistics (512x512 3-band F32 AllValid & U8 AllValid)
    let sopts = cogzilla_zonal::StatsOptions::default();
    let baseline_stats = |buf: &RasterBuffer| -> DatasetStatistics {
        let n = buf.pixels();
        let alpha = buf.mask.to_alpha_vec(n);
        let mut stats = DatasetStatistics::new();
        for b in 0..buf.bands() {
            let pixels: Vec<f32> = buf
                .band_to_f32(b)
                .unwrap_or_else(|| vec![f32::NAN; n])
                .into_iter()
                .zip(alpha.iter())
                .map(|(v, &a)| if a != 0 && v.is_finite() { v } else { f32::NAN })
                .collect();
            let name = format!("b{}", b + 1);
            let jv = cogzilla_zonal::compute_f32_band_stats(&pixels, &name, &sopts);
            stats
                .bands
                .insert(name, crate::reader::json_to_band_stats(&jv));
        }
        stats
    };

    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(raster_buffer_to_statistics(&f32_buf, &sopts));
    }
    let stats_f32_new_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(baseline_stats(&f32_buf));
    }
    let stats_f32_old_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let u8_buf = RasterBuffer::try_new(
        geobox.clone(),
        RasterStorage::ContiguousChw {
            bands: 3,
            data: RasterPlanes::U8((0..(3 * npix)).map(|i| (i % 256) as u8).collect()),
        },
        RasterMask::AllValid,
        vec![],
    )
    .unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(raster_buffer_to_statistics(&u8_buf, &sopts));
    }
    let stats_u8_new_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(baseline_stats(&u8_buf));
    }
    let stats_u8_old_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 5. band_as_f32 (zero-copy Cow::Borrowed) vs band_to_f32 (allocating Vec<f32>)
    let band_iters = 500usize;
    let t0 = Instant::now();
    for _ in 0..band_iters {
        for b in 0..3 {
            black_box(f32_buf.band_as_f32(b).unwrap().as_ptr());
        }
    }
    let band_as_ns = t0.elapsed().as_secs_f64() * 1e9 / (band_iters * 3) as f64;

    let t0 = Instant::now();
    for _ in 0..band_iters {
        for b in 0..3 {
            black_box(f32_buf.band_to_f32(b).unwrap().as_ptr());
        }
    }
    let band_to_ns = t0.elapsed().as_secs_f64() * 1e9 / (band_iters * 3) as f64;

    eprintln!(
        "\n=== Issue #2720 Release Benchmark (512x512, 3 bands, {iters} iters) ===\n\
         CogReader::read (bbox)      : old={cog_old_us:8.1} us | new={cog_new_us:8.1} us | speedup={:.2}x\n\
         MultiCogReader::read (same) : old={msame_old_us:8.1} us | new={msame_new_us:8.1} us | speedup={:.2}x\n\
         MultiCogReader::read (mixed): old={mmix_old_us:8.1} us | new={mmix_new_us:8.1} us | speedup={:.2}x\n\
         stats (F32 AllValid)        : old={stats_f32_old_us:8.1} us | new={stats_f32_new_us:8.1} us | speedup={:.2}x\n\
         stats (U8  AllValid)        : old={stats_u8_old_us:8.1} us | new={stats_u8_new_us:8.1} us | speedup={:.2}x\n\
         band_as_f32 vs band_to_f32  : old={band_to_ns:8.1} ns | new={band_as_ns:8.1} ns | speedup={:.1}x\n",
        cog_old_us / cog_new_us,
        msame_old_us / msame_new_us,
        mmix_old_us / mmix_new_us,
        stats_f32_old_us / stats_f32_new_us,
        stats_u8_old_us / stats_u8_new_us,
        band_to_ns / band_as_ns.max(0.1),
    );
}

/// #3005: a raster read in its own CRS is decimated on its exact affine grid, so a target pixel
/// centre lying on a source pixel edge takes the higher index, whatever the projection family.
#[tokio::test]
async fn read_nearest_same_crs_decimation_takes_the_higher_index_on_exact_ties() {
    // (EPSG, min_x, min_y, pixel size): Web Mercator, WGS84, UTM 31N, LAEA Europe, Albers
    // CONUS, Lambert-93 (LCC). Through lon/lat and back, this UTM raster read `[1, 3, 5, 7]`.
    let cases: [(u16, f64, f64, f64); 6] = [
        (3857, 0.0, 0.0, 10.0),
        (4326, 0.0, 0.0, 1.0),
        (32631, 600_000.0, 7_654_320.0, 10.0),
        (3035, 4_321_000.0, 3_210_000.0, 10.0),
        (5070, 100_000.0, 1_500_000.0, 10.0),
        (2154, 700_000.0, 6_600_000.0, 10.0),
    ];
    let store = MemoryByteStore::new();
    for &(epsg, x0, y0, px) in &cases {
        // Row 0 is 1..=8 and row 1 is 11..=18.
        let row = |base: u8| (1..=8u8).map(|v| base + v).collect::<Vec<u8>>();
        let plane = [row(0), row(10)].concat();
        let bytes = GeoTiffBuilder::new(8, 2)
            .epsg(epsg)
            .bounds([x0, y0, x0 + 8.0 * px, y0 + 2.0 * px])
            .build_u8_planes(&[plane]);
        store.insert(format!("mem://ties_{epsg}.tif"), bytes);
    }
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let opts = ReadOpts {
        resample: ResampleMode::Nearest,
        ..ReadOpts::default()
    };
    for &(epsg, x0, y0, px) in &cases {
        let reader = CogReader::open(ctx.clone(), &format!("mem://ties_{epsg}.tif"))
            .await
            .unwrap();
        let crs = CrsModel::from_epsg(u32::from(epsg)).unwrap();
        let bbox = [x0, y0, x0 + 8.0 * px, y0 + 2.0 * px];
        // 8 -> 4 columns and 2 -> 1 rows: every target centre is an exact source pixel edge.
        let half = GeoBox::from_bbox(bbox, crs.clone(), 4, 1).unwrap();
        let out = reader.read(&half, &opts).await.unwrap();
        assert_eq!(
            out.band_f32_slice(0).unwrap(),
            [12.0, 14.0, 16.0, 18.0],
            "EPSG:{epsg} 8x2 -> 4x1"
        );
        // 8 -> 2 columns, keeping both rows.
        let quarter = GeoBox::from_bbox(bbox, crs, 2, 2).unwrap();
        let out = reader.read(&quarter, &opts).await.unwrap();
        assert_eq!(
            out.band_f32_slice(0).unwrap(),
            [3.0, 7.0, 13.0, 17.0],
            "EPSG:{epsg} 8x2 -> 2x2"
        );
    }
}

/// #3005: an alpha band is the mask, not data. `BandSelection::All` reads the data bands, as
/// `point()` and `statistics()` do; naming the alpha band's index still reads it.
#[tokio::test]
async fn rgba_band_selection_all_reads_data_bands_and_masks_by_alpha() {
    use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample};
    // 2x2 chunky RGBA: pixel (col 0, row 1) is fully transparent.
    let bytes = GeoTiffBuilder::new(2, 2)
        .bounds([0.0, 0.0, 2.0, 2.0])
        .extra_samples(&[2])
        .build_raw(4, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
            for alpha in [255u8, 255, 0, 255] {
                buf.extend_from_slice(&[10, 20, 30, alpha]);
            }
        });
    let store = MemoryByteStore::new();
    store.insert("mem://rgba.tif", bytes);
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://rgba.tif").await.unwrap();
    assert_eq!(reader.info().band_count, 4);

    let gbox = GeoBox::from_bbox([0.0, 0.0, 2.0, 2.0], CrsModel::WGS84, 2, 2).unwrap();
    let read = |bands| {
        let opts = ReadOpts {
            bands,
            resample: ResampleMode::Nearest,
            ..ReadOpts::default()
        };
        let (reader, gbox) = (&reader, &gbox);
        async move { reader.read(gbox, &opts).await.unwrap() }
    };
    let all = read(BandSelection::All).await;
    assert_eq!(all.bands(), 3);
    let names: Vec<&str> = all.band_meta.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["b1", "b2", "b3"]);
    assert!(matches!(all.mask(), RasterMask::AlphaU8(m) if m == &[255, 255, 0, 255]));
    assert_eq!(all.band_f32_slice(2).unwrap()[..2], [30.0, 30.0]);

    let with_alpha = read(BandSelection::Indices(vec![1, 2, 3, 4])).await;
    assert_eq!(with_alpha.bands(), 4);
    assert_eq!(
        with_alpha.band_f32_slice(3).unwrap(),
        [255.0, 255.0, 0.0, 255.0]
    );

    let pt = reader.point(0.5, 1.5, &PointOpts::default()).await.unwrap();
    assert_eq!(pt.values, [Some(10.0), Some(20.0), Some(30.0)]);
    #[cfg(feature = "zonal")]
    {
        let stats = reader
            .statistics(&DatasetStatsOpts::default())
            .await
            .unwrap();
        assert_eq!(stats.bands.keys().collect::<Vec<_>>(), ["b1", "b2", "b3"]);
    }
}

#[tokio::test]
async fn aligned_jpeg_and_webp_passthrough_and_disqualifiers_zero_decodes_3359() {
    use cogzilla_raster::Affine2D;
    use cogzilla_tiff::Compression;

    let tile = TileCoord::new(12, 655, 1583);
    let tile_size = 256u32;
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let res_x = (max_x - min_x) / tile_size as f64;
    let res_y = (max_y - min_y) / tile_size as f64;
    let pixel_to_crs = Affine2D {
        a: res_x,
        b: 0.0,
        c: min_x - (max_x - min_x),
        d: 0.0,
        e: -res_y,
        f: max_y + (max_y - min_y),
    };
    let mut rgb = vec![0u8; (tile_size * tile_size * 3) as usize];
    for y in 0..tile_size {
        for x in 0..tile_size {
            let i = ((y * tile_size + x) * 3) as usize;
            rgb[i] = (x & 0xff) as u8;
            rgb[i + 1] = (y & 0xff) as u8;
            rgb[i + 2] = ((x ^ y) & 0xff) as u8;
        }
    }
    let jpeg_bytes = cogzilla_kernel::jpeg_fast::encode_jpeg_rgb(tile_size, tile_size, &rgb, 85);
    let webp_bytes =
        cogzilla_kernel::webp_fast::encode_webp_rgb(tile_size, tile_size, &rgb, Some(82.0));

    let store = MemoryByteStore::new();
    store.insert("mem://p78_aligned_jpeg.tif", jpeg_bytes.to_vec());
    store.insert("mem://p78_aligned_webp.tif", webp_bytes.to_vec());
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let make_cog = |id: u64, uri: &str, compression: Compression, photometric: u16, len: u32| {
        let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(tile_size * 2, tile_size * 2)
            .tile_size(tile_size, tile_size)
            .bands(3)
            .compression(compression)
            .photometric(photometric)
            .pixel_to_crs(pixel_to_crs)
            .offsets_and_counts(vec![0, 0, 0, 0], vec![0, 0, 0, len])
            .build();
        let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
            .epsg(3857)
            .build();
        Arc::new(OpenedCog::from_index(id, uri, index))
    };

    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let geobox = GeoBox::from_tms_tile(tms, tile.z, tile.x, tile.y, Some(tile_size)).unwrap();
    let identity_rgb = rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]);
    let rescaled_rgb = rgb_style([1, 2, 3], [10.0; 3], [240.0; 3]);

    for (label, cog, fmt, expected_bytes) in [
        (
            "jpeg",
            make_cog(
                910_001,
                "mem://p78_aligned_jpeg.tif",
                Compression::Jpeg,
                6,
                jpeg_bytes.len() as u32,
            ),
            OutputFormat::Jpeg { quality: 85 },
            jpeg_bytes.as_ref(),
        ),
        (
            "webp",
            make_cog(
                910_002,
                "mem://p78_aligned_webp.tif",
                Compression::Webp,
                2,
                webp_bytes.len() as u32,
            ),
            OutputFormat::Webp {
                quality: Some(82.0),
            },
            webp_bytes.as_ref(),
        ),
    ] {
        let reader = CogReader::from_opened(Arc::clone(&ctx), cog);
        let pass_plan = RenderPlan::new(identity_rgb.clone(), TilerOutputFormat::Raster(fmt));
        let disq_plan = RenderPlan::new(rescaled_rgb.clone(), TilerOutputFormat::Raster(fmt));

        let decodes_before = ctx.block_cache.misses.load(Ordering::Relaxed);
        let pass = reader.render(&geobox, &pass_plan).await.unwrap();
        assert_eq!(
            pass.path,
            RenderPath::Passthrough,
            "{label} must passthrough"
        );
        assert_eq!(
            pass.bytes.as_ref(),
            expected_bytes,
            "{label} passthrough bytes"
        );
        assert_eq!(
            ctx.block_cache.misses.load(Ordering::Relaxed),
            decodes_before,
            "{label} passthrough must incur 0 block decodes"
        );

        let disq = reader.render(&geobox, &disq_plan).await.unwrap();
        assert_ne!(
            disq.path,
            RenderPath::Passthrough,
            "{label} rescaled tile must not passthrough"
        );
        assert!(
            ctx.block_cache.misses.load(Ordering::Relaxed) > decodes_before,
            "{label} disqualified tile must decode source block"
        );
    }
}

#[tokio::test]
async fn render_and_render_with_receipt_match_on_custom_algorithm_and_skip_passthrough_3352() {
    use crate::custom::{CustomAlgorithm, CustomAlgorithmInvocation};
    use cogzilla_raster::Affine2D;
    use cogzilla_tiff::Compression;
    use std::sync::atomic::AtomicUsize;

    struct CountingPlusOne(Arc<AtomicUsize>);
    impl CustomAlgorithm for CountingPlusOne {
        fn name(&self) -> &str {
            "counting_plus_one"
        }
        fn description(&self) -> Option<&str> {
            Some("adds 1 to every f32 pixel and counts invocations")
        }
        fn execute(
            &self,
            input: &RasterBuffer,
            _params: Option<&serde_json::Map<String, serde_json::Value>>,
        ) -> Result<RasterBuffer, TilerError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            let mut vals = input.band_f32_slice(0).expect("f32 band 0").to_vec();
            for px in &mut vals {
                if px.is_finite() {
                    *px += 1.0;
                }
            }
            let mut slab = cogzilla_raster::AlignedF32Slab::filled(vals.len(), 0.0);
            slab.as_mut_slice().copy_from_slice(&vals);
            Ok(RasterBuffer {
                geobox: input.geobox.clone(),
                storage: crate::buffer::RasterStorage::ContiguousChw {
                    bands: 1,
                    data: crate::buffer::RasterPlanes::F32(slab),
                },
                mask: input.mask.clone(),
                band_meta: input.band_meta.clone(),
            })
        }
    }

    let store = MemoryByteStore::new();
    let tif = GeoTiffBuilder::new(4, 4)
        .bounds([0.0, 0.0, 4.0, 4.0])
        .epsg(4326)
        .build_f32_fn(1, |_, _, _| 7.0_f32);
    store.insert("mem://p71_const7.tif", tif);
    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let reader = CogReader::open(Arc::clone(&ctx), "mem://p71_const7.tif")
        .await
        .unwrap();
    let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 4).unwrap();

    let count = Arc::new(AtomicUsize::new(0));
    let mut plan = RenderPlan::new(
        band_style(1, (0.0, 255.0), ColormapName::Grayscale),
        TilerOutputFormat::Raster(OutputFormat::RawF32),
    );
    plan.custom_algorithm = Some(CustomAlgorithmInvocation::new(Arc::new(CountingPlusOne(
        Arc::clone(&count),
    ))));

    let out_render = reader.render(&geobox, &plan).await.unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 1);
    let (out_receipt, receipt) = reader.render_with_receipt(&geobox, &plan).await.unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 2);
    assert_eq!(out_render.bytes, out_receipt.bytes);
    assert_eq!(receipt.to_render_path(), RenderPath::Generic);
    let vals: Vec<f32> = out_receipt
        .bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(vals, vec![8.0_f32; 16]);

    // Custom algorithm must also disqualify public try_auto_jpeg_passthrough.
    let tile = TileCoord::new(12, 655, 1583);
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let tile_size = 256u32;
    let payload = b"\xFF\xD8\xFF\xE0\x00\x10JFIF_CUSTOM_ALG_GUARD\xFF\xD9";
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(tile_size * 2, tile_size * 2)
        .tile_size(tile_size, tile_size)
        .bands(3)
        .compression(Compression::Jpeg)
        .photometric(6)
        .pixel_to_crs(Affine2D {
            a: (max_x - min_x) / tile_size as f64,
            b: 0.0,
            c: min_x - (max_x - min_x),
            d: 0.0,
            e: -(max_y - min_y) / tile_size as f64,
            f: max_y + (max_y - min_y),
        })
        .offsets_and_counts(vec![0, 0, 0, 0], vec![0, 0, 0, payload.len() as u32])
        .build();
    let jpeg_store = MemoryByteStore::new();
    jpeg_store.insert("mem://p71_jpeg.tif", payload.to_vec());
    let jpeg_ctx = Arc::new(TilerContext::new(jpeg_store, 8 * 1024 * 1024));
    let jpeg_cog = Arc::new(OpenedCog::from_index(
        910_099,
        "mem://p71_jpeg.tif",
        cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
            .epsg(3857)
            .build(),
    ));
    let jpeg_reader = CogReader::from_opened(jpeg_ctx, jpeg_cog);
    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let tile_gb = GeoBox::from_tms_tile(tms, tile.z, tile.x, tile.y, Some(tile_size)).unwrap();
    let mut auto_plan = RenderPlan::new(
        rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]),
        TilerOutputFormat::Auto,
    );
    auto_plan.custom_algorithm = plan.custom_algorithm.clone();
    assert!(
        jpeg_reader
            .try_auto_jpeg_passthrough(&tile_gb, &auto_plan)
            .await
            .unwrap()
            .is_none(),
        "custom_algorithm must disqualify try_auto_jpeg_passthrough"
    );
}

#[tokio::test]
async fn read_picks_the_overview_gdal_picks_3183() {
    use cogzilla_tiff::fixture::RawTiffBuilder;
    // Rows of 0..15 with nearest-built 3x and 5x overviews.
    let level = |size: u32, values: &[u8]| {
        RawTiffBuilder::new(size, size)
            .geo_projected(3857, 0.0, 15.0, 15.0 / f64::from(size))
            .pixels_u8(&values.repeat(size as usize))
    };
    let full: Vec<u8> = (0..15).collect();
    let bytes = level(15, &full)
        .overview(level(5, &[0, 3, 6, 9, 12]))
        .overview(level(3, &[0, 5, 10]))
        .build();
    let (ctx, cog) = crate::test_support::open_mem_cog("mem://select_3183.tif", bytes).await;
    let reader = CogReader::from_opened(Arc::new(ctx), cog);
    let grid = GeoBox::from_bbox([0.0, 0.0, 15.0, 15.0], CrsModel::WEB_MERCATOR, 6, 6).unwrap();
    // 2.5 source pixels per output pixel: the 3x overview is within nearest's 1.2 only.
    for (resample, ifd) in [(ResampleMode::Nearest, 1), (ResampleMode::Bilinear, 0)] {
        let plan = RenderPlan {
            format: crate::TilerOutputFormat::Raster(OutputFormat::RawRgba),
            resample,
            ..Default::default()
        };
        assert_eq!(reader.rgba_overview(&grid, &plan).unwrap(), ifd);
    }
    let opts = ReadOpts {
        resample: ResampleMode::Nearest,
        ..Default::default()
    };
    let buf = reader.read(&grid, &opts).await.unwrap();
    let pixels = buf.band_to_f32(0).unwrap();
    assert_eq!(pixels[..6], [0.0, 3.0, 6.0, 6.0, 9.0, 12.0]);
}

#[tokio::test]
async fn zero_scale_with_offset_applies_on_every_rgb_path_3109() {
    use crate::reader::DatasetReader;
    use cogzilla_tiff::fixture::RawTiffBuilder;

    let bbox = [0.0, 0.0, 1.0, 1.0];
    let base = RawTiffBuilder::new(1, 1)
        .bands(3)
        .photometric(2)
        .geo_bbox(4326, bbox)
        .gdal_metadata(
            r#"<GDALMetadata>
            <Item name="SCALE" sample="0" role="scale">2</Item>
            <Item name="SCALE" sample="1" role="scale">0</Item>
            <Item name="SCALE" sample="2" role="scale">-1</Item>
            <Item name="OFFSET" sample="0" role="offset">1</Item>
            <Item name="OFFSET" sample="1" role="offset">70</Item>
            <Item name="OFFSET" sample="2" role="offset">100</Item>
            </GDALMetadata>"#,
        );
    let le16 = [10u16, 2, 4].map(u16::to_le_bytes).concat();
    let files = [
        base.clone().pixels_u8(&[10, 2, 4]),
        base.clone()
            .bps(16)
            .sample_format(2)
            .pixels_bytes(le16.clone()),
        base.clone().bps(16).sample_format(1).pixels_bytes(le16),
        base.clone().pixels_i32(&[10, 2, 4]),
        base.clone()
            .bps(32)
            .sample_format(3)
            .pixels_bytes([10f32, 2.0, 4.0].map(f32::to_le_bytes).concat()),
    ];
    for (i, file) in files.into_iter().enumerate() {
        let store = MemoryByteStore::new();
        store.insert("mem://zero-scale.tif", file.build());
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://zero-scale.tif").await.unwrap();
        let geobox = GeoBox::from_bbox(bbox, CrsModel::WGS84, 1, 1).unwrap();

        let opts = ReadOpts {
            unscale: true,
            resample: ResampleMode::Nearest,
            ..ReadOpts::default()
        };
        let buf = reader.read(&geobox, &opts).await.unwrap();
        for (band, want) in [21.0, 70.0, 96.0].into_iter().enumerate() {
            assert_eq!(buf.band_to_f32(band).unwrap(), [want], "read, dtype {i}");
        }

        let point_opts = crate::plan::PointOpts {
            unscale: true,
            ..Default::default()
        };
        let point = reader.point(0.5, 0.5, &point_opts).await.unwrap();
        assert_eq!(
            point.values,
            [Some(21.0), Some(70.0), Some(96.0)],
            "point, dtype {i}"
        );

        #[cfg(feature = "zonal")]
        {
            let stats_opts = crate::plan::DatasetStatsOpts {
                unscale: true,
                ..Default::default()
            };
            let stats = reader.statistics(&stats_opts).await.unwrap();
            for (band, want) in [("b1", 21.0), ("b2", 70.0), ("b3", 96.0)] {
                let got = &stats.bands[band];
                assert_eq!(
                    [got.min, got.max].map(|v| v.map(|v| v.as_f64())),
                    [Some(want); 2],
                    "statistics, dtype {i}"
                );
            }
        }

        // The same zero-scale band alone.
        let plan = RenderPlan {
            style: band_style(2, (0.0, 255.0), ColormapName::Grayscale),
            format: TilerOutputFormat::Raster(OutputFormat::RawRgba),
            resample: ResampleMode::Nearest,
            unscale: true,
            ..RenderPlan::default()
        };
        let out = reader.render(&geobox, &plan).await.unwrap();
        assert_eq!(out.bytes[..], [70, 70, 70, 255], "single band, dtype {i}");

        for format in [OutputFormat::RawRgba, OutputFormat::Png] {
            let plan = RenderPlan {
                style: rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]),
                format: TilerOutputFormat::Raster(format),
                resample: ResampleMode::Nearest,
                unscale: true,
                ..RenderPlan::default()
            };
            let out = reader.render(&geobox, &plan).await.unwrap();
            let rgba = match format {
                OutputFormat::Png => cogzilla_codec::png::decode_png_rgba(&out.bytes).unwrap().2,
                _ => out.bytes.to_vec(),
            };
            assert_eq!(rgba, [21, 70, 96, 255], "{format:?}, dtype {i}");
        }
    }
}

/// 1x1 `UInt8` blocks holding a genuine 0: raw, DEFLATE, ZSTD, LERC, LERC_DEFLATE and LERC_ZSTD,
/// as `(compression, LercParameters, payload)`.
#[cfg(feature = "full-codecs")]
fn zero_pixel_payloads_3109() -> Vec<(u16, Option<u32>, Vec<u8>)> {
    // LERC2 v4, 1x1x1 `Byte`, all valid, constant 0.
    let mut lerc = b"Lerc2 ".to_vec();
    lerc.extend_from_slice(&4i32.to_le_bytes());
    lerc.extend_from_slice(&[0; 4]); // checksum
    for v in [1i32, 1, 1, 1, 8, 66, 1] {
        lerc.extend_from_slice(&v.to_le_bytes());
    }
    lerc.extend_from_slice(&[0; 24]); // max_z_error, z_min, z_max
    lerc.extend_from_slice(&0i32.to_le_bytes()); // no validity bitmap
    assert_eq!(lerc.len(), 70);
    lerc[34..38].copy_from_slice(&70i32.to_le_bytes());
    let (mut sum1, mut sum2) = (0xffffu32, 0xffffu32);
    for pair in lerc[14..].chunks(2) {
        sum1 += (u32::from(pair[0]) << 8) + pair.get(1).map_or(0, |&b| u32::from(b));
        sum2 += sum1;
    }
    for _ in 0..2 {
        sum1 = (sum1 & 0xffff) + (sum1 >> 16);
        sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    }
    lerc[10..14].copy_from_slice(&((sum2 << 16) | sum1).to_le_bytes());
    vec![
        (1, None, vec![0]),
        (8, None, cogzilla_codec::compress_zlib(&[0]).unwrap()),
        (50000, None, cogzilla_codec::compress_zstd(&[0], 3).unwrap()),
        (34887, None, lerc.clone()),
        (
            34887,
            Some(1),
            cogzilla_codec::compress_zlib(&lerc).unwrap(),
        ),
        (
            34887,
            Some(2),
            cogzilla_codec::compress_zstd(&lerc, 3).unwrap(),
        ),
    ]
}

#[cfg(feature = "full-codecs")]
#[tokio::test]
async fn internal_mask_takes_precedence_over_gdal_nodata_3109() {
    use crate::reader::DatasetReader;
    use cogzilla_tiff::fixture::RawTiffBuilder;

    let bbox = [0.0, 0.0, 1.0, 1.0];
    let geobox = GeoBox::from_bbox(bbox, CrsModel::WGS84, 1, 1).unwrap();
    for (case, (compression, lerc_params, payload)) in
        zero_pixel_payloads_3109().into_iter().enumerate()
    {
        for masked_valid in [true, false] {
            let mut image = RawTiffBuilder::new(1, 1)
                .compression(compression)
                .nodata("0")
                .geo_bbox(4326, bbox)
                .pixels_bytes(payload.clone());
            if let Some(extra) = lerc_params {
                let params = [4u32, extra].map(u32::to_le_bytes).concat();
                image = image.extra_tag(50674, 4, 2, params);
            }
            let mask = RawTiffBuilder::new(1, 1)
                .bps(8)
                .photometric(4)
                .new_subfile_type(4)
                .pixels_u8(&[if masked_valid { 255 } else { 0 }]);
            let store = MemoryByteStore::new();
            store.insert("mem://mask-nodata.tif", image.page(mask).build());
            let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
            let reader = CogReader::open(ctx, "mem://mask-nodata.tif").await.unwrap();
            assert!(reader.cog.index.full_res().has_usable_mask_ifd());
            assert_eq!(reader.try_info().unwrap().nodata, Some(0.0));

            // The mask decides unless the caller names a nodata value, even the file's own.
            for nodata_override in [None, Some(0.0)] {
                let valid = masked_valid && nodata_override.is_none();
                let want = valid.then_some(0.0);
                let label = format!("case {case}, mask {masked_valid}, {nodata_override:?}");

                let opts = ReadOpts {
                    resample: ResampleMode::Nearest,
                    nodata_override,
                    ..ReadOpts::default()
                };
                let buf = reader.read(&geobox, &opts).await.unwrap();
                assert_eq!(buf.mask().is_all_valid(), valid, "read: {label}");

                let point_opts = crate::plan::PointOpts {
                    nodata_override,
                    ..Default::default()
                };
                let point = reader.point(0.5, 0.5, &point_opts).await.unwrap();
                assert_eq!(point.values, [want], "point: {label}");

                #[cfg(feature = "zonal")]
                {
                    let stats_opts = crate::plan::DatasetStatsOpts {
                        nodata_override,
                        ..Default::default()
                    };
                    let stats = reader.statistics(&stats_opts).await.unwrap();
                    assert_eq!(
                        stats.bands["b1"].min.map(|v| v.as_f64()),
                        want,
                        "statistics: {label}"
                    );
                }

                for return_mask in [true, false] {
                    let plan = RenderPlan {
                        style: band_style(1, (0.0, 255.0), ColormapName::Grayscale),
                        format: TilerOutputFormat::Raster(OutputFormat::RawRgba),
                        resample: ResampleMode::Nearest,
                        nodata_override,
                        return_mask,
                        ..RenderPlan::default()
                    };
                    let out = reader.render(&geobox, &plan).await.unwrap();
                    if return_mask {
                        assert_eq!(out.bytes[3] == 255, valid, "render: {label}");
                    } else {
                        assert_eq!(out.bytes[..3], [0; 3], "render unmasked: {label}");
                    }
                }
            }
        }
    }
}

/// Resampled statistics, GeoTIFF output and overviews follow the same precedence. An overview
/// without a mask of its own falls back to nodata, as in GDAL.
#[tokio::test]
async fn resampled_reads_of_masked_zeros_ignore_gdal_nodata_3109() {
    use crate::reader::DatasetReader;
    use cogzilla_tiff::fixture::RawTiffBuilder;

    let bbox = [0.0, 0.0, 4.0, 4.0];
    let mask = |side: u32, subfile: u32| {
        RawTiffBuilder::new(side, side)
            .photometric(4)
            .new_subfile_type(subfile)
            .pixels_u8(&vec![255; (side * side) as usize])
    };
    let image = RawTiffBuilder::new(4, 4)
        .nodata("0")
        .geo_bbox(4326, bbox)
        .pixels_u8(&[0; 16]);
    let overview = RawTiffBuilder::new(2, 2)
        .nodata("0")
        .new_subfile_type(1)
        .pixels_u8(&[0; 4]);
    let full_only = image.clone().page(mask(4, 4)).build();
    let masked_overview = image
        .clone()
        .page(mask(4, 4))
        .page(overview.clone())
        .page(mask(2, 5))
        .build();
    let bare_overview = image.page(mask(4, 4)).page(overview).build();

    for (label, file, overview_valid) in [
        ("no overview", full_only, true),
        ("masked overview", masked_overview, true),
        ("overview without mask", bare_overview, false),
    ] {
        let store = MemoryByteStore::new();
        store.insert("mem://masked.tif", file);
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://masked.tif").await.unwrap();

        let geobox = GeoBox::from_bbox(bbox, CrsModel::WGS84, 2, 2).unwrap();
        for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            let opts = ReadOpts {
                resample,
                ..ReadOpts::default()
            };
            let buf = reader.read(&geobox, &opts).await.unwrap();
            assert_eq!(
                buf.mask().is_all_valid(),
                overview_valid,
                "{label}, {resample:?}"
            );
        }

        #[cfg(feature = "zonal")]
        {
            let stats_opts = crate::plan::DatasetStatsOpts {
                max_size: 2,
                ..Default::default()
            };
            let stats = reader.statistics(&stats_opts).await.unwrap();
            assert_eq!(
                stats.bands["b1"].min.map(|v| v.as_f64()),
                overview_valid.then_some(0.0),
                "{label}: resampled statistics"
            );
        }

        #[cfg(feature = "writer")]
        {
            let native = GeoBox::from_bbox(bbox, CrsModel::WGS84, 4, 4).unwrap();
            let plan = RenderPlan {
                style: band_style(1, (0.0, 255.0), ColormapName::Grayscale),
                format: TilerOutputFormat::GeoTiff(Default::default()),
                resample: ResampleMode::Nearest,
                ..RenderPlan::default()
            };
            let out = reader.render(&native, &plan).await.unwrap();
            let written = cogzilla_tiff::parse_cog(&out.bytes).unwrap();
            let store = MemoryByteStore::new();
            store.insert("mem://written.tif", out.bytes.clone());
            let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
            let again = CogReader::open(ctx, "mem://written.tif").await.unwrap();
            let buf = again.read(&native, &ReadOpts::default()).await.unwrap();
            assert!(
                buf.mask().is_all_valid(),
                "{label}: GeoTIFF output, nodata {:?}, mask {}",
                written.nodata,
                written.full_res().has_usable_mask_ifd()
            );
        }
    }
}

#[cfg(feature = "writer")]
/// The dataset mask of a small single-tile GeoTIFF.
fn written_mask_3109(tif: &[u8]) -> Vec<u8> {
    let index = cogzilla_tiff::parse_cog(tif).unwrap();
    let full = index.full_res();
    let mask = full.mask_ifd.as_ref().expect("mask IFD");
    let (offset, len) = mask.tile_byte_range(0).unwrap();
    let bytes = &tif[offset as usize..][..len as usize];
    let rows = mask.block_height(0);
    let decoded = cogzilla_codec::decode_mask_tile_rows(bytes, &mask.layout, rows).unwrap();
    decoded
        .chunks(mask.tile_width as usize)
        .take(full.height as usize)
        .flat_map(|row| &row[..full.width as usize])
        .copied()
        .collect()
}

/// Each level follows its own mask: here only the overview has one.
#[tokio::test]
async fn overview_only_mask_governs_overview_reads_3109() {
    use crate::reader::DatasetReader;
    use cogzilla_tiff::fixture::RawTiffBuilder;

    let bbox = [0.0, 0.0, 8.0, 8.0];
    let image = RawTiffBuilder::new(8, 8)
        .nodata("0")
        .geo_bbox(4326, bbox)
        .pixels_u8(&[0; 64]);
    let overview = RawTiffBuilder::new(4, 4)
        .nodata("0")
        .new_subfile_type(1)
        .pixels_u8(&[0; 16]);
    let mask = RawTiffBuilder::new(4, 4)
        .photometric(4)
        .new_subfile_type(5)
        .pixels_u8(&[255; 16]);
    let store = MemoryByteStore::new();
    store.insert(
        "mem://overview-mask.tif",
        image.page(overview).page(mask).build(),
    );
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://overview-mask.tif")
        .await
        .unwrap();
    assert!(!reader.cog.index.full_res().has_usable_mask_ifd());
    assert!(reader.cog.index.ifds[1].has_usable_mask_ifd());

    // Size 3 reads the overview too, then resamples it.
    for (side, valid) in [(8, false), (4, true), (3, true)] {
        let geobox = GeoBox::from_bbox(bbox, CrsModel::WGS84, side, side).unwrap();
        let opts = ReadOpts {
            resample: ResampleMode::Nearest,
            ..ReadOpts::default()
        };
        let buf = reader.read(&geobox, &opts).await.unwrap();
        assert_eq!(buf.mask().is_all_valid(), valid, "read {side}");
        #[cfg(feature = "writer")]
        {
            let crop = reader
                .read_native_crop(&geobox, None, None, &opts)
                .await
                .unwrap()
                .encode_geotiff(None, Some(true), Default::default())
                .unwrap();
            assert_eq!(
                written_mask_3109(&crop.bytes),
                vec![if valid { 255 } else { 0 }; (side * side) as usize],
                "crop {side}"
            );
        }

        #[cfg(feature = "zonal")]
        for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            let mut stats_opts = crate::plan::DatasetStatsOpts {
                max_size: side,
                ..Default::default()
            };
            stats_opts.stats.resample = resample;
            let stats = reader.statistics(&stats_opts).await.unwrap();
            assert_eq!(
                stats.bands["b1"].min.map(|v| v.as_f64()),
                valid.then_some(0.0),
                "statistics {side}, {resample:?}"
            );
        }
    }
}

#[cfg(feature = "writer")]
/// `NaN` in a crop of an overview is read against that overview's mask, not the full image's.
#[tokio::test]
async fn native_crop_nan_follows_the_selected_overview_mask_3109() {
    use cogzilla_tiff::fixture::RawTiffBuilder;

    let bbox = [0.0, 0.0, 4.0, 4.0];
    let floats = |side: u32, v: f32, nodata: &str| {
        RawTiffBuilder::new(side, side)
            .bps(32)
            .sample_format(3)
            .nodata(nodata)
            .pixels_bytes(v.to_le_bytes().repeat((side * side) as usize))
    };
    let mask = |side: u32, subfile: u32, v: u8| {
        RawTiffBuilder::new(side, side)
            .photometric(4)
            .new_subfile_type(subfile)
            .pixels_u8(&vec![v; (side * side) as usize])
    };
    // Only the overview has a mask, which shows its NaN.
    let overview_mask = floats(4, 1.0, "nan")
        .geo_bbox(4326, bbox)
        .page(floats(2, f32::NAN, "nan").new_subfile_type(1))
        .page(mask(2, 5, 255))
        .build();
    // Only the full image has a mask; its overview's NaN differs from the nodata value.
    let full_mask = floats(4, 1.0, "-9999")
        .geo_bbox(4326, bbox)
        .page(mask(4, 4, 0))
        .page(floats(2, f32::NAN, "-9999").new_subfile_type(1))
        .build();
    for (label, file) in [("overview mask", overview_mask), ("full mask", full_mask)] {
        let store = MemoryByteStore::new();
        store.insert("mem://nan.tif", file);
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://nan.tif").await.unwrap();
        let geobox = GeoBox::from_bbox(bbox, CrsModel::WGS84, 2, 2).unwrap();
        let opts = ReadOpts {
            resample: ResampleMode::Nearest,
            ..ReadOpts::default()
        };
        let crop = reader
            .read_native_crop(&geobox, None, None, &opts)
            .await
            .unwrap()
            .encode_geotiff(None, Some(true), Default::default())
            .unwrap();
        assert_eq!(written_mask_3109(&crop.bytes), [255; 4], "{label}");
    }
}

/// Wide samples keep their value and validity: `f32` turns `1e39` into `inf` and rounds
/// `16777217` (#3088).
#[tokio::test]
async fn wide_reads_keep_f64_values_and_validity_3088() {
    let nd = 16_777_217.0;
    let tc = TileCoord::new(3, 2, 3);
    let bounds = tile_bounds_3857(tc).into();
    let world = GeoBox::from_bbox([0., 0., 3., 1.], CrsModel::WGS84, 3, 1).unwrap();
    let tile = GeoBox::from_bbox(bounds, CrsModel::WEB_MERCATOR, 256, 256).unwrap();
    for (kind, first) in [
        (SampleType::Float64, 1e39),
        (SampleType::Float64, -1e39),
        (SampleType::Int32, nd - 1.0),
        (SampleType::Uint32, 4_294_967_295.0),
        (SampleType::Int64, 9_007_199_254_740_991.0),
        (SampleType::Uint64, 9_007_199_254_740_991.0),
    ] {
        let store = MemoryByteStore::new();
        store.insert(
            "mem://row.tif",
            GeoTiffBuilder::new(3, 1)
                .bounds([0., 0., 3., 1.])
                .nodata(Some(nd))
                .build_typed_f64(kind, 1, &[first, nd, nd + 2.0]),
        );
        store.insert(
            "mem://tile.tif",
            GeoTiffBuilder::new(256, 256)
                .epsg(3857)
                .bounds(bounds)
                .nodata(Some(nd))
                .build_typed_f64_fn(kind, 1, |_, x, _| if x == 1 { nd } else { first }),
        );
        let ctx = Arc::new(TilerContext::new(store, 1 << 22));
        let row = CogReader::open(ctx.clone(), "mem://row.tif").await.unwrap();
        let xyz = CogReader::open(ctx, "mem://tile.tif").await.unwrap();
        assert_eq!(row.try_info().unwrap().nodata, Some(nd));
        let nearest = ReadOpts {
            resample: ResampleMode::Nearest,
            ..Default::default()
        };

        let buf = row.read(&world, &nearest).await.unwrap();
        let values = buf.band_f64_slice(0).expect("f64 planes");
        assert_eq!((values[0], values[2]), (first, nd + 2.0), "{kind:?}");
        assert!(values[1].is_nan());
        assert_eq!(buf.mask().to_alpha_vec(3), [255, 0, 255], "{kind:?}");
        assert_eq!(buf.band_meta()[0].nodata, Some(nd));

        let opts = ReadOpts {
            return_mask: false,
            ..nearest.clone()
        };
        let buf = row.read(&world, &opts).await.unwrap();
        assert_eq!(buf.band_f64_slice(0).unwrap()[0], first);
        assert!(matches!(buf.mask(), RasterMask::AllValid));

        let opts = ReadOpts {
            nodata_override: Some(nd + 2.0),
            ..nearest.clone()
        };
        let buf = row.read(&world, &opts).await.unwrap();
        assert_eq!(buf.band_f64_slice(0).unwrap()[..2], [first, nd]);
        assert_eq!(buf.mask().to_alpha_vec(3), [255, 255, 0], "{kind:?}");
        assert_eq!(buf.band_meta()[0].nodata, Some(nd + 2.0));

        // Unscaled reads apply the scale in f64 as well.
        let mut index = (*row.cog.index).clone();
        index.scales = vec![1.0];
        index.offsets = vec![2.0];
        index.scales_f64 = vec![1.0];
        index.offsets_f64 = vec![2.0];
        let scaled = OpenedCog::from_index(row.cog.id, "mem://row.tif", index);
        let scaled = CogReader::from_opened(row.ctx.clone(), Arc::new(scaled));
        let opts = ReadOpts {
            unscale: true,
            ..nearest.clone()
        };
        let buf = scaled.read(&world, &opts).await.unwrap();
        assert_eq!(buf.band_f64_slice(0).unwrap()[2], nd + 4.0, "{kind:?}");
        assert_eq!(buf.mask().to_alpha_vec(3), [255, 0, 255], "{kind:?}");

        // The XYZ fast path samples in f32, so wide types must not take it.
        let buf = xyz.read(&tile, &nearest).await.unwrap();
        assert_eq!(buf.band_f64_slice(0).expect("f64 tile")[0], first);
        assert_eq!(buf.mask().to_alpha_vec(256 * 256)[..3], [255, 0, 255]);

        // Expressions and grids that are not north-up still compute in f32.
        let expr = ReadOpts {
            bands: BandSelection::Expr(crate::ExprProgram::compile("b1*0+1").unwrap()),
            ..nearest.clone()
        };
        let buf = row.read(&world, &expr).await.unwrap();
        assert!(buf.band_f32_slice(0).is_some());
        let south_up = cogzilla_raster::Affine2D {
            a: 1.,
            b: 0.,
            c: 0.,
            d: 0.,
            e: 1.,
            f: 0.,
        };
        let south_up = GeoBox::new(CrsModel::WGS84, south_up, 3, 1).unwrap();
        let buf = row.read(&south_up, &nearest).await.unwrap();
        assert_eq!(buf.band_f32_slice(0).unwrap()[2], (nd + 2.0) as f32);
    }
}

/// `read(nodata=...)` reports the value it masked by, not the one in the file (#3088).
#[tokio::test]
async fn read_reports_the_nodata_override_3088() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://byte.tif",
        GeoTiffBuilder::new(2, 1).nodata(Some(0.0)).build_typed_f64(
            SampleType::Uint8,
            1,
            &[0.0, 1.0],
        ),
    );
    let ctx = Arc::new(TilerContext::new(store, 1 << 20));
    let reader = CogReader::open(ctx, "mem://byte.tif").await.unwrap();
    let grid = GeoBox::from_bbox([0., 0., 2., 1.], CrsModel::WGS84, 2, 1).unwrap();
    for (nodata_override, nodata, mask) in [(None, 0.0, [0, 255]), (Some(1.0), 1.0, [255, 0])] {
        let opts = ReadOpts {
            nodata_override,
            resample: ResampleMode::Nearest,
            ..Default::default()
        };
        let buf = reader.read(&grid, &opts).await.unwrap();
        assert_eq!(buf.band_meta()[0].nodata, Some(nodata));
        assert_eq!(buf.mask().to_alpha_vec(2), mask);

        // Expression bands have no nodata of their own, so they report only an override.
        let prog = crate::ExprProgram::compile("b1*2").unwrap();
        for bands in [
            BandSelection::Expr(prog.clone()),
            BandSelection::ExprMulti(vec![prog.clone(), prog.clone()]),
        ] {
            let opts = ReadOpts {
                bands,
                ..opts.clone()
            };
            let buf = reader.read(&grid, &opts).await.unwrap();
            assert!(buf.band_meta().iter().all(|m| m.nodata == nodata_override));
            assert_eq!(buf.mask().to_alpha_vec(2), mask);
        }
    }
    assert_eq!(reader.info().nodata, Some(0.0));
}
