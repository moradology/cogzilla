use super::*;
use cogzilla_catalog::{InMemoryCatalog, MosaicJsonCatalog, SceneEntry};
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::ColormapName;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample};

#[test]
fn mosaic_reader_info_derives_bounds_and_zoom_from_catalog() {
    let store = MemoryByteStore::new();
    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));

    // 1. InMemoryCatalog exposes union WGS84 bounds — MosaicReader::info() must use them.
    let cat = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: "mem://a.tif".into(),
        bbox_3857: wgs84_bbox_to_3857([-122.5, 37.5, -122.0, 38.0]),
        priority: 1,
    }]));
    let reader = MosaicReader::new(Arc::clone(&ctx), Arc::clone(&cat), MosaicQuery::default());
    let info = reader.info();
    assert!((info.bounds_wgs84[0] - (-122.5)).abs() < 1e-5);
    assert!((info.bounds_wgs84[1] - 37.5).abs() < 1e-5);
    assert!((info.bounds_wgs84[2] - (-122.0)).abs() < 1e-5);
    assert!((info.bounds_wgs84[3] - 38.0).abs() < 1e-5);

    // 2. Explicit with_bounds_wgs84 still overrides catalog bounds.
    let overridden = reader.with_bounds_wgs84([-10.0, 10.0, 10.0, 20.0]);
    assert_eq!(overridden.info().bounds_wgs84, [-10.0, 10.0, 10.0, 20.0]);

    // 3. MosaicJsonCatalog propagates bounds and zoom range.
    let mj = Arc::new(
        MosaicJsonCatalog::from_json_str(
            r#"{"mosaicjson":"0.0.3","minzoom":8,"maxzoom":14,"bounds":[-123.0,37.0,-122.0,38.0],"tiles":{"02301020":["mem://a.tif"]}}"#,
        )
        .unwrap(),
    );
    let mj_reader = MosaicReader::new(Arc::clone(&ctx), mj, MosaicQuery::default());
    let mj_info = mj_reader.info();
    assert_eq!(mj_info.bounds_wgs84, [-123.0, 37.0, -122.0, 38.0]);
    assert_eq!(mj_info.minzoom, 8);
    assert_eq!(mj_info.maxzoom, 14);

    // 4. Empty catalog with no bounds falls back to WebMercator world bounds in `info()`,
    //    but `try_info()` returns an explicit error instead of fabricating world bounds.
    let empty = Arc::new(InMemoryCatalog::new(vec![]));
    let empty_reader = MosaicReader::new(ctx, empty, MosaicQuery::default());
    let empty_info = empty_reader.info();
    assert_eq!(empty_info.bounds_wgs84[0], -180.0);
    assert_eq!(empty_info.bounds_wgs84[2], 180.0);
    assert!(
        matches!(empty_reader.try_info(), Err(TilerError::BadRequest(_))),
        "expected BadRequest when mosaic catalog has no declared bounds"
    );
    let bounded_empty = empty_reader.with_bounds_wgs84([-10.0, 10.0, 10.0, 20.0]);
    assert_eq!(
        bounded_empty
            .try_info()
            .expect("explicit bounds")
            .bounds_wgs84,
        [-10.0, 10.0, 10.0, 20.0]
    );
}

fn make_nodata_wgs84_cog_bytes(
    w: u32,
    h: u32,
    bands: u16,
    bounds: [f64; 4],
    nodata: f32,
) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bounds)
        .nodata(Some(f64::from(nodata)))
        .build_raw(bands, GeoTiffSample::F32, GeoTiffLayout::Chunky, |buf| {
            for y in 0..h {
                for x in 0..w {
                    for b in 0..bands {
                        // Top-left quadrant is nodata (25% of pixels).
                        let v = if x < w / 2 && y < h / 2 {
                            nodata
                        } else {
                            (x as f32) * 2.0 + (y as f32) * 3.0 + (b as f32) * 10.0 + 20.0
                        };
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        })
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn reader_parity_statistics_nodata_percentiles_and_render_styles() {
    use cogzilla_kernel::{CustomColormapLookup, DemAlgorithm, ResampleMode};
    use cogzilla_zonal::StatCount;

    use crate::plan::{ContourExtractSpec, VectorExtractMode};
    use crate::stac::StacReader;

    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    let store = MemoryByteStore::new();
    let cog_1b = make_nodata_wgs84_cog_bytes(32, 32, 1, bounds, -9999.0);
    let cog_3b = make_nodata_wgs84_cog_bytes(16, 16, 3, bounds, -9999.0);
    store.insert("mem://parity/b1.tif", cog_1b);
    store.insert("mem://parity/rgb.tif", cog_3b);
    store.insert(
        "mem://parity/item.json",
        serde_json::json!({
            "type": "Feature",
            "id": "parity-item",
            "bbox": bounds,
            "assets": {
                "data": { "href": "./b1.tif", "type": "image/tiff; application=geotiff" },
                "visual": { "href": "./rgb.tif", "type": "image/tiff; application=geotiff" }
            }
        })
        .to_string()
        .into_bytes(),
    );

    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let cog_reader = CogReader::open(Arc::clone(&ctx), "mem://parity/b1.tif")
        .await
        .unwrap();
    let stac_reader = StacReader::open(
        Arc::clone(&ctx),
        "mem://parity/item.json",
        &["data".into()],
        None,
        None,
    )
    .await
    .unwrap();
    let catalog = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: "mem://parity/b1.tif".into(),
        bbox_3857,
        priority: 1,
    }]));
    let mosaic_first = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&catalog),
        MosaicQuery::default(),
    );
    let mosaic_median = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&catalog),
        MosaicQuery {
            pixel_selection: Selection::Median,
            ..Default::default()
        },
    );

    // 1. Statistics parity: valid_percent < 100.0, masked_pixels > 0, non-empty percentiles.
    let stats_opts = DatasetStatsOpts::default();
    let cog_stats = cog_reader.statistics(&stats_opts).await.unwrap();
    let stac_stats = stac_reader.statistics(&stats_opts).await.unwrap();
    let mosaic_stats = mosaic_first.statistics(&stats_opts).await.unwrap();

    let cb = cog_stats.bands.get("b1").unwrap();
    let sb = stac_stats.bands.get("data").unwrap();
    let mb = mosaic_stats.bands.get("b1").unwrap();

    for (label, b) in [("CogReader", cb), ("StacReader", sb), ("MosaicReader", mb)] {
        assert!(
            b.valid_percent > 60.0 && b.valid_percent < 85.0,
            "{label}: expected ~75% valid_percent, got {}",
            b.valid_percent
        );
        let StatCount::Int(masked) = b.masked_pixels else {
            panic!("{label}: expected integer masked_pixels");
        };
        assert!(masked > 0, "{label}: expected masked_pixels > 0, got 0");
        assert!(
            !b.percentiles.is_empty(),
            "{label}: expected non-empty percentiles"
        );
    }
    assert!(
        (cb.valid_percent - sb.valid_percent).abs() < 1e-6,
        "StacReader valid_percent should match CogReader"
    );
    assert!(
        (cb.valid_percent - mb.valid_percent).abs() < 2.0,
        "MosaicReader valid_percent ({}) should closely match CogReader ({})",
        mb.valid_percent,
        cb.valid_percent
    );

    // 2. StacReader::statistics must not drop bands > 1 of multi-band assets.
    let stac_3b = StacReader::open(
        Arc::clone(&ctx),
        "mem://parity/item.json",
        &["visual".into()],
        None,
        None,
    )
    .await
    .unwrap();
    let stac_3b_stats = stac_3b.statistics(&stats_opts).await.unwrap();
    assert_eq!(
        stac_3b_stats.bands.len(),
        3,
        "StacReader::statistics must preserve all 3 bands of multi-band asset"
    );
    assert!(stac_3b_stats.bands.contains_key("visual_b1"));
    assert!(stac_3b_stats.bands.contains_key("visual_b2"));
    assert!(stac_3b_stats.bands.contains_key("visual_b3"));

    // 3. StacReader::open(..., Some(nodata)) must apply the nodata override.
    // Value at (x=16, y=0) is 16*2 + 0*3 + 20 = 52.0; overriding nodata to 52.0
    // makes the original -9999.0 pixels valid data and masks pixels equal to 52.0.
    let stac_nd = StacReader::open(
        Arc::clone(&ctx),
        "mem://parity/item.json",
        &["data".into()],
        None,
        Some(52.0),
    )
    .await
    .unwrap();
    let stac_nd_stats = stac_nd.statistics(&stats_opts).await.unwrap();
    let nd_b = stac_nd_stats.bands.get("data").unwrap();
    assert!(
        nd_b.valid_percent > 90.0 && nd_b.valid_percent < 100.0,
        "nodata override 52.0 should unmask -9999 and mask 52.0 pixels, got valid_percent={}",
        nd_b.valid_percent
    );

    // 4. Render parity with custom_colormap (must NOT fall back to greyscale!).
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 16, 16).unwrap();
    let mut lut = [[0u8; 4]; 256];
    for (i, px) in lut.iter_mut().enumerate() {
        *px = [240, 10, (255 - i) as u8, 255];
    }
    let custom_cmap = CustomColormapLookup::from_rgba_palette(&lut);
    let mut cmap_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Grayscale,
        },
        TilerOutputFormat::Raster(OutputFormat::RawRgba),
    );
    cmap_plan.resample = ResampleMode::Nearest;
    cmap_plan.custom_colormap = Some(custom_cmap);

    let cog_rgba = cog_reader.render(&geobox, &cmap_plan).await.unwrap();
    let stac_rgba = stac_reader.render(&geobox, &cmap_plan).await.unwrap();
    let mos_first_rgba = mosaic_first.render(&geobox, &cmap_plan).await.unwrap();
    let mos_med_rgba = mosaic_median.render(&geobox, &cmap_plan).await.unwrap();

    for (label, out) in [
        ("CogReader", &cog_rgba),
        ("StacReader", &stac_rgba),
        ("MosaicReader(First)", &mos_first_rgba),
        ("MosaicReader(Median)", &mos_med_rgba),
    ] {
        // Bottom-right pixel (15, 15) is valid data -> must have R=240, G=10 (not greyscale!).
        let off = (15 * 16 + 15) * 4;
        assert_eq!(
            out.bytes[off], 240,
            "{label}: custom_colormap R channel ignored"
        );
        assert_eq!(
            out.bytes[off + 1],
            10,
            "{label}: custom_colormap G channel ignored"
        );
        assert_eq!(
            out.bytes[off + 3],
            255,
            "{label}: valid pixel alpha should be 255"
        );
        // Top-left pixel (0, 0) is nodata -> alpha must be 0.
        assert_eq!(out.bytes[3], 0, "{label}: nodata pixel alpha should be 0");
    }
    assert_eq!(cog_rgba.bytes, stac_rgba.bytes);
    assert_eq!(cog_rgba.bytes, mos_first_rgba.bytes);

    // 5. Non-greyscale styles (Dem, Terrain) work on MosaicReader(First), and unsupported
    //    styles on MosaicReader(Median) return NotImplemented instead of silent greyscale.
    let dem_plan = RenderPlan::new(
        RenderStyle::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
            math: None,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let mos_dem = mosaic_first.render(&geobox, &dem_plan).await.unwrap();
    assert_eq!(&mos_dem.bytes[..4], b"\x89PNG");
    let med_dem_err = mosaic_median.render(&geobox, &dem_plan).await;
    assert!(
        matches!(med_dem_err, Err(TilerError::NotImplemented(_))),
        "MosaicReader(Median) must return NotImplemented for Dem, got {med_dem_err:?}"
    );

    let terrain_plan = RenderPlan::new(
        RenderStyle::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium {
                nodata_height: None,
            },
            math: None,
        },
        TilerOutputFormat::Raster(OutputFormat::RawRgba),
    );
    let cog_terr = cog_reader.render(&geobox, &terrain_plan).await.unwrap();
    let mos_terr = mosaic_first.render(&geobox, &terrain_plan).await.unwrap();
    assert_eq!(cog_terr.bytes, mos_terr.bytes);

    // 6. Vector extraction with corner_lattice=true succeeds across all 3 readers.
    let vec_plan = RenderPlan::new(
        RenderStyle::Vector {
            band_1based: 1,
            math: None,
            mode: VectorExtractMode::Contours,
            spec: ContourExtractSpec {
                increment: 20.0,
                minz: Some(20.0),
                maxz: Some(140.0),
                max_levels: 16,
            },
            mvt_extent: 4096,
            mvt_buffer: 64,
            corner_lattice: true,
        },
        TilerOutputFormat::GeoJson,
    );
    let cog_vec = cog_reader.render(&geobox, &vec_plan).await.unwrap();
    let stac_vec = stac_reader.render(&geobox, &vec_plan).await.unwrap();
    let mos_vec = mosaic_first.render(&geobox, &vec_plan).await.unwrap();
    assert!(!cog_vec.bytes.is_empty());
    assert_eq!(cog_vec.bytes, stac_vec.bytes);
    assert_eq!(cog_vec.bytes, mos_vec.bytes);
}

#[tokio::test]
async fn mosaic_point_assets_obeys_tolerate_asset_failure_and_distinguishes_out_of_footprint_1701()
{
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    let store = MemoryByteStore::new();
    let good_cog = make_nodata_wgs84_cog_bytes(16, 16, 1, bounds, -9999.0);
    store.insert("mem://pt_policy/good.tif", good_cog);
    // Overlapping scene with a non-existent/unreadable asset URI ("mem://pt_policy/missing.tif")
    // ranked ahead of the valid scene.
    let cat_with_bad = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://pt_policy/missing.tif".into(),
            bbox_3857,
            priority: 2,
        },
        SceneEntry {
            uri: "mem://pt_policy/good.tif".into(),
            bbox_3857,
            priority: 1,
        },
    ]));

    let ctx = Arc::new(TilerContext::new(store.clone(), 8 * 1024 * 1024));
    let (lon, lat) = (-9.25, 40.25);
    let [mx, my, _, _] = wgs84_bbox_to_3857([lon, lat, lon, lat]);

    // Strict mode (`tolerate_asset_failure = false`): unreadable overlapping asset must error.
    let strict_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&cat_with_bad),
        MosaicQuery {
            tolerate_asset_failure: false,
            ..Default::default()
        },
    );
    let strict_err = strict_reader
        .point_assets(lon, lat, mx, my, &PointOpts::default())
        .await
        .expect_err("strict point_assets must surface unreadable overlapping asset error");
    assert!(
        matches!(strict_err, TilerError::Upstream(_) | TilerError::Io(_)),
        "expected asset fetch error, got {strict_err:?}"
    );

    // Tolerant mode (`tolerate_asset_failure = true`): skips unreadable asset and returns good scene.
    let tolerant_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&cat_with_bad),
        MosaicQuery {
            tolerate_asset_failure: true,
            ..Default::default()
        },
    );
    let pts = tolerant_reader
        .point_assets(lon, lat, mx, my, &PointOpts::default())
        .await
        .expect("tolerant point_assets must succeed with the valid scene");
    assert_eq!(pts.len(), 1);
    assert_eq!(pts[0].name, "mem://pt_policy/good.tif");
    assert!(pts[0].values[0].is_some());

    // Ordinary out-of-footprint remains distinct from open/read failure:
    // Scene 1's catalog bbox overlaps the query point, but its actual COG raster footprint
    // is offset to [-12, 40, -11, 41]. Even in strict mode, out-of-footprint must NOT fail
    // and must fall through to the covering scene.
    let offset_cog = make_nodata_wgs84_cog_bytes(16, 16, 1, [-12.0, 40.0, -11.0, 41.0], -9999.0);
    store.insert("mem://pt_policy/offset.tif", offset_cog);
    let cat_with_oof = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://pt_policy/offset.tif".into(),
            bbox_3857,
            priority: 2,
        },
        SceneEntry {
            uri: "mem://pt_policy/good.tif".into(),
            bbox_3857,
            priority: 1,
        },
    ]));
    let strict_oof_reader = MosaicReader::new(
        Arc::clone(&ctx),
        cat_with_oof,
        MosaicQuery {
            tolerate_asset_failure: false,
            ..Default::default()
        },
    );
    let oof_pts = strict_oof_reader
        .point_assets(lon, lat, mx, my, &PointOpts::default())
        .await
        .expect("ordinary out-of-footprint must not fail strict point_assets");
    assert_eq!(oof_pts.len(), 1);
    assert_eq!(oof_pts[0].name, "mem://pt_policy/good.tif");

    // When no scene produces a value and a candidate failed, surface the remembered failure
    // even if another candidate was out-of-footprint — in BOTH scene orders.
    for (label, scenes) in [
        (
            "failing-first + out-of-footprint-second",
            vec![
                SceneEntry {
                    uri: "mem://pt_policy/missing.tif".into(),
                    bbox_3857,
                    priority: 2,
                },
                SceneEntry {
                    uri: "mem://pt_policy/offset.tif".into(),
                    bbox_3857,
                    priority: 1,
                },
            ],
        ),
        (
            "out-of-footprint-first + failing-second",
            vec![
                SceneEntry {
                    uri: "mem://pt_policy/offset.tif".into(),
                    bbox_3857,
                    priority: 2,
                },
                SceneEntry {
                    uri: "mem://pt_policy/missing.tif".into(),
                    bbox_3857,
                    priority: 1,
                },
            ],
        ),
    ] {
        let cat = Arc::new(InMemoryCatalog::new(scenes));
        let reader = MosaicReader::new(
            Arc::clone(&ctx),
            cat,
            MosaicQuery {
                tolerate_asset_failure: true,
                ..Default::default()
            },
        );
        let err = reader
            .point_assets(lon, lat, mx, my, &PointOpts::default())
            .await
            .expect_err("failing + out-of-footprint must return asset error, not Ok");
        assert!(
            matches!(err, TilerError::Upstream(_) | TilerError::Io(_)),
            "{label}: expected remembered asset error instead of NoContent, got {err:?}"
        );
    }

    // Pure out-of-footprint with no failing candidate still returns NoContent.
    let cat_only_oof = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: "mem://pt_policy/offset.tif".into(),
        bbox_3857,
        priority: 1,
    }]));
    let only_oof_reader = MosaicReader::new(
        Arc::clone(&ctx),
        cat_only_oof,
        MosaicQuery {
            tolerate_asset_failure: true,
            ..Default::default()
        },
    );
    let only_oof_err = only_oof_reader
        .point_assets(lon, lat, mx, my, &PointOpts::default())
        .await
        .expect_err("pure out-of-footprint must return NoContent");
    assert!(
        matches!(only_oof_err, TilerError::Empty),
        "expected NoContent, got {only_oof_err:?}"
    );

    // `render` agrees across methods when no scene draws (#2048): out-of-bounds is an empty
    // image, and a missing asset is an error even when tolerated.
    let wide = wgs84_bbox_to_3857([-10.0, 40.0, -7.0, 41.0]);
    let outside = GeoBox::from_bbox([-8.0, 40.2, -7.8, 40.4], CrsModel::WGS84, 8, 8).unwrap();
    let plan = RenderPlan {
        style: RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        },
        format: TilerOutputFormat::Raster(OutputFormat::Png),
        return_mask: true,
        ..Default::default()
    };
    for uri in ["mem://pt_policy/good.tif", "mem://pt_policy/missing.tif"] {
        for tolerate in [false, true] {
            for method in [Selection::First, Selection::Mean, Selection::Median] {
                let cat = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
                    uri: uri.into(),
                    bbox_3857: wide,
                    priority: 1,
                }]));
                let query = MosaicQuery {
                    pixel_selection: method,
                    tolerate_asset_failure: tolerate,
                    ..Default::default()
                };
                let res = MosaicReader::new(Arc::clone(&ctx), cat, query)
                    .render(&outside, &plan)
                    .await;
                match res {
                    Ok(_) => assert!(
                        uri.ends_with("good.tif"),
                        "{uri} {method:?} tolerate={tolerate}"
                    ),
                    Err(e) => assert!(
                        uri.ends_with("missing.tif") && matches!(e, TilerError::Upstream(_)),
                        "{uri} {method:?} tolerate={tolerate}: {e:?}"
                    ),
                }
            }
        }
    }
}

#[tokio::test]
async fn mosaic_reader_mixed_int_float_scene_order_does_not_truncate() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    let store = MemoryByteStore::new();

    // Scene A: UInt16 constant value 1
    let u16_cog = GeoTiffBuilder::new(8, 8).bounds(bounds).build_raw(
        1,
        GeoTiffSample::U16,
        GeoTiffLayout::Chunky,
        |buf| {
            for _ in 0..64 {
                buf.extend_from_slice(&1u16.to_le_bytes());
            }
        },
    );

    // Scene B: Float32 constant value 2.5
    let f32_cog = GeoTiffBuilder::new(8, 8)
        .bounds(bounds)
        .build_f32_const(&[2.5]);

    store.insert("mem://mixed/int.tif", u16_cog);
    store.insert("mem://mixed/float.tif", f32_cog);
    let ctx = Arc::new(TilerContext::new(store, 0));
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 8, 8).unwrap();

    let int_first = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://mixed/int.tif".into(),
            bbox_3857,
            priority: 2,
        },
        SceneEntry {
            uri: "mem://mixed/float.tif".into(),
            bbox_3857,
            priority: 1,
        },
    ]));
    let float_first = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://mixed/float.tif".into(),
            bbox_3857,
            priority: 2,
        },
        SceneEntry {
            uri: "mem://mixed/int.tif".into(),
            bbox_3857,
            priority: 1,
        },
    ]));

    let query = MosaicQuery {
        pixel_selection: Selection::Mean,
        ..Default::default()
    };
    let buf_int_first = MosaicReader::new(Arc::clone(&ctx), int_first, query.clone())
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("int-first read");
    let buf_float_first = MosaicReader::new(Arc::clone(&ctx), float_first, query)
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("float-first read");

    let vals_int_first = buf_int_first.band_to_f32(0).expect("band 0");
    let vals_float_first = buf_float_first.band_to_f32(0).expect("band 0");
    assert_eq!(vals_int_first.len(), 64);
    for (&a, &b) in vals_int_first.iter().zip(vals_float_first.iter()) {
        assert!(
            (a - 1.75).abs() < 1e-5,
            "int-first mean must not truncate to integer: got {a}, expected 1.75"
        );
        assert!(
            (a - b).abs() < 1e-5,
            "scene order changed mean output: int-first={a} vs float-first={b}"
        );
    }
}

#[tokio::test]
async fn rectangular_two_band_mosaic_raw_f64_returns_exact_96_bytes_and_chw_values() {
    let store = MemoryByteStore::new();
    let bounds = [0.0, 0.0, 3.0, 2.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);

    // 2 bands × 2 rows × 3 cols = 12 samples = 96 bytes as RawF64.
    let band1: [f64; 6] = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
    let band2: [f64; 6] = [20.5, 21.5, 22.5, 23.5, 24.5, 25.5];
    let cog_bytes = GeoTiffBuilder::new(3, 2)
        .bounds(bounds)
        .build_f64_planes(&[band1.to_vec(), band2.to_vec()]);

    store.insert("mem://rect/two_band.tif", cog_bytes);
    let ctx = Arc::new(TilerContext::new(store, 0));
    let catalog = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: "mem://rect/two_band.tif".into(),
        bbox_3857,
        priority: 1,
    }]));
    let mosaic = MosaicReader::new(ctx, catalog, MosaicQuery::default());
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 3, 2).unwrap();
    let plan = RenderPlan::new(
        RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        },
        TilerOutputFormat::Raster(OutputFormat::RawF64),
    );
    let out = mosaic.render(&geobox, &plan).await.expect("mosaic raw_f64");
    assert_eq!(out.bytes.len(), 96, "expected 2*2*3*8 = 96 bytes");
    let decoded: Vec<f64> = out
        .bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    let expected: Vec<f64> = band1.into_iter().chain(band2).collect();
    assert_eq!(decoded, expected);
}

#[tokio::test]
async fn per_scene_where_isnan_does_not_turn_scene_nodata_into_valid_value() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    let store = MemoryByteStore::new();
    let make_1b = |fill: &dyn Fn(usize, usize) -> f32| {
        GeoTiffBuilder::new(8, 8)
            .bounds(bounds)
            .nodata(Some(-9999.0))
            .build_f32_fn(1, |_, x, y| fill(x as usize, y as usize))
    };
    // Scene 1: top-left 4x4 quadrant is nodata (-9999), rest is 100.
    let s1 = make_1b(&|x, y| if x < 4 && y < 4 { -9999.0 } else { 100.0 });
    // Scene 2: fully valid at 500.
    let s2 = make_1b(&|_, _| 500.0);
    store.insert("mem://nan_expr/s1.tif", s1);
    store.insert("mem://nan_expr/s2.tif", s2);

    let ctx = Arc::new(TilerContext::new(store, 0));
    let catalog = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://nan_expr/s1.tif".into(),
            bbox_3857,
            priority: 2,
        },
        SceneEntry {
            uri: "mem://nan_expr/s2.tif".into(),
            bbox_3857,
            priority: 1,
        },
    ]));
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 8, 8).unwrap();
    let prog = crate::ExprProgram::compile("where(isnan(b1), 0, b1)").unwrap();
    let opts = ReadOpts {
        bands: BandSelection::Expr(prog),
        resample: cogzilla_kernel::ResampleMode::Nearest,
        ..Default::default()
    };

    // First: top-left pixel must come from scene 2 (500), NOT scene 1's `0` fill.
    let first_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&catalog),
        MosaicQuery {
            pixel_selection: Selection::First,
            ..Default::default()
        },
    );
    let first_buf = first_reader.read(&geobox, &opts).await.unwrap();
    let first_p = first_buf.band_to_f32(0).unwrap();
    assert_eq!(
        first_p[0], 500.0,
        "First must fall through to scene 2 where scene 1 is nodata"
    );
    assert_eq!(
        first_p[7 * 8 + 7],
        100.0,
        "First keeps scene 1 where scene 1 is valid"
    );

    // Mean: top-left pixel has only scene 2 valid -> 500 (not 250).
    let mean_reader = MosaicReader::new(
        ctx,
        catalog,
        MosaicQuery {
            pixel_selection: Selection::Mean,
            ..Default::default()
        },
    );
    let mean_buf = mean_reader.read(&geobox, &opts).await.unwrap();
    let mean_p = mean_buf.band_to_f32(0).unwrap();
    assert_eq!(
        mean_p[0], 500.0,
        "Mean must average only valid scenes (500, not 250)"
    );
    assert_eq!(
        mean_p[7 * 8 + 7],
        300.0,
        "Mean averages (100 + 500) / 2 = 300"
    );

    // 2-band partial nodata: pixel (0,0) has both b1 and b2 nodata (must fall through to
    // scene 2), while pixel (1,0) has b1=nodata and b2=77 (scene 1 IS valid there, so
    // `where(isnan(b1), b2, b1)` must recover 77.0 without over-masking).
    let make_2b = |fill: &dyn Fn(usize, usize) -> (f32, f32)| {
        GeoTiffBuilder::new(8, 8)
            .bounds(bounds)
            .nodata(Some(-9999.0))
            .build_f32_fn(2, |b, x, y| {
                let (v1, v2) = fill(x as usize, y as usize);
                if b == 0 { v1 } else { v2 }
            })
    };
    let store2 = MemoryByteStore::new();
    store2.insert(
        "mem://nan_expr2/s1.tif",
        make_2b(&|x, y| {
            if x == 0 && y == 0 {
                (-9999.0, -9999.0)
            } else if x == 1 && y == 0 {
                (-9999.0, 77.0)
            } else {
                (100.0, 200.0)
            }
        }),
    );
    store2.insert("mem://nan_expr2/s2.tif", make_2b(&|_, _| (500.0, 600.0)));
    let ctx2 = Arc::new(TilerContext::new(store2, 0));
    let cat2 = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://nan_expr2/s1.tif".into(),
            bbox_3857,
            priority: 2,
        },
        SceneEntry {
            uri: "mem://nan_expr2/s2.tif".into(),
            bbox_3857,
            priority: 1,
        },
    ]));
    let prog2 = crate::ExprProgram::compile("where(isnan(b1), b2, b1)").unwrap();
    let opts2 = ReadOpts {
        bands: BandSelection::Expr(prog2),
        resample: cogzilla_kernel::ResampleMode::Nearest,
        ..Default::default()
    };
    let r2 = MosaicReader::new(
        ctx2,
        cat2,
        MosaicQuery {
            pixel_selection: Selection::First,
            ..Default::default()
        },
    );
    let buf2 = r2.read(&geobox, &opts2).await.unwrap();
    let p2 = buf2.band_to_f32(0).unwrap();
    assert_eq!(
        p2[0], 500.0,
        "all-nodata pixel in scene 1 must still fall through to scene 2"
    );
    assert_eq!(
        p2[1], 77.0,
        "partial-nodata pixel with valid b2 must recover b2=77 from scene 1"
    );
    assert_eq!(p2[2], 100.0, "fully valid pixel keeps b1=100 from scene 1");
}

#[tokio::test]
async fn quality_expr_scores_raw_scene_bands_when_expression_narrows_outputs() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    let store = MemoryByteStore::new();
    let make_2b = |b1: f32, b2: f32| {
        GeoTiffBuilder::new(4, 4)
            .bounds(bounds)
            .build_f32_const(&[b1, b2])
    };
    store.insert("mem://qexpr/s1.tif", make_2b(10.0, 1.0));
    store.insert("mem://qexpr/s2.tif", make_2b(20.0, 9.0));

    let ctx = Arc::new(TilerContext::new(store, 0));
    let catalog = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://qexpr/s1.tif".into(),
            bbox_3857,
            priority: 1,
        },
        SceneEntry {
            uri: "mem://qexpr/s2.tif".into(),
            bbox_3857,
            priority: 2,
        },
    ]));
    let mosaic = MosaicReader::new(
        ctx,
        catalog,
        MosaicQuery {
            pixel_selection: Selection::QualityHigh,
            quality_expr: Some("b2".into()),
            ..Default::default()
        },
    );
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 4, 4).unwrap();
    let prog = crate::ExprProgram::compile("b1").unwrap();
    let opts = ReadOpts {
        bands: BandSelection::Expr(prog),
        resample: cogzilla_kernel::ResampleMode::Nearest,
        ..Default::default()
    };
    let buf = mosaic
        .read(&geobox, &opts)
        .await
        .expect("quality_expr=b2 with expr=b1");
    let p = buf.band_to_f32(0).unwrap();
    assert_eq!(
        p[0], 20.0,
        "scene 2 has higher raw b2 (9 > 1), so output b1 must be 20"
    );

    // Matching-band-count case: quality_expr=b1 with expression="100 - b1".
    // Scoring raw b1 picks scene 2 (raw 20 > 10) -> output 100 - 20 = 80.
    // Scoring post-expression would wrongly pick scene 1 (90 > 80) -> output 90.
    let mosaic_inv = MosaicReader::new(
        Arc::clone(&mosaic.ctx),
        Arc::clone(&mosaic.catalog),
        MosaicQuery {
            pixel_selection: Selection::QualityHigh,
            quality_expr: Some("b1".into()),
            ..Default::default()
        },
    );
    let inv_prog = crate::ExprProgram::compile("100 - b1").unwrap();
    let inv_opts = ReadOpts {
        bands: BandSelection::Expr(inv_prog),
        resample: cogzilla_kernel::ResampleMode::Nearest,
        ..Default::default()
    };
    let inv_buf = mosaic_inv
        .read(&geobox, &inv_opts)
        .await
        .expect("quality_expr=b1 with expr=100-b1");
    let inv_p = inv_buf.band_to_f32(0).unwrap();
    assert_eq!(
        inv_p[0], 80.0,
        "quality_expr=b1 must score raw b1 (20 > 10 -> 100-20=80), not post-expression (90 > 80)"
    );
}

#[tokio::test]
async fn mean_of_square_expression_evaluates_per_scene_through_mosaic_reader_read() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    let store = MemoryByteStore::new();
    let make_const = |v: f32| {
        GeoTiffBuilder::new(4, 4)
            .bounds(bounds)
            .build_f32_const(&[v])
    };
    store.insert("mem://sq/s1.tif", make_const(2.0));
    store.insert("mem://sq/s2.tif", make_const(4.0));

    let ctx = Arc::new(TilerContext::new(store, 0));
    let catalog = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://sq/s1.tif".into(),
            bbox_3857,
            priority: 1,
        },
        SceneEntry {
            uri: "mem://sq/s2.tif".into(),
            bbox_3857,
            priority: 2,
        },
    ]));
    let mosaic = MosaicReader::new(
        ctx,
        catalog,
        MosaicQuery {
            pixel_selection: Selection::Mean,
            ..Default::default()
        },
    );
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 4, 4).unwrap();
    let prog = crate::ExprProgram::compile("b1 * b1").unwrap();
    let opts = ReadOpts {
        bands: BandSelection::Expr(prog),
        resample: cogzilla_kernel::ResampleMode::Nearest,
        ..Default::default()
    };
    let buf = mosaic.read(&geobox, &opts).await.unwrap();
    let p = buf.band_to_f32(0).unwrap();
    assert!(
        (p[0] - 10.0).abs() < 1e-5,
        "Mean(b1*b1) of [2, 4] must be 10.0, got {}",
        p[0]
    );

    // Same invariant through `MosaicReader::render` (must not evaluate post-fold as (3^2 = 9)).
    let mut plan = crate::plan::RenderPlan::new(
        RenderStyle::ExprVm {
            prog: crate::ExprProgram::compile("b1 * b1").unwrap(),
            rescale: (0.0, 255.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        },
        crate::plan::TilerOutputFormat::Raster(OutputFormat::RawF32),
    );
    plan.resample = cogzilla_kernel::ResampleMode::Nearest;
    let out = mosaic.render(&geobox, &plan).await.unwrap();
    let rendered = f32::from_le_bytes(out.bytes[..4].try_into().unwrap());
    assert!(
        (rendered - 10.0).abs() < 1e-5,
        "Mean(b1*b1) via render must be 10.0 (not 9.0), got {rendered}"
    );
}

#[tokio::test]
async fn south_up_mean_mosaic_geotiff_preserves_affine_and_first_rejects_south_up() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    let store = MemoryByteStore::new();
    let ramp = GeoTiffBuilder::new(8, 8)
        .bounds(bounds)
        .build_f32_fn(1, |_, col, row| (row * 10 + col) as f32);
    store.insert("mem://south_up/ramp.tif", ramp);

    let ctx = Arc::new(TilerContext::new(store.clone(), 0));
    let catalog = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: "mem://south_up/ramp.tif".into(),
        bbox_3857,
        priority: 1,
    }]));
    // South-up GeoBox (e > 0): row 0 is at y = 40.0 (south), row 7 at y = 41.0 (north).
    let south_up = GeoBox::new(
        CrsModel::WGS84,
        cogzilla_raster::Affine2D::from_gdal([-10.0, 1.0 / 8.0, 0.0, 40.0, 0.0, 1.0 / 8.0]),
        8,
        8,
    )
    .unwrap();
    let north_up = GeoBox::from_bbox(bounds, CrsModel::WGS84, 8, 8).unwrap();

    let plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        },
        TilerOutputFormat::GeoTiff(cogzilla_tiff::geotiff::GeoTiffWriteOptions::default()),
    );

    // Mean mosaic to GeoTIFF on south-up GeoBox must preserve its affine so reading back
    // on a north-up grid yields NW=0, SW=70 (not flipped!).
    let mean_mosaic = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&catalog),
        MosaicQuery {
            pixel_selection: Selection::Mean,
            ..Default::default()
        },
    );
    let out = mean_mosaic.render(&south_up, &plan).await.unwrap();
    store.insert("mem://south_up/out.tif", out.bytes.to_vec());
    let roundtrip_ctx = Arc::new(TilerContext::new(store, 0));
    let reader = CogReader::open(roundtrip_ctx, "mem://south_up/out.tif")
        .await
        .unwrap();
    let rt = reader
        .read(
            &north_up,
            &ReadOpts {
                resample: cogzilla_kernel::ResampleMode::Nearest,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let p = rt.band_to_f32(0).unwrap();
    assert!(
        (p[0] - 0.0).abs() < 1e-4,
        "NW pixel must be 0, got {}",
        p[0]
    );
    assert!(
        (p[7 * 8] - 70.0).abs() < 1e-4,
        "SW pixel must be 70, got {}",
        p[7 * 8]
    );

    // First render path is envelope-only and must reject south-up GeoBox explicitly.
    let first_mosaic = MosaicReader::new(
        Arc::clone(&ctx),
        catalog,
        MosaicQuery {
            pixel_selection: Selection::First,
            ..Default::default()
        },
    );
    let err = first_mosaic.render(&south_up, &plan).await.unwrap_err();
    assert!(
        matches!(err, TilerError::NotImplemented(_)),
        "expected NotImplemented for south-up First render, got {err:?}"
    );

    // MultiCogReader read and render paths preserve south-up GeoBox affine & pixel orientation (#1903).
    let opened = ctx.open_cog("mem://south_up/ramp.tif").await.unwrap();
    let multi = crate::multi_cog::MultiCogReader::new(ctx, vec![opened]);
    let mbuf = multi.read(&south_up, &ReadOpts::default()).await.unwrap();
    assert_eq!(mbuf.geobox.affine, south_up.affine);
    let mp = mbuf.band_to_f32(0).unwrap();
    assert!((mp[0] - 70.0).abs() < 1e-4 && (mp[7 * 8] - 0.0).abs() < 1e-4);
    assert!(multi.render(&south_up, &plan).await.is_ok());
}

#[tokio::test]
async fn mosaic_reader_quality_expr_mixed_mean_and_last_band_negative_nodata() {
    use cogzilla_catalog::{InMemoryCatalog, SceneEntry};

    let bbox = [0.0, 0.0, 1.0, 1.0];
    let bbox_3857 = wgs84_bbox_to_3857(bbox);
    let geobox = GeoBox::from_bbox(bbox, CrsModel::WGS84, 4, 4).unwrap();

    let make_cog = |bands: usize, kind: SampleType, nodata: Option<f64>, vals: &[f64]| -> Vec<u8> {
        let mut data = Vec::with_capacity(bands * 16);
        for &v in vals {
            data.extend(std::iter::repeat_n(v, 16));
        }
        GeoTiffBuilder::new(4, 4)
            .bounds(bbox)
            .nodata(nodata)
            .build_typed_f64(kind, bands, &data)
    };

    let store = cogzilla_io::MemoryByteStore::new();
    store.insert(
        "mem://mr_qe_a.tif",
        make_cog(2, SampleType::Float32, None, &[20.0, 90.0]),
    );
    store.insert(
        "mem://mr_qe_b.tif",
        make_cog(2, SampleType::Float32, None, &[80.0, 10.0]),
    );
    store.insert(
        "mem://mr_u16.tif",
        make_cog(1, SampleType::Uint16, None, &[2.0]),
    );
    store.insert(
        "mem://mr_f32.tif",
        make_cog(1, SampleType::Float32, None, &[1.5]),
    );
    store.insert(
        "mem://mr_lb_s1.tif",
        make_cog(2, SampleType::Float32, Some(-9999.0), &[10.0, -9999.0]),
    );
    store.insert(
        "mem://mr_lb_s2.tif",
        make_cog(2, SampleType::Float32, Some(-9999.0), &[20.0, -5.0]),
    );
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));

    let make_catalog = |uris: &[&str]| -> Arc<InMemoryCatalog> {
        Arc::new(InMemoryCatalog::new(
            uris.iter()
                .enumerate()
                .map(|(i, u)| SceneEntry {
                    uri: (*u).to_string(),
                    bbox_3857,
                    priority: i as i64 + 1,
                })
                .collect(),
        ))
    };

    // 1. quality_expr="b2" + expression="b1" -> QualityHigh=20.0, QualityLow=80.0
    let qe_cat = make_catalog(&["mem://mr_qe_a.tif", "mem://mr_qe_b.tif"]);
    let prog = ExprProgram::compile("b1").unwrap();
    for (sel, expected) in [
        (Selection::QualityHigh, 20.0f32),
        (Selection::QualityLow, 80.0f32),
    ] {
        let reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&qe_cat),
            MosaicQuery {
                pixel_selection: sel,
                quality_expr: Some("b2".into()),
                ..Default::default()
            },
        );
        let buf = reader
            .read(
                &geobox,
                &ReadOpts {
                    bands: BandSelection::Expr(prog.clone()),
                    resample: cogzilla_kernel::ResampleMode::Nearest,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let p = buf.band_to_f32(0).unwrap();
        assert!(
            p.iter().all(|&v| (v - expected).abs() < 1e-4),
            "selection={sel:?}: expected {expected}, got {:?}",
            &p[..4]
        );
    }

    // 2. Order-independent mixed-type Mean ([Uint16, Float32] and [Float32, Uint16]) -> 1.75 + Float32
    for uris in [
        ["mem://mr_u16.tif", "mem://mr_f32.tif"],
        ["mem://mr_f32.tif", "mem://mr_u16.tif"],
    ] {
        let cat = make_catalog(&uris);
        let reader = MosaicReader::new(
            Arc::clone(&ctx),
            cat,
            MosaicQuery {
                pixel_selection: Selection::Mean,
                ..Default::default()
            },
        );
        let buf = reader
            .read(
                &geobox,
                &ReadOpts {
                    resample: cogzilla_kernel::ResampleMode::Nearest,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(buf.band_meta[0].source_sample_type, SampleType::Float32);
        let p = buf.band_to_f32(0).unwrap();
        assert!(
            p.iter().all(|&v| (v - 1.75).abs() < 1e-4),
            "uris={uris:?}: expected 1.75, got {:?}",
            &p[..4]
        );
    }

    // 3. Negative-sentinel LastBandHigh absent_as uses declared source nodata (-9999.0)
    let lb_cat = make_catalog(&["mem://mr_lb_s1.tif", "mem://mr_lb_s2.tif"]);
    let lb_reader = MosaicReader::new(
        Arc::clone(&ctx),
        lb_cat,
        MosaicQuery {
            pixel_selection: Selection::LastBandHigh,
            ..Default::default()
        },
    );
    let lb_buf = lb_reader
        .read(
            &geobox,
            &ReadOpts {
                resample: cogzilla_kernel::ResampleMode::Nearest,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let lb_p = lb_buf.band_to_f32(0).unwrap();
    assert!(
        lb_p.iter().all(|&v| (v - 20.0).abs() < 1e-4),
        "LastBandHigh negative sentinel: expected 20.0, got {:?}",
        &lb_p[..4]
    );
}

#[tokio::test]
async fn issue_1885_pruning_fallback_fills_nodata_holes_and_short_circuits_opaque_front() {
    use cogzilla_catalog::CatalogScene;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Mock catalog mimicking GeoParquet footprint coverage pruning:
    /// when `allow_coverage_pruning` is true, returns only the front scene whose footprint
    /// covers the requested grid; when false, returns the full ordered scene list.
    struct MockPruningCatalog {
        scenes: Vec<CatalogScene>,
        bounds: [f64; 4],
        pruned_queries: AtomicUsize,
        unpruned_queries: AtomicUsize,
    }

    impl MockPruningCatalog {
        fn new(uris: &[&str], bounds: [f64; 4]) -> Self {
            let scenes = uris
                .iter()
                .enumerate()
                .map(|(i, uri)| {
                    let mut assets = BTreeMap::new();
                    assets.insert("visual".to_string(), (*uri).to_string());
                    CatalogScene {
                        id: Some(format!("scene-{i}")),
                        collection: None,
                        bbox_wgs84: Some(bounds),
                        assets,
                    }
                })
                .collect();
            Self {
                scenes,
                bounds,
                pruned_queries: AtomicUsize::new(0),
                unpruned_queries: AtomicUsize::new(0),
            }
        }

        fn reset_counts(&self) {
            self.pruned_queries.store(0, Ordering::SeqCst);
            self.unpruned_queries.store(0, Ordering::SeqCst);
        }
    }

    impl SceneCatalog for MockPruningCatalog {
        fn len(&self) -> usize {
            self.scenes.len()
        }

        fn query_bbox_3857(
            &self,
            _min_x: f64,
            _min_y: f64,
            _max_x: f64,
            _max_y: f64,
        ) -> Vec<String> {
            self.scenes
                .iter()
                .filter_map(|s| s.assets.get("visual").cloned())
                .collect()
        }

        fn query_scenes_3857_async<'a>(
            &'a self,
            q: &'a CatalogQuery,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<Vec<CatalogScene>, cogzilla_catalog::CatalogError>,
                    > + Send
                    + 'a,
            >,
        > {
            let out = if q.allow_coverage_pruning {
                self.pruned_queries.fetch_add(1, Ordering::SeqCst);
                self.scenes.iter().take(1).cloned().collect()
            } else {
                self.unpruned_queries.fetch_add(1, Ordering::SeqCst);
                self.scenes.clone()
            };
            Box::pin(async move { Ok(out) })
        }

        fn bounds_wgs84(&self) -> Option<[f64; 4]> {
            Some(self.bounds)
        }
    }

    let bounds = [-2.0, -2.0, 48.0, 44.0];
    let make_u32_tif = |top_val: u32, bottom_val: u32| -> bytes::Bytes {
        GeoTiffBuilder::new(256, 256)
            .bounds(bounds)
            .nodata(Some(0.0))
            .build_raw(1, GeoTiffSample::U32, GeoTiffLayout::Chunky, |buf| {
                for y in 0..256u32 {
                    let v = if y < 128 { top_val } else { bottom_val };
                    for _x in 0..256u32 {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
            })
            .into()
    };

    let store = MemoryByteStore::new();
    // Front scene A: 17 in top half, nodata (0) in bottom half.
    store.insert("mem://issue1885_a.tif", make_u32_tif(17, 0));
    // Rear scene B: 93 everywhere.
    store.insert("mem://issue1885_b.tif", make_u32_tif(93, 93));
    // Opaque front scene: 17 everywhere (no nodata holes).
    store.insert("mem://issue1885_opaque.tif", make_u32_tif(17, 17));
    // Note: `mem://issue1885_missing_rear.tif` is intentionally NOT inserted into `store`
    // so any attempt to open it with `tolerate_asset_failure: false` immediately fails.
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let geobox = GeoBox::from_tms_tile(tms, 3, 4, 3, Some(256)).unwrap();
    let read_opts = ReadOpts {
        resample: cogzilla_kernel::ResampleMode::Nearest,
        return_mask: true,
        ..Default::default()
    };

    // 1. Selection::First read with pruned catalog falls back to unpruned rear scene B.
    let cat = Arc::new(MockPruningCatalog::new(
        &["mem://issue1885_a.tif", "mem://issue1885_b.tif"],
        bounds,
    ));
    let first_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&cat),
        MosaicQuery {
            assets: vec!["visual".into()],
            pixel_selection: Selection::First,
            tolerate_asset_failure: false,
            ..Default::default()
        },
    );
    let (buf, scenes_eval) = first_reader
        .read_with_scene_count(&geobox, &read_opts)
        .await
        .unwrap();
    assert_eq!(scenes_eval, 2);
    assert_eq!(cat.pruned_queries.load(Ordering::SeqCst), 1);
    assert_eq!(cat.unpruned_queries.load(Ordering::SeqCst), 1);
    let plane = buf.band_to_f32(0).unwrap();
    let alpha = buf.mask.to_alpha_vec(256 * 256);
    assert!(
        alpha.iter().all(|&a| a == 255),
        "expected all 65,536 pixels valid after rear-scene fallback"
    );
    let count_17 = plane.iter().filter(|&&v| (v - 17.0).abs() < 1e-4).count();
    let count_93 = plane.iter().filter(|&&v| (v - 93.0).abs() < 1e-4).count();
    assert_eq!(count_17, 34_304);
    assert_eq!(count_93, 31_232);
    assert_eq!(count_17 + count_93, 65_536);

    // 2. Selection::Highest control confirms all 65,536 pixels are 93.
    cat.reset_counts();
    let highest_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&cat),
        MosaicQuery {
            assets: vec!["visual".into()],
            pixel_selection: Selection::Highest,
            tolerate_asset_failure: false,
            ..Default::default()
        },
    );
    let high_buf = highest_reader.read(&geobox, &read_opts).await.unwrap();
    let high_plane = high_buf.band_to_f32(0).unwrap();
    assert_eq!(
        high_plane
            .iter()
            .filter(|&&v| (v - 93.0).abs() < 1e-4)
            .count(),
        65_536
    );
    assert_eq!(cat.pruned_queries.load(Ordering::SeqCst), 0);
    assert_eq!(cat.unpruned_queries.load(Ordering::SeqCst), 1);

    // 3. Styled XYZ tile fast path (MosaicReader::render on WebMercatorQuad 3/4/3).
    cat.reset_counts();
    let xyz_plan = RenderPlan {
        style: RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        },
        resample: cogzilla_kernel::ResampleMode::Nearest,
        format: TilerOutputFormat::Raster(OutputFormat::RawRgba),
        return_mask: true,
        ..Default::default()
    };
    let xyz_out = first_reader.render(&geobox, &xyz_plan).await.unwrap();
    assert_eq!(xyz_out.bytes.len(), 256 * 256 * 4);
    let mut xyz_17 = 0usize;
    let mut xyz_93 = 0usize;
    for px in xyz_out.bytes.chunks_exact(4) {
        assert_eq!(px[3], 255, "styled XYZ tile must have no transparent holes");
        if px[0] == 17 {
            xyz_17 += 1;
        } else if px[0] == 93 {
            xyz_93 += 1;
        }
    }
    assert_eq!(xyz_17, 34_304);
    assert_eq!(xyz_93, 31_232);

    // 4. Selection::First bbox path (render_first_selection_bbox via nodata_override).
    cat.reset_counts();
    let bbox_plan = RenderPlan {
        style: RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        },
        resample: cogzilla_kernel::ResampleMode::Nearest,
        format: TilerOutputFormat::Raster(OutputFormat::RawF32),
        nodata_override: Some(0.0),
        return_mask: true,
        ..Default::default()
    };
    let bbox_out = first_reader.render(&geobox, &bbox_plan).await.unwrap();
    assert_eq!(cat.pruned_queries.load(Ordering::SeqCst), 1);
    assert_eq!(cat.unpruned_queries.load(Ordering::SeqCst), 1);
    assert_eq!(bbox_out.bytes.len(), 256 * 256 * 4);
    let bbox_vals: Vec<f32> = bbox_out
        .bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        bbox_vals
            .iter()
            .filter(|&&v| (v - 17.0).abs() < 1e-4)
            .count(),
        34_304
    );
    assert_eq!(
        bbox_vals
            .iter()
            .filter(|&&v| (v - 93.0).abs() < 1e-4)
            .count(),
        31_232
    );

    // 5. Opaque front-scene control: stops after front scene, never queries unpruned
    //    (for read & bbox) and NEVER opens the missing rear TIFF across all three paths.
    let opaque_cat = Arc::new(MockPruningCatalog::new(
        &[
            "mem://issue1885_opaque.tif",
            "mem://issue1885_missing_rear.tif",
        ],
        bounds,
    ));
    let opaque_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&opaque_cat),
        MosaicQuery {
            assets: vec!["visual".into()],
            pixel_selection: Selection::First,
            tolerate_asset_failure: false,
            ..Default::default()
        },
    );
    let (op_buf, op_scenes) = opaque_reader
        .read_with_scene_count(&geobox, &read_opts)
        .await
        .unwrap();
    assert_eq!(op_scenes, 1);
    assert_eq!(opaque_cat.pruned_queries.load(Ordering::SeqCst), 1);
    assert_eq!(opaque_cat.unpruned_queries.load(Ordering::SeqCst), 0);
    assert!(
        op_buf
            .band_to_f32(0)
            .unwrap()
            .iter()
            .all(|&v| (v - 17.0).abs() < 1e-4)
    );

    // Styled XYZ tile fast path also never opens the rear TIFF when front is opaque.
    let op_xyz = opaque_reader.render(&geobox, &xyz_plan).await.unwrap();
    assert!(
        op_xyz
            .bytes
            .chunks_exact(4)
            .all(|px| px[0] == 17 && px[3] == 255)
    );

    // Bbox First path also stops after opaque front scene without unpruned query or rear open.
    opaque_cat.reset_counts();
    let op_bbox = opaque_reader.render(&geobox, &bbox_plan).await.unwrap();
    assert_eq!(opaque_cat.pruned_queries.load(Ordering::SeqCst), 1);
    assert_eq!(opaque_cat.unpruned_queries.load(Ordering::SeqCst), 0);
    assert!(
        op_bbox
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .all(|v| (v - 17.0).abs() < 1e-4)
    );

    // 6. `max_scenes = 1` is respected: does not fall back to a second scene.
    let capped_cat = Arc::new(MockPruningCatalog::new(
        &["mem://issue1885_a.tif", "mem://issue1885_missing_rear.tif"],
        bounds,
    ));
    let capped_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&capped_cat),
        MosaicQuery {
            assets: vec!["visual".into()],
            pixel_selection: Selection::First,
            max_scenes: 1,
            tolerate_asset_failure: false,
            ..Default::default()
        },
    );
    let (cap_buf, cap_scenes) = capped_reader
        .read_with_scene_count(&geobox, &read_opts)
        .await
        .unwrap();
    assert_eq!(cap_scenes, 1);
    assert_eq!(capped_cat.pruned_queries.load(Ordering::SeqCst), 1);
    assert_eq!(capped_cat.unpruned_queries.load(Ordering::SeqCst), 0);
    let cap_alpha = cap_buf.mask.to_alpha_vec(256 * 256);
    assert_eq!(cap_alpha.iter().filter(|&&a| a == 255).count(), 34_304);
    assert_eq!(cap_alpha.iter().filter(|&&a| a == 0).count(), 31_232);
}

#[tokio::test]
async fn expr_multi_count_and_last_band_high_match_band_meta_count() {
    let store = MemoryByteStore::new();
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    store.insert(
        "mem://expr_meta_a.tif",
        make_nodata_wgs84_cog_bytes(4, 4, 2, bounds, -9999.0),
    );
    store.insert(
        "mem://expr_meta_b.tif",
        make_nodata_wgs84_cog_bytes(4, 4, 2, bounds, -9999.0),
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let cat = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://expr_meta_a.tif".into(),
            bbox_3857,
            priority: 1,
        },
        SceneEntry {
            uri: "mem://expr_meta_b.tif".into(),
            bbox_3857,
            priority: 2,
        },
    ]));
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 4, 4).unwrap();
    let exprs = vec![
        crate::ExprProgram::compile("b1").unwrap(),
        crate::ExprProgram::compile("b2").unwrap(),
    ];
    let read_opts = ReadOpts {
        bands: BandSelection::ExprMulti(exprs),
        ..Default::default()
    };

    for (selection, expected_name) in [
        (Selection::Count, "count"),
        (Selection::LastBandHigh, "expr1"),
    ] {
        let reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&cat),
            MosaicQuery {
                pixel_selection: selection,
                ..Default::default()
            },
        );
        let buf = reader.read(&geobox, &read_opts).await.unwrap();
        buf.validate()
            .expect("band_meta count must match output planes");
        assert_eq!(buf.band_meta.len(), 1);
        assert_eq!(buf.band_meta[0].name, expected_name);
    }
}

#[tokio::test]
async fn integer_npy_mosaic_matches_cog_reader_2097() {
    let bbox = [0.0, 0.0, 5.0, 1.0];
    let grid = GeoBox::from_bbox(bbox, CrsModel::WEB_MERCATOR, 5, 1).unwrap();
    let base = 1_u64 << 53;
    for (sample, max, fourth) in [
        (GeoTiffSample::I64, i64::MAX as u64, (i64::MIN + 1) as u64),
        (GeoTiffSample::U64, u64::MAX, u64::MAX - 1),
    ] {
        let store = MemoryByteStore::new();
        let full = [base + 1, base + 2, max, fourth, 0];
        for (name, values) in [
            ("full", full),
            ("lower", [base, base + 1, max - 1, fourth, 0]),
            ("front", [base + 1, 0, 0, fourth, 0]),
            ("rear", [0, base + 2, max, 0, 0]),
        ] {
            let tif = GeoTiffBuilder::new(5, 1)
                .bounds(bbox)
                .epsg(3857)
                .nodata(Some(0.0))
                .build_raw(1, sample, GeoTiffLayout::Chunky, |buf| {
                    for v in values {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                });
            store.insert(format!("mem://{name}.tif"), tif);
        }
        let ctx = Arc::new(TilerContext::new(store, 0));
        let cog = CogReader::open(Arc::clone(&ctx), "mem://full.tif")
            .await
            .unwrap();
        for return_mask in [false, true] {
            let mut plan = RenderPlan::new(
                RenderStyle::default(),
                TilerOutputFormat::Raster(OutputFormat::NpyF64),
            );
            plan.resample = cogzilla_kernel::ResampleMode::Nearest;
            plan.return_mask = return_mask;
            let want = cog.render(&grid, &plan).await.unwrap().bytes;
            let body = 10 + usize::from(u16::from_le_bytes([want[8], want[9]]));
            for (&value, word) in full.iter().zip(want[body..].chunks_exact(8)) {
                assert_eq!(word, value.to_le_bytes());
            }
            for (method, names) in [
                (Selection::First, &["full"][..]),
                (Selection::First, &["front", "rear"]),
                (Selection::Highest, &["lower", "full"]),
                (Selection::LastBandHigh, &["lower", "full"]),
                (Selection::LastBandLow, &["front", "rear"]),
                (Selection::Lowest, &["front", "rear"]),
                (Selection::Medoid, &["front", "rear"]),
                (Selection::QualityHigh, &["front", "rear"]),
            ] {
                let scenes = names
                    .iter()
                    .enumerate()
                    .map(|(i, name)| SceneEntry {
                        uri: format!("mem://{name}.tif"),
                        bbox_3857: bbox,
                        priority: 2 - i as i64,
                    })
                    .collect();
                let mosaic = MosaicReader::new(
                    Arc::clone(&ctx),
                    Arc::new(InMemoryCatalog::new(scenes)),
                    MosaicQuery {
                        pixel_selection: method,
                        quality_expr: method.accepts_quality_expr().then(|| "b1".to_string()),
                        ..Default::default()
                    },
                );
                let mut plan = plan.clone();
                if method.by_last_band() {
                    plan.style = RenderStyle::MultiBand {
                        bands_1based: vec![1, 1],
                    };
                }
                let got = mosaic.render(&grid, &plan).await.unwrap().bytes;
                assert_eq!(
                    got, want,
                    "{sample:?} {method:?} {names:?} mask={return_mask}"
                );
            }
        }
    }
}

/// #2059: TiTiler reads each scene into its own integer type (GDAL rounds a resampled value
/// to the nearest) before the pixel selection, and casts the selection's result back.
#[tokio::test]
async fn resampled_uint8_two_scene_npy_f64_matches_cog_reader_2059() {
    let [min_x, min_y, max_x, max_y] =
        cogzilla_proj::tile_bounds_3857(cogzilla_proj::TileCoord::new(4, 8, 5)).to_array();
    let bbox_3857 = [min_x, min_y, max_x, max_y];
    let store = MemoryByteStore::new();
    type Pixel = fn(u32, u32) -> u32;
    let rasters: [(&str, Pixel); 5] = [
        ("u8", |x, y| (x * 7 + y * 3) % 251),
        ("18_20", |x, _| 18 + 2 * (x % 2)),
        ("20_22", |x, _| 20 + 2 * (x % 2)),
        ("19", |_, _| 19),
        ("20", |_, _| 20),
    ];
    for (name, value) in rasters {
        let cog = GeoTiffBuilder::new(256, 256)
            .bounds(bbox_3857)
            .epsg(3857)
            .build_raw(1, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
                for y in 0u32..256 {
                    for x in 0u32..256 {
                        buf.extend_from_slice(&[value(x, y) as u8]);
                    }
                }
            });
        store.insert(format!("mem://r2059/{name}.tif"), cog);
    }
    let ctx = Arc::new(TilerContext::new(store, 0));
    let mosaic = |selection, names: [&str; 2]| {
        let scenes = names.iter().zip([2, 1]).map(|(name, priority)| SceneEntry {
            uri: format!("mem://r2059/{name}.tif"),
            bbox_3857,
            priority,
        });
        MosaicReader::new(
            Arc::clone(&ctx),
            Arc::new(InMemoryCatalog::new(scenes.collect())),
            MosaicQuery {
                pixel_selection: selection,
                ..Default::default()
            },
        )
    };
    // The first band plane of an `.npy`, whatever its dtype.
    let band = |npy: &[u8], n: usize| -> Vec<f64> {
        let body = 10 + usize::from(u16::from_le_bytes([npy[8], npy[9]]));
        let header = std::str::from_utf8(&npy[10..body]).unwrap();
        let body = &npy[body..];
        if header.contains("'|u1'") {
            body[..n].iter().map(|&v| f64::from(v)).collect()
        } else if header.contains("'<f4'") {
            body.as_chunks::<4>().0[..n]
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)))
                .collect()
        } else {
            assert!(header.contains("'<f8'"), "{header}");
            body.as_chunks::<8>().0[..n]
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect()
        }
    };
    let plan = |format, return_mask| {
        let mut plan = RenderPlan::new(RenderStyle::default(), TilerOutputFormat::Raster(format));
        plan.return_mask = return_mask;
        plan
    };

    // On the grid, bilinear lands a hair below whole numbers (18.999999999999996).
    let geobox = GeoBox::from_bbox(bbox_3857, CrsModel::WEB_MERCATOR, 256, 256).unwrap();
    let cog_reader = CogReader::open(Arc::clone(&ctx), "mem://r2059/u8.tif")
        .await
        .unwrap();
    for selection in [Selection::First, Selection::Mean] {
        let mosaic = mosaic(selection, ["u8", "u8"]);
        for return_mask in [false, true] {
            let plan = plan(OutputFormat::NpyF64, return_mask);
            let want = band(
                &cog_reader.render(&geobox, &plan).await.unwrap().bytes,
                256 * 256,
            );
            let got = band(
                &mosaic.render(&geobox, &plan).await.unwrap().bytes,
                256 * 256,
            );
            let off = want.iter().zip(&got).filter(|(a, b)| a != b).count();
            assert_eq!(
                off, 0,
                "{selection:?} return_mask={return_mask}: samples off CogReader"
            );
        }
    }

    // 0.3 of a pixel off the grid, columns of 18 and 20 read as 18.6 and 19.4, and of 20 and
    // 22 as 20.6 and 21.4: each scene rounds to 19 and 21, so the mean is 20 (not 19 from
    // 19.6). Whole scenes of 19 and 20 average 19.5, cast back to 19 (not rounded to 20).
    let res = (max_x - min_x) / 256.0;
    let off_grid = [
        min_x + 64.3 * res,
        min_y + 64.0 * res,
        min_x + 128.3 * res,
        min_y + 128.0 * res,
    ];
    let geobox = GeoBox::from_bbox(off_grid, CrsModel::WEB_MERCATOR, 64, 64).unwrap();
    for (names, want) in [(["18_20", "20_22"], 20.0), (["19", "20"], 19.0)] {
        let mosaic = mosaic(Selection::Mean, names);
        for format in [OutputFormat::NpyF64, OutputFormat::Npy] {
            let got = band(
                &mosaic
                    .render(&geobox, &plan(format, false))
                    .await
                    .unwrap()
                    .bytes,
                64 * 64,
            );
            let off = got.iter().filter(|&&v| v != want).count();
            assert_eq!(off, 0, "{names:?} {format:?}: {:?}", &got[..4]);
        }
    }
}

#[test]
fn mosaic_terrain_color_formula_runs_before_nodata_height_fill() {
    let geobox = GeoBox::from_bbox([0.0, 0.0, 2.0, 1.0], CrsModel::WEB_MERCATOR, 2, 1).unwrap();
    let buf = RasterBuffer::try_new(
        geobox,
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::F32(cogzilla_kernel::AlignedF32Slab::filled(2, 0.0)),
        },
        RasterMask::AlphaU8(vec![255, 0]),
        vec![crate::buffer::BandMeta::default()],
    )
    .unwrap();

    let alg = cogzilla_kernel::DemAlgorithm::TerrainRgb {
        nodata_height: Some(-9999.0),
    };
    let mut plan = RenderPlan::new(
        RenderStyle::Terrain {
            band_1based: 1,
            algorithm: alg,
            math: None,
        },
        TilerOutputFormat::Raster(OutputFormat::RawRgba),
    );
    plan.color_formula = Some(
        "Gamma RGB 2.0"
            .parse::<cogzilla_kernel::ColorFormula>()
            .unwrap(),
    );

    let out = encode_mosaic_composited_buffer(
        &buf,
        &plan,
        crate::output::product::ValidatedProduct::Visual(OutputFormat::RawRgba),
    )
    .unwrap();
    assert_eq!(out.bytes.len(), 8);
    assert_ne!(
        &out.bytes[0..4],
        &[1, 134, 160, 255],
        "gamma should modify valid pixel"
    );
    assert_eq!(out.bytes[3], 255);
    assert_eq!(
        &out.bytes[4..8],
        &[0, 0, 10, 255],
        "masked pixel must keep exact packed nodata_height (-9999m) unmutated by color_formula"
    );
}

#[tokio::test]
async fn issue_1983_catalog_order_retry_tolerate_and_cancellation() {
    use crate::mosaic::loader::gated_store::{GateMode, GatedStore};
    use cogzilla_catalog::CatalogScene;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RecordingCatalog {
        pruned: Vec<CatalogScene>,
        unpruned: Vec<CatalogScene>,
        bounds: [f64; 4],
        unpruned_calls: AtomicUsize,
    }

    impl RecordingCatalog {
        fn scene(id: &str, uri: &str, bounds: [f64; 4]) -> CatalogScene {
            let mut assets = BTreeMap::new();
            assets.insert("data".to_string(), uri.to_string());
            CatalogScene {
                id: Some(id.to_string()),
                collection: None,
                bbox_wgs84: Some(bounds),
                assets,
            }
        }
    }

    impl SceneCatalog for RecordingCatalog {
        fn len(&self) -> usize {
            self.unpruned.len()
        }
        fn query_bbox_3857(&self, _: f64, _: f64, _: f64, _: f64) -> Vec<String> {
            self.unpruned
                .iter()
                .filter_map(|s| s.assets.get("data").cloned())
                .collect()
        }
        fn query_scenes_3857_async<'a>(
            &'a self,
            q: &'a CatalogQuery,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<Vec<CatalogScene>, cogzilla_catalog::CatalogError>,
                    > + Send
                    + 'a,
            >,
        > {
            let out = if q.allow_coverage_pruning {
                self.pruned.clone()
            } else {
                self.unpruned_calls.fetch_add(1, Ordering::SeqCst);
                self.unpruned.clone()
            };
            Box::pin(async move { Ok(out) })
        }
        fn bounds_wgs84(&self) -> Option<[f64; 4]> {
            Some(self.bounds)
        }
    }

    let bounds = [0.0, 0.0, 1.0, 1.0];
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 4, 4).unwrap();
    let make_cog = |top: f32, bot: f32| -> bytes::Bytes {
        GeoTiffBuilder::new(4, 4)
            .bounds(bounds)
            .epsg(4326)
            .nodata(Some(-9999.0))
            .build_f32_fn(1, |_, _, y| if y < 2 { top } else { bot })
            .into()
    };

    let make_mem = || {
        let mem = MemoryByteStore::new();
        mem.insert("mem://1983/front_full.tif", make_cog(11.0, 11.0));
        mem.insert("mem://1983/front_hole.tif", make_cog(17.0, -9999.0));
        mem.insert("mem://1983/rear_partial.tif", make_cog(93.0, -9999.0));
        mem.insert("mem://1983/rear_good.tif", make_cog(93.0, 93.0));
        mem.insert("mem://1983/rear_extra.tif", make_cog(55.0, 55.0));
        mem
    };

    // 1. Fully covered first scene opens zero rear scenes.
    let store = GatedStore::new(make_mem(), GateMode::Disabled, None);
    let ctx = Arc::new(TilerContext::new(store.clone(), 0));
    let full_cat = Arc::new(RecordingCatalog {
        pruned: vec![
            RecordingCatalog::scene("s0", "mem://1983/front_full.tif", bounds),
            RecordingCatalog::scene("s1", "mem://1983/rear_good.tif", bounds),
        ],
        unpruned: vec![
            RecordingCatalog::scene("s0", "mem://1983/front_full.tif", bounds),
            RecordingCatalog::scene("s1", "mem://1983/rear_good.tif", bounds),
        ],
        bounds,
        unpruned_calls: AtomicUsize::new(0),
    });
    let reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&full_cat),
        MosaicQuery {
            assets: vec!["data".into()],
            pixel_selection: Selection::First,
            ..Default::default()
        },
    );
    let (buf, count) = reader
        .read_with_scene_count(&geobox, &ReadOpts::default())
        .await
        .unwrap();
    assert_eq!(count, 1);
    assert_eq!(full_cat.unpruned_calls.load(Ordering::SeqCst), 0);
    assert!(buf.band_to_f32(0).unwrap().iter().all(|&v| v == 11.0));
    assert!(
        store
            .opened
            .lock()
            .unwrap()
            .iter()
            .all(|u| u == "mem://1983/front_full.tif"),
        "fully covered front scene must not open rear scenes"
    );

    // 2. Pruned front hole -> one unpruned retry, deduplicating front, tolerating missing,
    //    and enforcing the cross-pass max_scenes=3 ceiling even while holes remain.
    for use_render in [false, true] {
        let store = GatedStore::new(make_mem(), GateMode::Disabled, None);
        let ctx = Arc::new(TilerContext::new(store.clone(), 0));
        // `pruned` tries 1 scene (`front_hole`), leaving `remaining = 2` for `unpruned`.
        // `unpruned` returns 3 new scenes without repeating `front_hole`, and `rear_partial`
        // still leaves holes — so `.take(remaining)` must stop before `rear_extra`.
        let cat = Arc::new(RecordingCatalog {
            pruned: vec![RecordingCatalog::scene(
                "s0",
                "mem://1983/front_hole.tif",
                bounds,
            )],
            unpruned: vec![
                RecordingCatalog::scene("s1", "mem://1983/missing.tif", bounds),
                RecordingCatalog::scene("s2", "mem://1983/rear_partial.tif", bounds),
                RecordingCatalog::scene("s3", "mem://1983/rear_extra.tif", bounds),
            ],
            bounds,
            unpruned_calls: AtomicUsize::new(0),
        });
        let reader = MosaicReader::new(
            ctx,
            Arc::clone(&cat),
            MosaicQuery {
                assets: vec!["data".into()],
                pixel_selection: Selection::First,
                max_scenes: 3,
                tolerate_asset_failure: true,
                ..Default::default()
            },
        );
        if !use_render {
            let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
            let vals = buf.band_to_f32(0).unwrap();
            assert!(vals[..8].iter().all(|&v| v == 17.0));
            assert!(vals[8..].iter().all(|&v| v.is_nan()));
        } else {
            let plan = RenderPlan::new(
                RenderStyle::MultiBand {
                    bands_1based: vec![1],
                },
                TilerOutputFormat::Raster(OutputFormat::RawF32),
            );
            let out = reader.render(&geobox, &plan).await.unwrap();
            let vals: Vec<f32> = out
                .bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert!(vals[..8].iter().all(|&v| v == 17.0));
            assert!(vals[8..].iter().all(|&v| v.is_nan()));
        }
        assert_eq!(cat.unpruned_calls.load(Ordering::SeqCst), 1);
        let seen = store.opened.lock().unwrap();
        assert!(seen.iter().any(|u| u == "mem://1983/missing.tif"));
        assert!(seen.iter().any(|u| u == "mem://1983/rear_partial.tif"));
        assert!(seen.iter().all(|u| u != "mem://1983/rear_extra.tif"));
    }

    // 3. Delayed front scene vs fast rear scene in multi-scene batch preserves catalog tie-breaking
    //    (LastBandHigh with tied quality band=10.0: scene 0's band1=11.0 must beat scene 1's 93.0).
    let tie_mem = MemoryByteStore::new();
    let make_tie_cog = |v: f32| -> bytes::Bytes {
        GeoTiffBuilder::new(4, 4)
            .bounds(bounds)
            .epsg(4326)
            .build_f32_fn(2, |b, _, _| if b == 0 { v } else { 10.0 })
            .into()
    };
    tie_mem.insert("mem://1983/tie_s0.tif", make_tie_cog(11.0));
    tie_mem.insert("mem://1983/tie_s1.tif", make_tie_cog(93.0));
    let store = GatedStore::new(
        tie_mem,
        GateMode::Exact("mem://1983/tie_s0.tif".to_string()),
        Some("mem://1983/tie_s1.tif"),
    );
    let ctx = Arc::new(TilerContext::new(store.clone(), 0));
    let tie_cat = Arc::new(RecordingCatalog {
        pruned: vec![],
        unpruned: vec![
            RecordingCatalog::scene("s0", "mem://1983/tie_s0.tif", bounds),
            RecordingCatalog::scene("s1", "mem://1983/tie_s1.tif", bounds),
        ],
        bounds,
        unpruned_calls: AtomicUsize::new(0),
    });
    let reader = MosaicReader::new(
        ctx,
        tie_cat,
        MosaicQuery {
            assets: vec!["data".into()],
            pixel_selection: Selection::LastBandHigh,
            ..Default::default()
        },
    );
    // Release scene 0 ONLY after scene 1 has completed a store read concurrently.
    let release =
        store.spawn_release_after_signal("rear scene must progress while head scene is gated");
    let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
    release.await.unwrap();
    assert!(buf.band_to_f32(0).unwrap().iter().all(|&v| v == 11.0));

    // 4. Cancellation drops in-flight reads and never opens rear scenes.
    let store = GatedStore::new(
        make_mem(),
        GateMode::Exact("mem://1983/front_full.tif".to_string()),
        None,
    );
    let ctx = Arc::new(TilerContext::new(store.clone(), 0));
    let reader = MosaicReader::new(
        ctx,
        full_cat,
        MosaicQuery {
            assets: vec!["data".into()],
            pixel_selection: Selection::First,
            ..Default::default()
        },
    );
    let read_opts = ReadOpts::default();
    {
        let fut = reader.read(&geobox, &read_opts);
        tokio::pin!(fut);
        tokio::select! {
            _ = &mut fut => panic!("gated read should not complete before release"),
            _ = store.entered.notified() => {}
        }
        assert_eq!(store.active.load(Ordering::SeqCst), 1);
    }
    assert_eq!(store.active.load(Ordering::SeqCst), 0);
    assert!(
        store
            .opened
            .lock()
            .unwrap()
            .iter()
            .all(|u| u == "mem://1983/front_full.tif")
    );
}

#[tokio::test]
async fn mosaic_indices_select_ordered_assets_before_opening() {
    let bounds = [0., 0., 4., 4.];
    let store = MemoryByteStore::new();
    // An unselected asset must never be opened.
    for (uri, value) in [("mem://red.tif", 10.), ("mem://nir.tif", 90.)] {
        store.insert(
            uri,
            GeoTiffBuilder::new(4, 4)
                .bounds(bounds)
                .build_f32_const(&[value]),
        );
    }
    let catalog = InMemoryCatalog::from_json_str(r#"{"features":[{"bbox":[0,0,4,4],"assets":{
        "red":{"href":"mem://red.tif"},"green":{"href":"mem://missing.tif"},"nir":{"href":"mem://nir.tif"}
    }}]}"#).unwrap();
    let reader = MosaicReader::new(
        Arc::new(TilerContext::new(store, 0)),
        Arc::new(catalog),
        MosaicQuery {
            assets: vec!["red".into(), "green".into(), "nir".into()],
            tolerate_asset_failure: false,
            ..Default::default()
        },
    );
    let grid = GeoBox::from_bbox(bounds, CrsModel::WGS84, 4, 4).unwrap();
    let opts = |indices| ReadOpts {
        bands: BandSelection::Indices(indices),
        ..Default::default()
    };
    for indices in [vec![3, 1], vec![3, 1, 3], vec![1]] {
        let buf = reader.read(&grid, &opts(indices.clone())).await.unwrap();
        assert_eq!(buf.bands(), indices.len());
        for (b, index) in indices.into_iter().enumerate() {
            assert_eq!(
                buf.band_to_f32(b).unwrap(),
                vec![if index == 3 { 90. } else { 10. }; 16]
            );
        }
    }
    for index in [0, 4] {
        assert!(matches!(
            reader.read(&grid, &opts(vec![2, index])).await,
            Err(TilerError::BadRequest(_))
        ));
    }
}

#[tokio::test]
async fn mosaic_spatial_expressions_use_neighbors_outside_requested_grid() {
    let bounds = [0., 0., 7., 7.];
    let store = MemoryByteStore::new();
    let uri = "mem://halo.tif";
    store.insert(
        uri,
        GeoTiffBuilder::new(7, 7)
            .bounds(bounds)
            .build_f32_fn(2, |b, x, y| {
                if b == 0 {
                    7.
                } else if x == 3 && y == 3 {
                    225.
                } else {
                    0.
                }
            }),
    );
    let catalog = InMemoryCatalog::new(vec![SceneEntry {
        uri: uri.into(),
        bbox_3857: wgs84_bbox_to_3857(bounds),
        priority: 1,
    }]);
    let reader = MosaicReader::new(
        Arc::new(TilerContext::new(store, 0)),
        Arc::new(catalog),
        MosaicQuery {
            pixel_selection: Selection::QualityHigh,
            quality_expr: Some("b1".into()),
            ..Default::default()
        },
    );
    let grid = GeoBox::from_bbox([2., 3., 5., 4.], CrsModel::WGS84, 3, 1).unwrap();
    let expr = |s| ExprProgram::compile(s).unwrap();
    let opts = ReadOpts {
        bands: BandSelection::ExprMulti(vec![
            expr("focal_mean(b2, 1)"),
            expr("focal_mean(b2, 2)"),
            expr("b1 + b2"),
        ]),
        resample: cogzilla_kernel::ResampleMode::Nearest,
        ..Default::default()
    };
    let buf = reader.read(&grid, &opts).await.unwrap();
    assert_eq!(buf.band_to_f32(0).unwrap(), vec![25.; 3]);
    assert_eq!(buf.band_to_f32(1).unwrap(), vec![9.; 3]);
    assert_eq!(buf.band_to_f32(2).unwrap(), vec![7., 232., 7.]);
}

#[tokio::test]
async fn mosaic_dateline_orders_unique_scenes_before_limits() {
    let catalog = InMemoryCatalog::from_json_str(
        r#"[
        {"url":"old","bbox":[178,0,180,1],"priority":9,"datetime":"2022-01-01T00:00:00Z"},
        {"url":"both","bbox":[179,0,-179,1],"priority":8,"datetime":"2023-01-01T00:00:00Z"},
        {"url":"new","bbox":[-180,0,-178,1],"priority":7,"datetime":"2024-01-01T00:00:00Z"},
        {"url":"outside","bbox":[-1,0,1,1],"priority":10,"datetime":"2025-01-01T00:00:00Z"}
    ]"#,
    )
    .unwrap();
    let mut reader = MosaicReader::new(
        Arc::new(TilerContext::new(MemoryByteStore::new(), 0)),
        Arc::new(catalog),
        MosaicQuery {
            sort_by_datetime: Some(true),
            max_scenes: 1,
            ..Default::default()
        },
    );
    let grid = GeoBox::from_bbox([178., 0., 182., 1.], CrsModel::WGS84, 4, 1).unwrap();
    let names = |scenes: Vec<SceneUris>| {
        scenes
            .iter()
            .map(|s| s.as_slice()[0].to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        names(reader.catalog_scene_hrefs(&grid, true).await.unwrap().0),
        ["new"]
    );
    reader.query.max_scenes = 5;
    assert_eq!(
        names(reader.catalog_scene_hrefs(&grid, true).await.unwrap().0),
        ["new", "both", "old"]
    );
    reader.query.sort_by_datetime = Some(false);
    reader.query.scan_limit = Some(2);
    assert_eq!(
        names(reader.catalog_scene_hrefs(&grid, true).await.unwrap().0),
        ["old", "both"]
    );
}

#[tokio::test]
async fn mosaicjson_reader_limits_unique_dateline_scenes() {
    let catalog = cogzilla_catalog::MosaicJsonCatalog::from_json_str(
        r#"{"mosaicjson":"0.0.3","minzoom":0,"maxzoom":2,
            "tiles":{"0":["shared","W","extra"],"1":["E","shared"]}}"#,
    )
    .unwrap();
    let reader = MosaicReader::new(
        Arc::new(TilerContext::new(MemoryByteStore::new(), 0)),
        Arc::new(catalog),
        MosaicQuery {
            scan_limit: Some(3),
            ..Default::default()
        },
    );
    for (w, e, expected) in [
        (170., 190., ["E", "shared", "W"]),
        (190., 200., ["shared", "W", "extra"]),
    ] {
        let grid = GeoBox::from_bbox([w, 1., e, 2.], CrsModel::WGS84, 4, 1).unwrap();
        let (scenes, _) = reader.catalog_scene_hrefs(&grid, true).await.unwrap();
        let names: Vec<&str> = scenes.iter().map(|s| s.as_slice()[0].as_ref()).collect();
        assert_eq!(names, expected);
    }
}

#[tokio::test]
async fn mosaic_reader_last_band_high_uses_exact_u32_scores_and_rejects_one_band_3354() {
    use cogzilla_kernel::ResampleMode;

    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let make_u32_2band = |payload: u32, score: u32| {
        GeoTiffBuilder::new(2, 2).bounds(bounds).build_raw(
            2,
            GeoTiffSample::U32,
            GeoTiffLayout::Chunky,
            |buf| {
                for _ in 0..4 {
                    buf.extend_from_slice(&payload.to_le_bytes());
                    buf.extend_from_slice(&score.to_le_bytes());
                }
            },
        )
    };
    let make_u32_1band = |payload: u32| {
        GeoTiffBuilder::new(2, 2).bounds(bounds).build_raw(
            1,
            GeoTiffSample::U32,
            GeoTiffLayout::Chunky,
            |buf| {
                for _ in 0..4 {
                    buf.extend_from_slice(&payload.to_le_bytes());
                }
            },
        )
    };

    let store = MemoryByteStore::new();
    // Both 16_777_216 and 16_777_217 round to 16_777_216.0 in f32!
    store.insert("mem://low.tif", make_u32_2band(40, 16_777_216));
    store.insert("mem://high.tif", make_u32_2band(220, 16_777_217));
    store.insert("mem://tie.tif", make_u32_2band(99, 16_777_217));
    store.insert("mem://oneband.tif", make_u32_1band(55));
    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 2, 2).unwrap();
    let opts = ReadOpts {
        resample: ResampleMode::Nearest,
        ..Default::default()
    };

    // 1. Both catalog orders must select payload 220 (exact score 16_777_217 > 16_777_216).
    for order in [
        ["mem://low.tif", "mem://high.tif"],
        ["mem://high.tif", "mem://low.tif"],
    ] {
        let cat = Arc::new(InMemoryCatalog::new(
            order
                .iter()
                .enumerate()
                .map(|(i, uri)| SceneEntry {
                    uri: (*uri).into(),
                    bbox_3857: wgs84_bbox_to_3857(bounds),
                    priority: (i + 1) as i64,
                })
                .collect(),
        ));
        let reader = MosaicReader::new(
            Arc::clone(&ctx),
            cat,
            MosaicQuery {
                pixel_selection: Selection::LastBandHigh,
                ..Default::default()
            },
        );
        let buf = reader
            .read(&geobox, &opts)
            .await
            .expect("exact last_band_high read");
        assert_eq!(buf.bands(), 1);
        let plane = buf.band_as_f32(0).expect("band 0");
        assert!(
            plane.iter().all(|&v| v == 220.0),
            "order {order:?}: expected 220.0 from exact u32 score 16_777_217, got {plane:?}"
        );
    }

    // 2. Exact tie on 16_777_217 preserves catalog order (higher-priority first scene wins).
    let tie_cat = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://tie.tif".into(),
            bbox_3857: wgs84_bbox_to_3857(bounds),
            priority: 2,
        },
        SceneEntry {
            uri: "mem://high.tif".into(),
            bbox_3857: wgs84_bbox_to_3857(bounds),
            priority: 1,
        },
    ]));
    let tie_reader = MosaicReader::new(
        Arc::clone(&ctx),
        tie_cat,
        MosaicQuery {
            pixel_selection: Selection::LastBandHigh,
            ..Default::default()
        },
    );
    let tie_buf = tie_reader.read(&geobox, &opts).await.expect("tie read");
    let tie_plane = tie_buf.band_as_f32(0).expect("band 0");
    assert!(
        tie_plane.iter().all(|&v| v == 99.0),
        "expected catalog-first 99.0 on exact tie, got {tie_plane:?}"
    );

    // 3. 1-band LastBandHigh must return a clean BadRequest error instead of panicking.
    let one_cat = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: "mem://oneband.tif".into(),
        bbox_3857: wgs84_bbox_to_3857(bounds),
        priority: 1,
    }]));
    let one_reader = MosaicReader::new(
        ctx,
        one_cat,
        MosaicQuery {
            pixel_selection: Selection::LastBandHigh,
            ..Default::default()
        },
    );
    let err = one_reader.read(&geobox, &opts).await.unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(ref m) if m.contains("at least two bands")),
        "expected clean BadRequest for 1-band LastBandHigh, got {err:?}"
    );
}

#[tokio::test]
async fn fast_coverage_probe_preserves_exact_u64_and_detects_holes_3354() {
    use cogzilla_kernel::ResampleMode;

    const EXACT_U64: u64 = 9_007_199_254_740_993;
    let bounds_3857 = [
        -20_037_508.342_789_244,
        -20_037_508.342_789_244,
        20_037_508.342_789_244,
        20_037_508.342_789_244,
    ];
    let geobox = GeoBox::from_bbox(bounds_3857, CrsModel::WEB_MERCATOR, 256, 256).unwrap();
    // 1-scene UInt64 COG with 3 valid quadrants (EXACT_U64) and 1 nodata quadrant (0).
    let u64_tif = GeoTiffBuilder::new(2, 2)
        .bounds(bounds_3857)
        .epsg(3857)
        .nodata(Some(0.0))
        .build_raw(1, GeoTiffSample::U64, GeoTiffLayout::Chunky, |buf| {
            for v in [EXACT_U64, EXACT_U64, EXACT_U64, 0u64] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        });
    let store = MemoryByteStore::new();
    store.insert("mem://u64_hole.tif", u64_tif);
    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let cat = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: "mem://u64_hole.tif".into(),
        bbox_3857: bounds_3857,
        priority: 1,
    }]));
    let reader = MosaicReader::new(ctx, cat, MosaicQuery::default());
    let mut plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        },
        TilerOutputFormat::Raster(OutputFormat::NpyF64),
    );
    plan.resample = ResampleMode::Nearest;
    plan.return_mask = true;
    let scenes = vec![vec!["mem://u64_hole.tif".to_string()]];
    let report = reader
        .try_render_fast_scenes_with_coverage(&scenes, &geobox, &plan, true)
        .await
        .expect("probe render")
        .expect("fast path eligible");
    assert!(
        report.has_unfilled_pixels,
        "coverage probe must report unfilled nodata hole"
    );
    let parsed = cogzilla_raster::parse_npy_header(&report.output.bytes).expect("valid npy");
    assert!(
        parsed.descr.contains("u8"),
        "expected exact <u8 dtype, got {}",
        parsed.descr
    );
    let vals: Vec<u64> = report.output.bytes[parsed.data_offset..]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        vals[0], EXACT_U64,
        "exact UInt64 must survive coverage probe"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn mosaic_geotiff_omits_packed_nodata_on_unscale_and_derived_and_masks_spectral_nan_3353() {
    use cogzilla_kernel::{ResampleMode, SpectralExpr};
    use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

    let bounds = [-10.0, 40.0, -9.0, 41.0];
    // 2-band Float32 COG with GDAL_NODATA=0:
    // pixel (0,0) has [7.0, 7.0] -> NDVI = 0.0 (valid! must NOT be tagged GDAL_NODATA=0)
    // pixel (1,0) has [7.0, 0.0] -> band 2 is nodata (NaN) -> NDVI = NaN (must have alpha=0)
    let tif = GeoTiffBuilder::new(2, 1)
        .bounds(bounds)
        .nodata(Some(0.0))
        .build_raw(2, GeoTiffSample::F32, GeoTiffLayout::Chunky, |buf| {
            for v in [7.0_f32, 7.0, 7.0, 0.0] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        });
    let store = MemoryByteStore::new();
    store.insert("mem://ndvi.tif", tif);
    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let cat = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: "mem://ndvi.tif".into(),
        bbox_3857: wgs84_bbox_to_3857(bounds),
        priority: 1,
    }]));
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 2, 1).unwrap();

    // 1. Both First and Mean mosaic methods must omit GDAL_NODATA on derived Spectral GeoTIFFs.
    for method in [Selection::First, Selection::Mean] {
        let q = MosaicQuery {
            pixel_selection: method,
            ..Default::default()
        };
        let reader = MosaicReader::new(Arc::clone(&ctx), Arc::clone(&cat), q);
        let mut plan = RenderPlan::new(
            RenderStyle::Spectral {
                expr: SpectralExpr::NormalizedDiff,
                bands_1based: [1, 2, 1, 1],
                rescale: (-1.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
        );
        plan.resample = ResampleMode::Nearest;
        plan.return_mask = true;
        let out = reader.render(&geobox, &plan).await.unwrap();
        let parsed = cogzilla_tiff::parse_cog(&out.bytes).expect("valid geotiff");
        assert_eq!(
            parsed.nodata_f64, None,
            "method {method:?}: derived Spectral GeoTIFF must not inherit packed source nodata=0"
        );
        // Composited Mean path writes alpha band (band 2 of Float32+alpha) with pixel 1 masked (0).
        if matches!(method, Selection::Mean) {
            let ifd = parsed.full_res();
            assert_eq!(ifd.samples_per_pixel, 2, "expected data + alpha band");
        }
    }

    // 2. Unscaled direct-band GeoTIFF must also omit GDAL_NODATA under Mean.
    let q = MosaicQuery {
        pixel_selection: Selection::Mean,
        ..Default::default()
    };
    let reader = MosaicReader::new(Arc::clone(&ctx), Arc::clone(&cat), q);
    let mut unscale_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 10.0),
            colormap: ColormapName::Grayscale,
        },
        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
    );
    unscale_plan.unscale = true;
    unscale_plan.resample = ResampleMode::Nearest;
    let out = reader.render(&geobox, &unscale_plan).await.unwrap();
    let parsed = cogzilla_tiff::parse_cog(&out.bytes).expect("valid geotiff");
    assert_eq!(
        parsed.nodata_f64, None,
        "unscaled mosaic GeoTIFF must not inherit packed source nodata"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn mosaic_reader_first_mixed_nodata_omits_poisoning_tag_3394() {
    use cogzilla_kernel::ResampleMode;
    use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

    let bounds = [-10.0, 40.0, -9.0, 41.0];
    // Front scene: [0, 7] with nodata=0 (pixel 0 is nodata, pixel 1 is valid 7).
    let front_tif = GeoTiffBuilder::new(2, 1)
        .bounds(bounds)
        .nodata(Some(0.0))
        .build_raw(1, GeoTiffSample::F32, GeoTiffLayout::Chunky, |buf| {
            for v in [0.0_f32, 7.0] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        });
    // Rear scene: [0, 9] with nodata=-1 (pixel 0 is VALID 0!).
    let rear_tif = GeoTiffBuilder::new(2, 1)
        .bounds(bounds)
        .nodata(Some(-1.0))
        .build_raw(1, GeoTiffSample::F32, GeoTiffLayout::Chunky, |buf| {
            for v in [0.0_f32, 9.0] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        });
    let store = MemoryByteStore::new();
    store.insert("mem://front_nd0.tif", front_tif);
    store.insert("mem://rear_ndm1.tif", rear_tif);
    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let cat = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://front_nd0.tif".into(),
            bbox_3857: wgs84_bbox_to_3857(bounds),
            priority: 2,
        },
        SceneEntry {
            uri: "mem://rear_ndm1.tif".into(),
            bbox_3857: wgs84_bbox_to_3857(bounds),
            priority: 1,
        },
    ]));
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 2, 1).unwrap();
    let reader = MosaicReader::new(ctx, cat, MosaicQuery::default());
    let mut plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 10.0),
            colormap: ColormapName::Grayscale,
        },
        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
    );
    plan.resample = ResampleMode::Nearest;
    plan.return_mask = false;
    let out = reader.render(&geobox, &plan).await.unwrap();
    let parsed = cogzilla_tiff::parse_cog(&out.bytes).expect("valid geotiff");
    assert_eq!(
        parsed.nodata_f64, None,
        "mixed First nodata sentinels (0 vs -1) must omit inherited GDAL_NODATA tag"
    );
}

#[tokio::test]
async fn mosaic_reader_rejects_post_selection_arity_mismatch_3395() {
    use cogzilla_kernel::SpectralExpr;

    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let tif = GeoTiffBuilder::new(2, 1).bounds(bounds).build_raw(
        2,
        GeoTiffSample::F32,
        GeoTiffLayout::Chunky,
        |buf| {
            for v in [1.0_f32, 2.0, 3.0, 4.0] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        },
    );
    let store = MemoryByteStore::new();
    store.insert("mem://two_band.tif", tif);
    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let cat = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: "mem://two_band.tif".into(),
        bbox_3857: wgs84_bbox_to_3857(bounds),
        priority: 1,
    }]));
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 2, 1).unwrap();

    // Count collapses to 1 band; 2-band Spectral must fail early with BadRequest, not all-NaN.
    for method in [
        Selection::Count,
        Selection::LastBandHigh,
        Selection::LastBandLow,
    ] {
        let reader = MosaicReader::new(
            Arc::clone(&ctx),
            Arc::clone(&cat),
            MosaicQuery {
                pixel_selection: method,
                ..Default::default()
            },
        );
        let plan = RenderPlan::new(
            RenderStyle::Spectral {
                expr: SpectralExpr::NormalizedDiff,
                bands_1based: [1, 2, 1, 1],
                rescale: (-1.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            TilerOutputFormat::Raster(OutputFormat::Npy),
        );
        let err = reader
            .render(&geobox, &plan)
            .await
            .expect_err("incompatible post-selection spectral arity must error");
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "method {method:?}: expected BadRequest, got {err:?}"
        );
    }

    // Count + SingleBand remains valid (1 band available, 1 required).
    let count_reader = MosaicReader::new(
        ctx,
        cat,
        MosaicQuery {
            pixel_selection: Selection::Count,
            ..Default::default()
        },
    );
    let scalar_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 5.0),
            colormap: ColormapName::Grayscale,
        },
        TilerOutputFormat::Raster(OutputFormat::Npy),
    );
    assert!(count_reader.render(&geobox, &scalar_plan).await.is_ok());
}
