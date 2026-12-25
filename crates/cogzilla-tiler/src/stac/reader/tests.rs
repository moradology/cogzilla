use super::*;
use crate::plan::TilerOutputFormat;
use crate::test_support::band_style;

fn sample_info(bounds: [f64; 4], sample_type: SampleType, width: u32, height: u32) -> DatasetInfo {
    DatasetInfo {
        bounds_wgs84: bounds,
        minzoom: 2,
        maxzoom: 12,
        width,
        height,
        band_count: 1,
        sample_type,
        nodata: Some(-9999.0),
        band_descriptions: vec!["raw".into()],
        crs: Some(CrsModel::WGS84),
        native_affine: None,
    }
}

#[test]
fn combine_asset_infos_union_intersection_and_fallbacks() {
    let a = sample_info([0.0, 10.0, 20.0, 30.0], SampleType::Uint16, 64, 64);
    let b = sample_info([10.0, 15.0, 30.0, 25.0], SampleType::Float32, 32, 32);
    let names = vec!["red".to_string(), "nir".to_string()];

    let union = combine_asset_infos(
        vec![a.clone(), b.clone()],
        &names,
        Some([-1.0, -1.0, 1.0, 1.0]),
        EpochFootprintMode::Union,
    );
    assert_eq!(union.bounds_wgs84, [0.0, 10.0, 30.0, 30.0]);
    assert_eq!(union.band_count, 2);
    assert_eq!(union.band_descriptions, names);
    assert_eq!(union.sample_type, SampleType::Uint16);
    // No common grid: the union footprint at the finest degrees per pixel.
    assert_eq!((union.width, union.height), (96, 64));

    let inter = combine_asset_infos(vec![a, b], &names, None, EpochFootprintMode::Intersection);
    assert_eq!(inter.bounds_wgs84, [10.0, 15.0, 20.0, 25.0]);
    assert_eq!(inter.band_count, 2);

    let fallback = combine_asset_infos(
        vec![],
        &[],
        Some([-5.0, -4.0, 5.0, 4.0]),
        EpochFootprintMode::Union,
    );
    assert_eq!(fallback.bounds_wgs84, [-5.0, -4.0, 5.0, 4.0]);
    assert_eq!(fallback.band_count, 0);
    assert_eq!((fallback.minzoom, fallback.maxzoom), (0, 24));
    assert_eq!(fallback.sample_type, SampleType::Float32);

    let global_default = combine_asset_infos(vec![], &[], None, EpochFootprintMode::Union);
    assert_eq!(global_default.bounds_wgs84, [-180.0, -90.0, 180.0, 90.0]);
}

#[test]
fn apply_rewritten_expr_selection_handles_single_multi_existing_and_errors() {
    let mut bands = BandSelection::All;
    apply_rewritten_expr_selection(None, &mut bands).unwrap();
    assert!(matches!(bands, BandSelection::All));

    apply_rewritten_expr_selection(Some("b1 + b2"), &mut bands).unwrap();
    assert!(matches!(bands, BandSelection::Expr(_)));

    // Non-All selection must not be overwritten.
    let mut explicit = BandSelection::Indices(vec![1]);
    apply_rewritten_expr_selection(Some("b1 * 2"), &mut explicit).unwrap();
    assert!(matches!(explicit, BandSelection::Indices(ref v) if v == &[1]));

    // Multi-part semicolon expression becomes ExprMulti.
    let mut multi = BandSelection::All;
    apply_rewritten_expr_selection(Some("b1 + b2; b2 - b1"), &mut multi).unwrap();
    assert!(matches!(multi, BandSelection::ExprMulti(ref v) if v.len() == 2));

    // Invalid expression returns BadRequest.
    let mut bad = BandSelection::All;
    let err = apply_rewritten_expr_selection(Some("b1 + ("), &mut bad).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[test]
fn apply_multi_epoch_expr_info_updates_band_metadata() {
    let base = sample_info([0.0, 0.0, 1.0, 1.0], SampleType::Uint16, 16, 16);

    let unchanged = apply_multi_epoch_expr_info(base.clone(), None);
    assert_eq!(unchanged.band_count, 1);
    assert_eq!(unchanged.sample_type, SampleType::Uint16);
    assert_eq!(unchanged.band_descriptions, vec!["raw"]);

    let single = apply_multi_epoch_expr_info(base.clone(), Some("b2 - b1"));
    assert_eq!(single.band_count, 1);
    assert_eq!(single.sample_type, SampleType::Float32);
    assert_eq!(single.band_descriptions, vec!["b1"]);

    let multi = apply_multi_epoch_expr_info(base, Some("b2 - b1; b1 + b2"));
    assert_eq!(multi.band_count, 2);
    assert_eq!(multi.sample_type, SampleType::Float32);
    assert_eq!(multi.band_descriptions, vec!["b1", "b2"]);
}

#[cfg(not(target_arch = "wasm32"))]
mod async_tests {
    use super::*;
    use crate::plan::{ContourExtractSpec, VectorExtractMode};
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
    use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
    #[cfg(feature = "zonal")]
    use cogzilla_zonal::StatCount;

    #[cfg(feature = "zarr")]
    use crate::test_support::insert_const_zarr_v2;

    fn make_cog_f32(w: u32, h: u32, bounds: [f64; 4], band_vals: &[f32]) -> Vec<u8> {
        cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
            .bounds(bounds)
            .build_f32_const(band_vals)
    }

    fn make_ramp_cog_f32(w: u32, h: u32, bounds: [f64; 4]) -> Vec<u8> {
        cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
            .bounds(bounds)
            .build_f32_fn(1, |_, x, y| (x + y * 2) as f32)
    }

    fn make_cog_f64(w: u32, h: u32, bounds: [f64; 4], val: f64) -> Vec<u8> {
        cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
            .bounds(bounds)
            .build_f64_const(&[val])
    }

    #[tokio::test]
    async fn compute_assets_info_with_ortho_validates_bounds() {
        let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 4 * 1024 * 1024));
        let empty: Vec<StacRasterAsset<MemoryByteStore>> = Vec::new();
        let ortho = crate::ortho::OrthoOptions::default();

        let err = compute_assets_info_with_ortho(
            &ctx,
            &empty,
            &[],
            None,
            EpochFootprintMode::Union,
            &ortho,
        )
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Inverted latitude bounds (miny >= maxy) must fail.
        let err_inv = compute_assets_info_with_ortho(
            &ctx,
            &empty,
            &[],
            Some([0.0, 10.0, 5.0, 10.0]),
            EpochFootprintMode::Union,
            &ortho,
        )
        .unwrap_err();
        assert!(matches!(err_inv, TilerError::BadRequest(_)));

        // Non-finite bounds must fail.
        let err_nan = compute_assets_info_with_ortho(
            &ctx,
            &empty,
            &[],
            Some([0.0, f64::NAN, 5.0, 10.0]),
            EpochFootprintMode::Union,
            &ortho,
        )
        .unwrap_err();
        assert!(matches!(err_nan, TilerError::BadRequest(_)));

        // Valid fallback bbox succeeds.
        let ok = compute_assets_info_with_ortho(
            &ctx,
            &empty,
            &[],
            Some([0.0, 1.0, 2.0, 3.0]),
            EpochFootprintMode::Union,
            &ortho,
        )
        .unwrap();
        assert_eq!(ok.bounds_wgs84, [0.0, 1.0, 2.0, 3.0]);
    }

    #[tokio::test]
    async fn stac_multiband_layout_and_selection() {
        let bounds = [10., 20., 11., 21.];
        let store = MemoryByteStore::new();
        for (name, values) in [("pair", &[7., 11.][..]), ("red", &[17.]), ("nir", &[23.])] {
            store.insert(
                format!("mem://bands/{name}.tif"),
                make_cog_f32(4, 4, bounds, values),
            );
        }
        let uri = "mem://bands/item.json";
        let item = serde_json::json!({
            "type": "Feature", "id": "bands", "bbox": bounds,
            "assets": {
                "pair": {"href": "./pair.tif"},
                "red": {"href": "./red.tif"},
                "nir": {"href": "./nir.tif"}
            }
        });
        store.insert(uri, item.to_string().into_bytes());
        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
        let grid = GeoBox::from_bbox(bounds, CrsModel::WGS84, 4, 4).unwrap();
        for (assets, names, expected) in [
            (vec!["pair"], vec!["pair_b1", "pair_b2"], vec![7., 11.]),
            (vec!["nir", "red"], vec!["nir", "red"], vec![23., 17.]),
            (
                vec!["pair", "red"],
                vec!["pair_b1", "pair_b2", "red"],
                vec![7., 11., 17.],
            ),
        ] {
            let requested: Vec<String> = assets.into_iter().map(String::from).collect();
            let reader = StacReader::open(ctx.clone(), uri, &requested, None, None)
                .await
                .unwrap();
            for info in [reader.info(), reader.try_info().unwrap()] {
                assert_eq!(usize::from(info.band_count), expected.len());
                assert_eq!(info.band_descriptions, names);
            }
            let pt = reader
                .point(10.5, 20.5, &PointOpts::default())
                .await
                .unwrap();
            assert_eq!(pt.band_names, names);
            assert_eq!(
                pt.values,
                expected.iter().copied().map(Some).collect::<Vec<_>>()
            );
            let buf = reader.read(&grid, &ReadOpts::default()).await.unwrap();
            assert_eq!(buf.band_meta().len(), expected.len());
            for (i, v) in expected.iter().enumerate() {
                assert_eq!(f64::from(buf.band_to_f32(i).unwrap()[0]), *v);
            }
            let selected = reader
                .read(
                    &grid,
                    &ReadOpts {
                        bands: BandSelection::Indices(vec![2]),
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            assert_eq!(selected.bands(), 1);
            assert_eq!(f64::from(selected.band_to_f32(0).unwrap()[0]), expected[1]);

            if expected.len() == 3 {
                let rgb = reader
                    .render(&grid, &RenderPlan::rgb([1, 2, 3]))
                    .await
                    .unwrap();
                assert!(!rgb.bytes.is_empty());
            }
            let plan = RenderPlan::single_band(2)
                .with_format(TilerOutputFormat::Raster(OutputFormat::RawF32))
                .with_return_mask(false);
            let rendered = reader.render(&grid, &plan).await.unwrap();
            let values: Vec<_> = rendered
                .bytes
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect();
            assert_eq!(values, selected.band_to_f32(0).unwrap());
        }
        for (names, expr, value) in [
            (vec!["pair".into()], "pair_b2 - pair_b1", 4.),
            (vec!["pair".into(), "red".into()], "red - pair", 10.),
            (vec!["pair".into(), "red".into()], "b3 - b2", 6.),
            (vec![], "pair_b2 + red", 28.),
        ] {
            let reader = StacReader::open(ctx.clone(), uri, &names, Some(expr), None)
                .await
                .unwrap();
            assert_eq!(
                reader
                    .point(10.5, 20.5, &PointOpts::default())
                    .await
                    .unwrap()
                    .values,
                [Some(value)]
            );
            assert_eq!(
                reader
                    .read(&grid, &ReadOpts::default())
                    .await
                    .unwrap()
                    .band_to_f32(0)
                    .unwrap()[0],
                value as f32
            );
        }
    }

    #[tokio::test]
    async fn single_asset_expressions_read_file_bands_past_alpha() {
        let bounds = [10., 20., 11., 21.];
        let store = MemoryByteStore::new();
        store.insert(
            "mem://alpha/six.tif",
            cogzilla_tiff::fixture::RawTiffBuilder::new(4, 4)
                .bands(6)
                .photometric(2)
                .extra_tag(
                    338,
                    3,
                    3,
                    [2u16, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect(),
                )
                .geo_4326_bbox(bounds)
                .pixels_u8(&[10, 20, 30, 255, 50, 60].repeat(16))
                .build(),
        );
        let uri = "mem://alpha/item.json";
        let item = serde_json::json!({
            "type": "Feature", "id": "alpha", "bbox": bounds,
            "assets": {"data": {"href": "./six.tif"}}
        });
        store.insert(uri, item.to_string().into_bytes());
        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
        let grid = GeoBox::from_bbox(bounds, CrsModel::WGS84, 4, 4).unwrap();
        for (expr, want) in [
            ("data_b4", 255.),
            ("data_b5", 50.),
            ("data_b6", 60.),
            ("data_b6 - data_b5", 10.),
            ("data", 10.),
        ] {
            let reader = StacReader::open(ctx.clone(), uri, &["data".into()], Some(expr), None)
                .await
                .unwrap();
            let point = reader.point(10.5, 20.5, &PointOpts::default()).await;
            assert_eq!(point.unwrap().values, [Some(want)], "{expr}");
            let read = reader.read(&grid, &ReadOpts::default()).await.unwrap();
            assert_eq!(f64::from(read.band_to_f32(0).unwrap()[0]), want, "{expr}");
        }
        // Without an expression the reader gives the data bands.
        let reader = StacReader::open(ctx, uri, &["data".into()], None, None)
            .await
            .unwrap();
        let point = reader.point(10.5, 20.5, &PointOpts::default()).await;
        assert_eq!(point.unwrap().values, [10., 20., 30., 50., 60.].map(Some));
    }

    #[tokio::test]
    async fn stac_multiband_explicit_slot_keeps_source_metadata() {
        let bounds = [10., 20., 11., 21.];
        let store = MemoryByteStore::new();
        store.insert(
            "mem://meta/pair.tif",
            cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 4)
                .bounds(bounds)
                .nodata(Some(255.))
                .gdal_metadata(
                    r#"<GDALMetadata>
                <Item name="SCALE" role="scale" sample="1">0.5</Item>
                <Item name="OFFSET" role="offset" sample="1">10</Item>
                <Item name="DESCRIPTION" role="description" sample="1">Infrared</Item>
            </GDALMetadata>"#,
                )
                .build_raw_ifd(2, 8, 1, &[7, 11].repeat(16)),
        );
        let uri = "mem://meta/item.json";
        let item = serde_json::json!({
            "type": "Feature", "id": "meta", "bbox": bounds,
            "assets": {"pair": {"href": "./pair.tif"}}
        });
        store.insert(uri, item.to_string().into_bytes());
        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
        let item = load_stac_item(&ctx, uri).await.unwrap();
        let reader = StacReader::from_item_with_opts(
            ctx,
            item,
            &["pair".into()],
            Some(vec![2]),
            &Default::default(),
        )
        .await
        .unwrap();
        assert_eq!(reader.info().band_count, 1);
        let pt = reader
            .point(10.5, 20.5, &PointOpts::default())
            .await
            .unwrap();
        assert_eq!(pt.values, [Some(11.)]);
        assert_eq!(pt.band_names, ["pair"]);
        let grid = GeoBox::from_bbox(bounds, CrsModel::WGS84, 4, 4).unwrap();
        let buf = reader.read(&grid, &ReadOpts::default()).await.unwrap();
        assert_eq!(buf.bands(), 1);
        assert_eq!(buf.band_to_f32(0).unwrap()[0], 11.);
        let meta = &buf.band_meta()[0];
        assert_eq!(meta.name, "pair");
        assert_eq!(meta.source_sample_type, SampleType::Uint8);
        assert_eq!(
            (meta.scale, meta.offset, meta.nodata),
            (0.5, 10., Some(255.))
        );
        assert_eq!(meta.description.as_deref(), Some("Infrared"));
    }

    #[cfg(feature = "zonal")]
    #[tokio::test]
    async fn stac_reader_single_cog_read_render_point_and_stats() {
        let bounds = [10.0, 20.0, 11.0, 21.0];
        let store = MemoryByteStore::new();
        store.insert(
            "mem://stac-reader-single/b1.tif",
            make_cog_f32(16, 16, bounds, &[42.0, 84.0]),
        );
        let item = serde_json::json!({
            "type": "Feature",
            "id": "stac-reader-single-item",
            "bbox": bounds,
            "assets": {
                "spectral": { "href": "./b1.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        store.insert(
            "mem://stac-reader-single/item.json",
            item.to_string().into_bytes(),
        );

        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
        let reader = StacReader::open(
            Arc::clone(&ctx),
            "mem://stac-reader-single/item.json",
            &["spectral".into()],
            None,
            None,
        )
        .await
        .unwrap();

        assert!(format!("{reader:?}").contains("stac-reader-single-item"));
        assert_eq!(reader.rewritten_expr(), None);

        let info = reader.info();
        let try_info = reader.try_info().unwrap();
        assert_eq!(info.bounds_wgs84, try_info.bounds_wgs84);
        assert_eq!(info.band_count, 2);
        assert_eq!(info.band_descriptions, ["spectral_b1", "spectral_b2"]);

        let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 8, 8).unwrap();
        let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
        assert_eq!((buf.width(), buf.height(), buf.bands()), (8, 8, 2));
        assert!((buf.band_to_f32(0).unwrap()[0] - 42.0).abs() < 1e-3);
        assert!((buf.band_to_f32(1).unwrap()[0] - 84.0).abs() < 1e-3);

        // Single-COG render delegates directly to CogReader.
        let png = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    band_style(1, (0.0, 100.0), ColormapName::Viridis),
                    TilerOutputFormat::Raster(OutputFormat::Png),
                ),
            )
            .await
            .unwrap();
        assert_eq!(png.content_type, "image/png");
        assert!(png.bytes.starts_with(b"\x89PNG"));

        let pt = reader
            .point(10.5, 20.5, &PointOpts::default())
            .await
            .unwrap();
        assert_eq!(pt.band_names, info.band_descriptions);
        assert_eq!(pt.values, [Some(42.), Some(84.)]);
        assert!((pt.values[0].unwrap() - 42.0).abs() < 1e-3);

        let per_asset = reader
            .point_per_asset(10.5, 20.5, &PointOpts::default())
            .await
            .unwrap();
        assert_eq!(per_asset.len(), 1);
        assert_eq!(per_asset[0].values.len(), 2);
        assert!((per_asset[0].values[0].unwrap() - 42.0).abs() < 1e-3);
        assert!((per_asset[0].values[1].unwrap() - 84.0).abs() < 1e-3);

        // Multi-band COG without slot_bands prefixes statistics keys as `{name}_{band_key}`.
        let stats = reader
            .statistics(&DatasetStatsOpts::default())
            .await
            .unwrap();
        let s1 = stats.bands.get("spectral_b1").expect("spectral_b1");
        let s2 = stats.bands.get("spectral_b2").expect("spectral_b2");
        assert!((s1.mean.unwrap() - 42.0).abs() < 1e-3);
        assert!((s2.mean.unwrap() - 84.0).abs() < 1e-3);
    }

    #[cfg(feature = "zonal")]
    #[tokio::test]
    async fn stac_reader_slot_bands_remapping_covers_geotiff_vector_auto_and_errors() {
        let bounds = [2.0, 3.0, 3.0, 4.0];
        let store = MemoryByteStore::new();
        store.insert(
            "mem://stac-reader-slots/multi.tif",
            make_cog_f32(16, 16, bounds, &[15.0, 75.0]),
        );
        store.insert(
            "mem://stac-reader-slots/ramp.tif",
            make_ramp_cog_f32(16, 16, bounds),
        );
        let item = serde_json::json!({
            "type": "Feature",
            "id": "stac-reader-slots-item",
            "bbox": bounds,
            "assets": {
                "multi": { "href": "./multi.tif", "type": "image/tiff; application=geotiff" },
                "ramp": { "href": "./ramp.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        store.insert(
            "mem://stac-reader-slots/item.json",
            item.to_string().into_bytes(),
        );

        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
        let parsed = load_stac_item(&ctx, "mem://stac-reader-slots/item.json")
            .await
            .unwrap();

        // Select band 2 of `multi` and band 1 of `ramp` via explicit `slot_bands`.
        let reader = StacReader::from_item_with_opts(
            Arc::clone(&ctx),
            parsed,
            &["multi".into(), "ramp".into()],
            Some(vec![2, 1]),
            &crate::stac::assets::OpenStacAssetsOpts::default(),
        )
        .await
        .unwrap();

        let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 8, 8).unwrap();
        let buf = reader
            .read(
                &geobox,
                &ReadOpts {
                    resample: ResampleMode::Nearest,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(buf.bands(), 2);
        // Slot 0 picked band 2 of `multi` = 75.0.
        assert!((buf.band_to_f32(0).unwrap()[0] - 75.0).abs() < 1e-3);

        // Auto format with buffer_px > 0 exercises padded geobox + polymorphic render path.
        let mut auto_plan = RenderPlan::new(
            band_style(1, (0.0, 100.0), ColormapName::Viridis),
            TilerOutputFormat::Auto,
        );
        auto_plan.buffer_px = 2;
        let auto_out = reader.render(&geobox, &auto_plan).await.unwrap();
        assert_eq!(auto_out.content_type, "image/png");
        assert!(auto_out.bytes.starts_with(b"\x89PNG"));

        // GeoTIFF output path over polymorphic slot_bands.
        let gt_out = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    band_style(1, (0.0, 100.0), ColormapName::Grayscale),
                    TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
                ),
            )
            .await
            .unwrap();
        assert_eq!(gt_out.content_type, "image/tiff; application=geotiff");
        assert!(
            gt_out.bytes.starts_with(b"II*\0") || gt_out.bytes.starts_with(b"MM\0*"),
            "expected valid TIFF header"
        );

        // Vector contours over slot 2 (`ramp`).
        let vec_out = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    RenderStyle::Vector {
                        band_1based: 2,
                        math: None,
                        mode: VectorExtractMode::Contours,
                        spec: ContourExtractSpec {
                            increment: 5.0,
                            minz: Some(5.0),
                            maxz: Some(35.0),
                            max_levels: 16,
                        },
                        mvt_extent: 4096,
                        mvt_buffer: 0,
                        corner_lattice: false,
                    },
                    TilerOutputFormat::GeoJson,
                ),
            )
            .await
            .unwrap();
        assert_eq!(vec_out.content_type, "application/geo+json");
        let gj: serde_json::Value = serde_json::from_slice(&vec_out.bytes).unwrap();
        assert_eq!(gj["type"], "FeatureCollection");

        // Vector output format with non-vector style returns BadRequest.
        let bad_fmt = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    band_style(1, (0.0, 100.0), ColormapName::Grayscale),
                    TilerOutputFormat::GeoJson,
                ),
            )
            .await
            .unwrap_err();
        assert!(matches!(bad_fmt, TilerError::BadRequest(_)));

        // Point respects slot_bands (band 2 of `multi` = 75.0).
        let pt = reader.point(2.5, 3.5, &PointOpts::default()).await.unwrap();
        assert!((pt.values[0].unwrap() - 75.0).abs() < 1e-3);

        // Statistics with slot_bands keys directly by asset name using selected band.
        let stats = reader
            .statistics(&DatasetStatsOpts::default())
            .await
            .unwrap();
        let m_stat = stats.bands.get("multi").expect("multi band 2 stat");
        assert!((m_stat.mean.unwrap() - 75.0).abs() < 1e-3);
        assert!(stats.bands.contains_key("ramp"));
    }

    #[tokio::test]
    async fn adjacent_native_grid_in_both_orders() {
        let store = MemoryByteStore::new();
        for (name, x, value) in [("left", 0., 10.), ("right", 4., 20.)] {
            store.insert(
                format!("mem://adjacent/{name}.tif"),
                make_cog_f32(4, 4, [x, 0., x + 4., 4.], &[value]),
            );
        }
        let uri = "mem://adjacent/item.json";
        store.insert(uri,serde_json::json!({"type":"Feature","id":"adjacent","bbox":[0,0,8,4],"assets":{"left":{"href":"./left.tif"},"right":{"href":"./right.tif"}}}).to_string().into_bytes());
        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
        for (names, right) in [(["left", "right"], 2), (["right", "left"], 1)] {
            let reader = StacReader::open(ctx.clone(), uri, &names.map(String::from), None, None)
                .await
                .unwrap();
            let grid = crate::plan::Target::preview(0)
                .geobox(|| reader.try_info())
                .unwrap();
            assert_eq!(grid.bounds(), [0., 0., 8., 4.]);
            assert_eq!((grid.width, grid.height), (8, 4));
            let buf = reader
                .read(
                    &grid,
                    &ReadOpts {
                        bands: BandSelection::Indices(vec![right]),
                        resample: ResampleMode::Nearest,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            for row in buf.band_f32_slice(0).unwrap().as_chunks::<8>().0 {
                assert_eq!(&row[4..], &[20.; 4]);
            }
            for row in buf.mask().to_alpha_vec(32).as_chunks::<8>().0 {
                assert_eq!(row, &[0, 0, 0, 0, 255, 255, 255, 255]);
            }
        }
    }

    #[cfg(feature = "zonal")]
    #[tokio::test]
    async fn stac_reader_multi_cog_union_bounds_expr_and_wide_f64_geotiff() {
        let b_left = [0.0, 0.0, 2.0, 2.0];
        let b_right = [1.0, 0.0, 3.0, 2.0];
        let store = MemoryByteStore::new();
        store.insert(
            "mem://stac-reader-multi/red.tif",
            make_cog_f32(16, 16, b_left, &[100.0]),
        );
        store.insert(
            "mem://stac-reader-multi/nir.tif",
            make_cog_f32(16, 16, b_right, &[300.0]),
        );
        store.insert(
            "mem://stac-reader-multi/wide.tif",
            make_cog_f64(8, 8, b_left, 1_000_000.25),
        );
        let item = serde_json::json!({
            "type": "Feature",
            "id": "stac-reader-multi-item",
            "bbox": [0.0, 0.0, 3.0, 2.0],
            "assets": {
                "red": { "href": "./red.tif", "type": "image/tiff; application=geotiff" },
                "nir": { "href": "./nir.tif", "type": "image/tiff; application=geotiff" },
                "wide": { "href": "./wide.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        store.insert(
            "mem://stac-reader-multi/item.json",
            item.to_string().into_bytes(),
        );

        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
        let reader = StacReader::open(
            Arc::clone(&ctx),
            "mem://stac-reader-multi/item.json",
            &["nir".into(), "red".into()],
            Some("(nir - red) / (nir + red)"),
            None,
        )
        .await
        .unwrap();

        assert!(reader.rewritten_expr().is_some());
        let info = reader.info();
        assert_eq!(info.bounds_wgs84, [0.0, 0.0, 3.0, 2.0]);
        assert_eq!(info.band_count, 2);

        // Multi-COG render delegates to MultiCogReader.
        let overlap = GeoBox::from_bbox([1.0, 0.0, 2.0, 2.0], CrsModel::WGS84, 8, 8).unwrap();
        let png = reader
            .render(
                &overlap,
                &RenderPlan::new(
                    band_style(1, (0.0, 400.0), ColormapName::Grayscale),
                    TilerOutputFormat::Raster(OutputFormat::Png),
                ),
            )
            .await
            .unwrap();
        assert_eq!(png.content_type, "image/png");
        assert!(png.bytes.starts_with(b"\x89PNG"));

        // Read applies rewritten NDVI expression = (300 - 100) / (300 + 100) = 0.5.
        let buf = reader
            .read(
                &overlap,
                &ReadOpts {
                    resample: ResampleMode::Nearest,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!((buf.band_to_f32(0).unwrap()[0] - 0.5).abs() < 1e-4);

        // Point applies the same rewritten expression as `read`: (300 - 100) / (300 + 100).
        let pt = reader.point(1.5, 1.0, &PointOpts::default()).await.unwrap();
        assert_eq!(pt.band_names, vec!["b1"]);
        assert_eq!(pt.values.len(), 1);
        assert!((pt.values[0].unwrap() - 0.5).abs() < 1e-4);

        // Single-band COGs without slot_bands key statistics directly by asset name.
        let stats = reader
            .statistics(&DatasetStatsOpts::default())
            .await
            .unwrap();
        assert!((stats.bands["red"].mean.unwrap() - 100.0).abs() < 1e-3);
        assert!((stats.bands["nir"].mean.unwrap() - 300.0).abs() < 1e-3);

        // Float64 COG with explicit slot_bands exercises `use_wide_f64` GeoTIFF output branch.
        let parsed = load_stac_item(&ctx, "mem://stac-reader-multi/item.json")
            .await
            .unwrap();
        let wide_reader = StacReader::from_item_with_opts(
            Arc::clone(&ctx),
            parsed,
            &["wide".into()],
            Some(vec![1]),
            &crate::stac::assets::OpenStacAssetsOpts::default(),
        )
        .await
        .unwrap();
        let wide_box = GeoBox::from_bbox(b_left, CrsModel::WGS84, 4, 4).unwrap();
        let gt = wide_reader
            .render(
                &wide_box,
                &RenderPlan::new(
                    band_style(1, (0.0, 1.0), ColormapName::Grayscale),
                    TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
                ),
            )
            .await
            .unwrap();
        assert_eq!(gt.content_type, "image/tiff; application=geotiff");
        assert!(gt.bytes.starts_with(b"II*\0") || gt.bytes.starts_with(b"MM\0*"));
    }

    #[cfg(all(feature = "zarr", feature = "zonal"))]
    #[tokio::test]
    async fn stac_reader_mixed_cog_and_zarr_read_render_point_and_stats() {
        let bounds = [-5.0, 35.0, -4.0, 36.0];
        let store = MemoryByteStore::new();
        store.insert(
            "mem://stac-reader-mixed/cog.tif",
            make_cog_f32(8, 8, bounds, &[50.0]),
        );
        insert_const_zarr_v2(&store, "mem://stac-reader-mixed/era5.zarr", bounds, 20.0);
        let item = serde_json::json!({
            "type": "Feature",
            "id": "stac-reader-mixed-item",
            "bbox": bounds,
            "assets": {
                "cog": { "href": "./cog.tif", "type": "image/tiff; application=geotiff" },
                "zarr": { "href": "mem://stac-reader-mixed/era5.zarr", "type": "application/vnd+zarr" }
            }
        });
        store.insert(
            "mem://stac-reader-mixed/item.json",
            item.to_string().into_bytes(),
        );

        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
        let reader = StacReader::open(
            Arc::clone(&ctx),
            "mem://stac-reader-mixed/item.json",
            &["cog".into(), "zarr".into()],
            None,
            None,
        )
        .await
        .unwrap();

        let info = reader.info();
        assert_eq!(info.band_count, 2);
        assert_eq!(info.band_descriptions, vec!["cog", "zarr"]);

        let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 8, 8).unwrap();
        let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
        assert_eq!(buf.bands(), 2);
        assert!((buf.band_to_f32(0).unwrap()[0] - 50.0).abs() < 1e-3);
        assert!((buf.band_to_f32(1).unwrap()[0] - 20.0).abs() < 1e-3);

        // Render PNG & GeoTIFF over mixed COG+Zarr assets.
        let png = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    band_style(2, (0.0, 50.0), ColormapName::Viridis),
                    TilerOutputFormat::Raster(OutputFormat::Png),
                ),
            )
            .await
            .unwrap();
        assert!(png.bytes.starts_with(b"\x89PNG"));

        let gt = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    band_style(2, (0.0, 50.0), ColormapName::Grayscale),
                    TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
                ),
            )
            .await
            .unwrap();
        assert_eq!(gt.content_type, "image/tiff; application=geotiff");
        assert!(gt.bytes.starts_with(b"II*\0") || gt.bytes.starts_with(b"MM\0*"));

        // Point & point_per_asset & statistics.
        let pt = reader
            .point(-4.5, 35.5, &PointOpts::default())
            .await
            .unwrap();
        assert_eq!(pt.values.len(), 2);
        assert!((pt.values[0].unwrap() - 50.0).abs() < 1e-3);
        assert!((pt.values[1].unwrap() - 20.0).abs() < 1e-3);

        let per_asset = reader
            .point_per_asset(-4.5, 35.5, &PointOpts::default())
            .await
            .unwrap();
        assert_eq!(per_asset.len(), 2);
        assert!((per_asset[1].values[0].unwrap() - 20.0).abs() < 1e-3);

        let stats = reader
            .statistics(&DatasetStatsOpts::default())
            .await
            .unwrap();
        assert!((stats.bands["cog"].mean.unwrap() - 50.0).abs() < 1e-3);
        assert!((stats.bands["zarr"].mean.unwrap() - 20.0).abs() < 1e-3);
    }

    #[cfg(feature = "zonal")]
    #[tokio::test]
    async fn stac_multi_epoch_reader_intersection_and_where_union_and_raw_slots() {
        let b1 = [0.0, 0.0, 2.0, 2.0];
        let b2 = [1.0, 0.0, 3.0, 2.0];
        let store = MemoryByteStore::new();
        store.insert(
            "mem://stac-me/t1_val.tif",
            make_cog_f32(16, 16, b1, &[10.0]),
        );
        // Left quarter of t2 ([1.0, 1.5)) is NaN (nodata); remaining [1.5, 3.0) is 35.0.
        let t2_bytes = cogzilla_tiff::fixture::GeoTiffBuilder::new(16, 16)
            .bounds(b2)
            .build_f32_fn(1, |_, x, _| if x < 4 { f32::NAN } else { 35.0 });
        store.insert("mem://stac-me/t2_val.tif", t2_bytes);
        let item1 = serde_json::json!({
            "type": "Feature",
            "id": "stac-me-t1",
            "bbox": b1,
            "assets": {
                "val": { "href": "./t1_val.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        let item2 = serde_json::json!({
            "type": "Feature",
            "id": "stac-me-t2",
            "bbox": b2,
            "assets": {
                "val": { "href": "./t2_val.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        store.insert("mem://stac-me/item1.json", item1.to_string().into_bytes());
        store.insert("mem://stac-me/item2.json", item2.to_string().into_bytes());

        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
        let uris = vec![
            "mem://stac-me/item1.json".to_string(),
            "mem://stac-me/item2.json".to_string(),
        ];
        let specs = vec![AssetSpec::named("val")];

        // 1. Standard difference expression uses Intersection mode.
        let diff_reader = StacMultiEpochReader::open(
            Arc::clone(&ctx),
            &uris,
            &StacMultiEpochOpenOpts {
                asset_specs: &specs,
                asset_bidx_by_name: &[],
                expr_raw: Some("t2_val - t1_val"),
                top_bidx: &[],
                nodata: None,
                asset_as_band: true,
            },
        )
        .await
        .unwrap();

        assert!(format!("{diff_reader:?}").contains("StacMultiEpochReader"));
        assert_eq!(
            diff_reader.footprint_mode(),
            EpochFootprintMode::Intersection
        );
        assert!(diff_reader.rewritten_expr().is_some());

        let info = diff_reader.info();
        let try_info = diff_reader.try_info().unwrap();
        assert_eq!(info.bounds_wgs84, [1.0, 0.0, 2.0, 2.0]);
        assert_eq!(try_info.bounds_wgs84, [1.0, 0.0, 2.0, 2.0]);
        assert_eq!(info.band_count, 1);
        assert_eq!(info.band_descriptions, vec!["b1"]);

        let overlap = GeoBox::from_bbox([1.0, 0.0, 2.0, 2.0], CrsModel::WGS84, 8, 8).unwrap();
        let buf = diff_reader
            .read(
                &overlap,
                &ReadOpts {
                    resample: ResampleMode::Nearest,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let diff_vals = buf.band_to_f32(0).unwrap();
        assert!(diff_vals[0].is_nan(), "left half of overlap has NaN in t2");
        assert!((diff_vals[7] - 25.0).abs() < 1e-3);

        let png = diff_reader
            .render(
                &overlap,
                &RenderPlan::new(
                    band_style(1, (0.0, 50.0), ColormapName::Viridis),
                    TilerOutputFormat::Raster(OutputFormat::Png),
                ),
            )
            .await
            .unwrap();
        assert_eq!(png.content_type, "image/png");
        assert!(png.bytes.starts_with(b"\x89PNG"));

        // Point inside valid overlap evaluates to 35 - 10 = 25.
        let pt_in = diff_reader
            .point(1.75, 1.0, &PointOpts::default())
            .await
            .unwrap();
        assert_eq!(pt_in.band_names, vec!["b1"]);
        assert!((pt_in.values[0].unwrap() - 25.0).abs() < 1e-3);

        // Point inside overlap where t2 is NaN yields None for non-where expression.
        let pt_nan = diff_reader
            .point(1.25, 1.0, &PointOpts::default())
            .await
            .unwrap();
        assert_eq!(pt_nan.values, vec![None]);

        // Point completely outside t2 bounds returns NotFound.
        let pt_oob = diff_reader
            .point(0.5, 1.0, &PointOpts::default())
            .await
            .unwrap_err();
        assert!(matches!(pt_oob, TilerError::OutOfBounds(_)));

        let stats = diff_reader
            .statistics(&DatasetStatsOpts::default())
            .await
            .unwrap();
        let b1_stat = stats.bands.get("b1").expect("b1 stats");
        // The overlap is 8 x 16 native pixels, with four nodata columns.
        assert!(matches!(b1_stat.valid_pixels, StatCount::Int(64)));
        assert!((b1_stat.mean.unwrap() - 25.0).abs() < 1e-2);

        // 2. `where(...)` expression switches to Union mode and allows NaN slots in point().
        let where_reader = StacMultiEpochReader::open(
            Arc::clone(&ctx),
            &uris,
            &StacMultiEpochOpenOpts {
                asset_specs: &specs,
                asset_bidx_by_name: &[],
                expr_raw: Some("where(isfinite(t2_val), t2_val, t1_val)"),
                top_bidx: &[],
                nodata: None,
                asset_as_band: true,
            },
        )
        .await
        .unwrap();
        assert_eq!(where_reader.footprint_mode(), EpochFootprintMode::Union);
        assert_eq!(where_reader.info().bounds_wgs84, [0.0, 0.0, 3.0, 2.0]);
        // At (1.25, 1.0), t2_val is NaN, so `where` falls back to t1_val = 10.0.
        let pt_fallback = where_reader
            .point(1.25, 1.0, &PointOpts::default())
            .await
            .unwrap();
        assert!((pt_fallback.values[0].unwrap() - 10.0).abs() < 1e-3);

        // 3. Raw multi-epoch slots without expression return per-slot point values.
        let raw_reader = StacMultiEpochReader::open(
            Arc::clone(&ctx),
            &uris,
            &StacMultiEpochOpenOpts {
                asset_specs: &specs,
                asset_bidx_by_name: &[],
                expr_raw: None,
                top_bidx: &[],
                nodata: None,
                asset_as_band: true,
            },
        )
        .await
        .unwrap();
        assert_eq!(raw_reader.rewritten_expr(), None);
        let pt_raw = raw_reader
            .point(1.75, 1.0, &PointOpts::default())
            .await
            .unwrap();
        assert_eq!(pt_raw.values.len(), 2);
        assert!((pt_raw.values[0].unwrap() - 10.0).abs() < 1e-3);
        assert!((pt_raw.values[1].unwrap() - 35.0).abs() < 1e-3);
    }

    #[tokio::test]
    async fn stac_reader_vector_allows_axis_aligned_rejects_rotated_and_geotiff_caps_4096() {
        let bounds = [2.0, 3.0, 3.0, 4.0];
        let store = MemoryByteStore::new();
        store.insert(
            "mem://stac-vec/multi.tif",
            make_cog_f32(16, 16, bounds, &[15.0, 75.0]),
        );
        store.insert("mem://stac-vec/ramp.tif", make_ramp_cog_f32(16, 16, bounds));
        let item = serde_json::json!({
            "type": "Feature",
            "id": "stac-vec-item",
            "bbox": bounds,
            "assets": {
                "multi": { "href": "./multi.tif", "type": "image/tiff; application=geotiff" },
                "ramp": { "href": "./ramp.tif", "type": "image/tiff; application=geotiff" }
            }
        });
        store.insert("mem://stac-vec/item.json", item.to_string().into_bytes());

        let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
        let parsed = load_stac_item(&ctx, "mem://stac-vec/item.json")
            .await
            .unwrap();
        // Explicit slot_bands forces the polymorphic StacReader render path.
        let reader = StacReader::from_item_with_opts(
            Arc::clone(&ctx),
            parsed,
            &["multi".into(), "ramp".into()],
            Some(vec![2, 1]),
            &crate::stac::assets::OpenStacAssetsOpts::default(),
        )
        .await
        .unwrap();

        let geobox_8x8 = |a, b, c, d, e, f| {
            GeoBox::new(
                CrsModel::WGS84,
                cogzilla_raster::Affine2D { a, b, c, d, e, f },
                8,
                8,
            )
            .unwrap()
        };
        let north_up = geobox_8x8(0.125, 0.0, 2.0, 0.0, -0.125, 4.0);
        let south_up = geobox_8x8(0.125, 0.0, 2.0, 0.0, 0.125, 3.0);
        let x_flipped = geobox_8x8(-0.125, 0.0, 3.0, 0.0, -0.125, 4.0);
        let rotated = geobox_8x8(0.0, 0.125, 2.0, -0.125, 0.0, 4.0);

        for corner_lattice in [false, true] {
            let plan = RenderPlan::new(
                RenderStyle::Vector {
                    band_1based: 2,
                    math: None,
                    mode: crate::plan::VectorExtractMode::Contours,
                    spec: crate::plan::ContourExtractSpec {
                        increment: 10.0,
                        minz: None,
                        maxz: None,
                        max_levels: 100,
                    },
                    mvt_extent: 4096,
                    mvt_buffer: 0,
                    corner_lattice,
                },
                TilerOutputFormat::GeoJson,
            );
            let nu_out = reader.render(&north_up, &plan).await.unwrap();
            for (label, gb) in [("south_up", &south_up), ("x_flipped", &x_flipped)] {
                let out = reader.render(gb, &plan).await.unwrap();
                assert_eq!(
                    out.bytes, nu_out.bytes,
                    "{label} (corner_lattice={corner_lattice}): expected byte-identical GeoJSON"
                );
            }
            let err = reader.render(&rotated, &plan).await.unwrap_err();
            assert!(
                matches!(err, TilerError::NotImplemented(_)),
                "rotated (corner_lattice={corner_lattice}): expected NotImplemented, got {err:?}"
            );
        }

        // All-COG StacReader (including slot_bands remapping) now renders south-up and rotated GeoBoxes.
        let single_b1 = band_style(1, (0.0, 100.0), ColormapName::Grayscale);
        let raster_plan = RenderPlan::new(
            single_b1.clone(),
            TilerOutputFormat::Raster(OutputFormat::Png),
        );
        assert!(
            reader
                .render(&south_up, &raster_plan)
                .await
                .unwrap()
                .bytes
                .starts_with(b"\x89PNG")
        );

        // Remapped GeoTIFF on rotated GeoBox preserves exact affine and remapped band 2 (75.0).
        let gt_plan = RenderPlan::new(single_b1, TilerOutputFormat::GeoTiff(Default::default()));
        let mut rot_gt_plan = gt_plan.clone();
        rot_gt_plan.resample = ResampleMode::Nearest;
        let rot_gt = reader.render(&rotated, &rot_gt_plan).await.unwrap();
        let gt_store = MemoryByteStore::new();
        gt_store.insert("mem://rot_stac_out.tif", rot_gt.bytes.to_vec());
        let gt_ctx = Arc::new(TilerContext::new(gt_store.clone(), 4 * 1024 * 1024));
        let reopened = gt_ctx.open_cog("mem://rot_stac_out.tif").await.unwrap();
        let got_aff = reopened.index.full_res().pixel_to_crs;
        let diffs = [
            got_aff.a - rotated.affine.a,
            got_aff.b - rotated.affine.b,
            got_aff.c - rotated.affine.c,
            got_aff.d - rotated.affine.d,
            got_aff.e - rotated.affine.e,
            got_aff.f - rotated.affine.f,
        ];
        assert!(
            diffs.iter().all(|d| d.abs() < 1e-6),
            "rotated STAC GeoTIFF affine mismatch: got {got_aff:?}"
        );
        let rt = CogReader::from_opened(Arc::clone(&gt_ctx), reopened)
            .read(
                &north_up,
                &ReadOpts {
                    resample: ResampleMode::Nearest,
                    ..ReadOpts::default()
                },
            )
            .await
            .unwrap();
        assert!(
            rt.band_f32_slice(0)
                .unwrap()
                .iter()
                .all(|&v| (v - 75.0).abs() < 1e-4),
            "reopened rotated STAC GeoTIFF pixels did not match remapped band 2"
        );

        // Wide-dtype (Float64) GeoTIFF on south-up returns NotImplemented rather than quantizing.
        gt_store.insert(
            "mem://f64.tif",
            cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 4)
                .bounds(bounds)
                .build_typed_f64_fn(SampleType::Float64, 1, |_, _, _| 1e12),
        );
        let f64_cog = gt_ctx.open_cog("mem://f64.tif").await.unwrap();
        let f64_reader = StacReader::<MemoryByteStore, MemoryByteStore>::from_opened(
            gt_ctx,
            reader.item.clone(),
            vec!["b1".into()],
            crate::stac::assets::ResolvedAssets::AllCog(vec![f64_cog]),
            Some(vec![1]),
            None,
        );
        let f64_err = f64_reader
            .render(&south_up, &rot_gt_plan)
            .await
            .unwrap_err();
        assert!(
            matches!(f64_err, TilerError::NotImplemented(_)),
            "expected NotImplemented for south-up wide f64 GeoTIFF, got {f64_err:?}"
        );

        // >4096px GeoTIFF request returns BadRequest instead of clamping to a corrupt TIFF.
        let wide = GeoBox::from_bbox_epsg(bounds, 4326, 4100, 2).unwrap();
        let err = reader.render(&wide, &gt_plan).await.unwrap_err();
        assert!(
            matches!(&err, TilerError::BadRequest(msg) if msg.contains("exceed maximum 4096x4096")),
            "expected >4096 GeoTIFF BadRequest, got {err:?}"
        );
    }
}

#[test]
fn point_expression_observes_missing_slots_without_where() {
    let (values, _) = eval_point_expression("isnan(b1) + b2", &[None, Some(10.0)]).unwrap();
    assert_eq!(values, [Some(11.0)]);
}

#[test]
fn point_expression_preserves_f64_operands() {
    let (values, _) =
        eval_point_expression("b1 - b2", &[Some(16_777_217.0), Some(16_777_216.0)]).unwrap();
    assert_eq!(values, [Some(1.0)]);
}

#[test]
fn identical_native_grids_preserve_rotation_and_mixed_crs_uses_wgs84() {
    let mut left = sample_info([0., 0., 4., 4.], SampleType::Float32, 4, 4);
    left.native_affine = Some(cogzilla_raster::Affine2D {
        a: 0.,
        b: 1.,
        c: 0.,
        d: 1.,
        e: 0.,
        f: 0.,
    });
    let merge = |other| {
        combine_asset_infos(
            vec![left.clone(), other],
            &["left".into(), "right".into()],
            None,
            EpochFootprintMode::Union,
        )
    };
    assert_eq!(merge(left.clone()).native_affine, left.native_affine);
    let mut right = sample_info([4., 0., 8., 4.], SampleType::Float32, 4, 4);
    right.crs = Some(CrsModel::WEB_MERCATOR);
    right.native_affine = Some(
        GeoBox::from_bbox(
            [445277., 0., 890555., 445640.],
            CrsModel::WEB_MERCATOR,
            4,
            4,
        )
        .unwrap()
        .affine,
    );
    let mixed = merge(right);
    assert!(mixed.native_affine.is_none());
    let grid = crate::plan::Target::preview(0)
        .geobox(|| Ok(mixed))
        .unwrap();
    assert_eq!(grid.crs, CrsModel::WGS84);
    assert_eq!(grid.bounds(), [0., 0., 8., 4.]);
}

#[test]
fn semicolon_point_expression_shares_inputs_only() {
    assert_eq!(
        eval_point_expression("b1;b2", &[None, Some(10.)])
            .unwrap()
            .0,
        [None, None]
    );
    assert_eq!(
        eval_point_expression("b1 / b2;b1", &[Some(4.), Some(0.), None])
            .unwrap()
            .0,
        [None, Some(4.)]
    );
}

#[test]
fn combine_wgs84_bounds_handles_antimeridian_and_disjoint_boxes() {
    use EpochFootprintMode::{Intersection, Union};
    let lat = |w: f64, e: f64| [w, -5.0, e, 5.0];
    let inter = |a: [f64; 4], b: [f64; 4]| {
        let out = combine_wgs84_bounds(&[a, b], Intersection);
        assert_eq!(out, combine_wgs84_bounds(&[b, a], Intersection));
        out
    };
    let cross = lat(170., -170.);
    assert_eq!(inter(lat(0., 2.), lat(3., 5.)), None);
    assert_eq!(inter(lat(0., 2.), lat(2., 5.)), None);
    assert_eq!(inter(cross, lat(0., 10.)), None);
    assert_eq!(inter(cross, lat(175., -175.)), Some(lat(175., -175.)));
    assert_eq!(inter(cross, lat(-178., -172.)), Some(lat(-178., -172.)));
    assert_eq!(inter(cross, lat(175., 179.)), Some(lat(175., 179.)));
    // Unwrapped `east > 180` inputs keep that form.
    assert_eq!(
        inter(lat(170., 190.), lat(-178., -172.)),
        Some(lat(-178., -172.))
    );
    assert_eq!(
        inter(lat(170., 190.), lat(175., 185.)),
        Some(lat(175., 185.))
    );

    let union = |mut boxes: Vec<[f64; 4]>| {
        let out = combine_wgs84_bounds(&boxes, Union).unwrap();
        boxes.reverse();
        assert_eq!(combine_wgs84_bounds(&boxes, Union), Some(out));
        out
    };
    assert_eq!(union(vec![lat(0., 2.), lat(3., 5.)]), lat(0., 5.));
    assert_eq!(union(vec![cross, lat(175., -175.)]), lat(170., -170.));
    assert_eq!(union(vec![cross, lat(160., 165.)]), lat(160., -170.));
    assert_eq!(union(vec![cross, lat(-160., -150.)]), lat(170., -150.));
    assert_eq!(
        union(vec![cross, lat(0., 10.), lat(160., 165.)]),
        lat(0., -170.)
    );
    assert_eq!(union(vec![lat(-180., 180.), cross]), lat(-180., 180.));
}

#[test]
fn combine_wgs84_bounds_is_order_independent() {
    use EpochFootprintMode::{Intersection, Union};
    let lat = |w: f64, e: f64| [w, -5.0, e, 5.0];
    let check = |mode, mut boxes: Vec<[f64; 4]>, expected: Option<[f64; 4]>| {
        for _ in 0..2 {
            for _ in 0..boxes.len() {
                boxes.rotate_left(1);
                assert_eq!(combine_wgs84_bounds(&boxes, mode), expected, "{boxes:?}");
            }
            boxes.reverse();
        }
    };
    // `A ∩ B` has two pieces, and `C` lies in neither.
    let (a, b) = (lat(-170., 170.), lat(160., -160.));
    check(Intersection, vec![a, b, lat(175., 179.)], None);
    check(
        Intersection,
        vec![a, b, lat(165., 168.)],
        Some(lat(165., 168.)),
    );
    check(Intersection, vec![a, b], Some(lat(160., -160.)));
    // Equal gaps: the smaller west wins.
    check(
        Union,
        vec![lat(170., -170.), lat(-10., 10.)],
        Some(lat(-10., -170.)),
    );
    // Neighbours across the antimeridian need no `west > east` input.
    check(
        Union,
        vec![lat(170., 179.), lat(-179., -170.)],
        Some(lat(170., -170.)),
    );
    check(Union, vec![lat(0., 2.), lat(3., 5.)], Some(lat(0., 5.)));
    check(
        Union,
        vec![lat(0.3, 5.5), lat(10.1, 20.7)],
        Some(lat(0.3, 20.7)),
    );
    check(Union, vec![lat(5., 5.), lat(10., 20.)], Some(lat(5., 20.)));
    check(
        Union,
        vec![lat(0., 180.), lat(180., 360.)],
        Some(lat(0., 360.)),
    );
    check(
        Union,
        vec![lat(200., 210.), lat(220., 230.)],
        Some(lat(200., 230.)),
    );
}

#[test]
fn combined_geographic_grid_crosses_the_antimeridian() {
    let grid = |w, e| Some(GeoBox::from_bbox([w, 0., e, 9.], CrsModel::WGS84, 9, 9).unwrap());
    for (first, second) in [
        ((170., 179.), (-179., -170.)),
        ((-179., -170.), (170., 179.)),
    ] {
        let out = combined_grid(
            [grid(first.0, first.1), grid(second.0, second.1)],
            EpochFootprintMode::Union,
        )
        .unwrap();
        assert_eq!(out.bounds(), [170., 0., 190., 9.]);
        assert_eq!((out.width, out.height), (20, 9));
    }
}

#[test]
fn footprint_dims_survive_degenerate_spacing() {
    let info = |b| sample_info(b, SampleType::Float32, 100, 100);
    let normal = info([0., 0., 10., 5.]);
    let bounds = [0., 0., 10., 5.];
    for degenerate in [[5., 0., 5., 5.], [0., 2., 10., 2.]] {
        let infos = [info(degenerate), normal.clone()];
        assert_eq!(footprint_dims(&infos, bounds), (100, 100));
    }
    assert_eq!(footprint_dims(&[info([5., 0., 5., 5.])], bounds), (0, 0));
    // A spacing so fine that the pixel count overflows keeps the aspect ratio.
    let fine = info([0., 0., 1e-310, 1e-310]);
    assert_eq!(footprint_dims(&[fine], bounds), (200, 100));
}

#[test]
fn window_dims_measure_antimeridian_boxes_the_short_way() {
    let cross = [170., -10., -170., 10.];
    assert_eq!(
        crate::plan::dims::bbox_aspect_dims(cross, 100, None, None),
        (100, 100)
    );
    #[cfg(feature = "polygon-stats")]
    assert_eq!(
        crate::plan::dims::native_window_dims(cross, [170., -10., 190., 10.], 200, 200),
        (200, 200)
    );
}

#[cfg(feature = "polygon-stats")]
#[test]
fn union_reference_grid_extends_across_the_antimeridian() {
    for (west, expected) in [
        (170., [170., 0., 190., 10.]),
        (-180., [-190., 0., -170., 10.]),
    ] {
        let first = GeoBox::from_bbox([west, 0., west + 10., 10.], CrsModel::WGS84, 10, 10);
        let grid = crate::polygon_stats::union_reference_grid(
            Some(first.unwrap()),
            [170., 0., -170., 10.],
        )
        .unwrap()
        .unwrap();
        assert_eq!(grid.bounds(), expected);
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod footprint_tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ResampleMode;

    type Raster = (u32, u16, [f64; 4], f32);

    fn context(rasters: [Raster; 2]) -> Arc<TilerContext<MemoryByteStore>> {
        let store = MemoryByteStore::new();
        for (name, (size, epsg, bounds, value)) in ["a", "b"].into_iter().zip(rasters) {
            let tiff = cogzilla_tiff::fixture::GeoTiffBuilder::new(size, size)
                .bounds(bounds)
                .epsg(epsg)
                .build_f32_const(&[value]);
            store.insert(format!("mem://fp/{name}.tif"), tiff);
            let item = serde_json::json!({
                "type": "Feature", "id": name,
                "assets": {"val": {"href": format!("./{name}.tif")}}
            });
            store.insert(
                format!("mem://fp/{name}.json"),
                item.to_string().into_bytes(),
            );
        }
        let item = serde_json::json!({
            "type": "Feature", "id": "both",
            "assets": {"a": {"href": "./a.tif"}, "b": {"href": "./b.tif"}}
        });
        store.insert("mem://fp/both.json", item.to_string().into_bytes());
        Arc::new(TilerContext::new(store, 8 * 1024 * 1024))
    }

    #[tokio::test]
    async fn disjoint_intersection_is_an_error() {
        let utm = |x: f64| [x, 4_200_000., x + 1000., 4_201_000.];
        for rasters in [
            [
                (2, 4326, [0., 0., 2., 2.], 1.),
                (2, 4326, [3., 0., 5., 2.], 2.),
            ],
            [
                (2, 4326, [3., 0., 5., 2.], 1.),
                (2, 4326, [0., 0., 2., 2.], 2.),
            ],
            // Disjoint in UTM, although the WGS84 envelopes overlap.
            [(2, 32614, utm(700_000.), 1.), (2, 32614, utm(701_001.), 2.)],
        ] {
            let reader = StacMultiEpochReader::open(
                context(rasters),
                &["mem://fp/a.json".into(), "mem://fp/b.json".into()],
                &StacMultiEpochOpenOpts {
                    asset_specs: &[AssetSpec::named("val")],
                    asset_bidx_by_name: &[],
                    expr_raw: Some("t2_val - t1_val"),
                    top_bidx: &[],
                    nodata: None,
                    asset_as_band: true,
                },
            )
            .await
            .unwrap();
            assert!(matches!(reader.try_info(), Err(TilerError::BadRequest(_))));
            let target = crate::plan::Target::preview(1024);
            assert!(target.geobox(|| reader.try_info()).is_err());
            assert!(target.geobox(|| Ok(reader.info())).is_err());
        }
    }

    #[tokio::test]
    async fn mixed_crs_default_read_ignores_asset_order() {
        let ctx = context([
            (10, 4326, [0., 0., 10., 10.], 1.),
            (2, 3857, [556_597., 0., 1_669_792., 1_118_890.], 2.),
        ]);
        let mut results = Vec::new();
        for names in [["a", "b"], ["b", "a"]] {
            let names = names.map(String::from);
            let reader = StacReader::open(ctx.clone(), "mem://fp/both.json", &names, None, None)
                .await
                .unwrap();
            let info = reader.try_info().unwrap();
            let grid = crate::plan::Target::preview(0)
                .geobox(|| Ok(info.clone()))
                .unwrap();
            let opts = ReadOpts {
                resample: ResampleMode::Nearest,
                ..Default::default()
            };
            let buf = reader.read(&grid, &opts).await.unwrap();
            let mut bands: Vec<Vec<u32>> = (0..2)
                .map(|i| {
                    let band = buf.band_to_f32(i).unwrap();
                    band.iter().map(|v| v.to_bits()).collect()
                })
                .collect();
            if names[0] == "b" {
                bands.reverse();
            }
            assert!(bands[1].iter().any(|&v| f32::from_bits(v) == 2.));
            results.push((
                (info.width, info.height, info.bounds_wgs84),
                (info.minzoom, info.maxzoom),
                bands,
            ));
        }
        assert_eq!(results[0], results[1]);
        let (width, height, bounds) = results[0].0;
        assert_eq!(
            f64::from(width),
            (bounds[2] - bounds[0]).ceil(),
            "finest pixel is 1 degree"
        );
        assert_eq!(f64::from(height), (bounds[3] - bounds[1]).ceil());
    }

    #[cfg(feature = "zonal")]
    #[tokio::test]
    async fn mixed_crs_native_sizing_ignores_asset_order() {
        let rasters = [
            (10, 4326, [0., 0., 10., 10.], 1.),
            (2, 3857, [556_597., 0., 1_669_792., 1_118_890.], 2.),
        ];
        let ctx = context(rasters);
        let mut uris = ["mem://fp/a.json".to_string(), "mem://fp/b.json".to_string()];
        let mut counts = Vec::new();
        for _ in 0..2 {
            let reader = StacMultiEpochReader::open(
                ctx.clone(),
                &uris,
                &StacMultiEpochOpenOpts {
                    asset_specs: &[AssetSpec::named("val")],
                    asset_bidx_by_name: &[],
                    expr_raw: None,
                    top_bidx: &[],
                    nodata: None,
                    asset_as_band: true,
                },
            )
            .await
            .unwrap();
            let info = reader.try_info().unwrap();
            let opts = DatasetStatsOpts {
                max_size: 0,
                ..Default::default()
            };
            let stats = reader.statistics(&opts).await.unwrap();
            let mut total: Vec<String> = stats
                .bands
                .values()
                .map(|b| format!("{:?}", (b.count, b.masked_pixels)))
                .collect();
            total.sort();

            let assets: Vec<_> = reader
                .assets
                .iter()
                .map(|a| {
                    crate::stac::native_assets::NativeStacAsset::Cog(a.as_cog().unwrap().clone())
                })
                .collect();
            let plan = crate::stac::route_ops::choose_stac_preview_plan(
                &ctx,
                &assets,
                &assets[0],
                info.bounds_wgs84,
                true,
                EpochFootprintMode::Union,
                None,
                None,
                0,
                None,
                None,
                "image/png",
                &crate::ortho::OrthoOptions::default(),
                |_, _| unreachable!(),
            )
            .unwrap();
            counts.push((info.width, info.height, total, plan.out_w, plan.out_h));
            uris.reverse();
        }
        assert_eq!(counts[0], counts[1]);
    }
}

#[test]
fn covering_arc_near_tie_gaps_and_unwrapped_union_reference_grid_are_order_independent_3223() {
    use EpochFootprintMode::Union;
    // Astra Turn 2 near-tie stairstep counterexample: 3 gaps differing by 0.75 * LON_EPS.
    let boxes = vec![
        [-120.0, -5.0, -110.000_000_000_75, 5.0],
        [0.0, -5.0, 9.999_999_998_50, 5.0],
        [120.0, -5.0, 130.0, 5.0],
    ];
    let fwd = combine_wgs84_bounds(&boxes, Union).unwrap();
    let mut rev = boxes.clone();
    rev.reverse();
    assert_eq!(combine_wgs84_bounds(&rev, Union).unwrap(), fwd);
    let rot = vec![boxes[1], boxes[2], boxes[0]];
    assert_eq!(combine_wgs84_bounds(&rot, Union).unwrap(), fwd);

    // Unwrapped antimeridian bounds [170, 190] aligned onto [-180, -170] reference grid: 20 deg, not 370 deg.
    let ref_grid = GeoBox::from_bbox([-180.0, -5.0, -170.0, 5.0], CrsModel::WGS84, 10, 10).unwrap();
    let expanded =
        crate::polygon_stats::union_reference_grid(Some(ref_grid), [170.0, -5.0, 190.0, 5.0])
            .unwrap()
            .unwrap();
    let b = expanded.bounds();
    assert!(
        (b[2] - b[0] - 20.0).abs() < 1e-6,
        "expected 20 deg span, got {b:?}"
    );
}
