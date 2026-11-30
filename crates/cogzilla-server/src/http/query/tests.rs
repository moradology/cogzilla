    use super::*;

    #[test]
    fn shared_25_parameters_parse_consistently() {
        // Exercises every one of the 25 shared query parameters listed in #417.
        let qs = concat!(
            "algorithm=hillshade",
            "&algorithm_params=%7B%22azimuth%22%3A180%2C%22z_exaggeration%22%3A2.0%7D",
            "&asset_as_band=true",
            "&assets=red&assets=nir",
            "&bbox=-122.5,46.5,-121.5,47.5",
            "&c=1&c=2",
            "&categorical=true",
            "&colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D",
            "&colormap_name=viridis",
            "&coord_crs=epsg:3857",
            "&cover_scale=10",
            "&dst_crs=epsg:4326",
            "&expression=(b2-b1)/(b2%2Bb1)",
            "&f=png",
            "&format=webp",
            "&histogram_bins=16",
            "&histogram_range=0,100",
            "&max_size=512",
            "&maxzoom=14",
            "&minzoom=4",
            "&p=5&p=95",
            "&pixel_selection=median",
            "&tile_format=png",
            "&tilesize=512",
            "&use_epsg=true",
        );
        let pq = parse_query(Some(qs));
        assert!(pq.errors.is_empty(), "unexpected errors: {:?}", pq.errors);
        assert_eq!(pq.algorithm.as_deref(), Some("hillshade"));
        assert!(pq.algorithm_params.is_some());
        assert_eq!(pq.algorithm_error, None);
        assert!(pq.asset_as_band);
        assert_eq!(pq.assets, vec!["red", "nir"]);
        assert_eq!(pq.bbox_param, Some([-122.5, 46.5, -121.5, 47.5]));
        assert_eq!(pq.categories, vec![1.0, 2.0]);
        assert!(pq.categorical);
        assert_eq!(pq.colormap, ColormapName::from_str_opt("viridis").unwrap());
        // colormap_name wins over inline colormap JSON
        assert!(pq.custom_colormap_json.is_none());
        assert_eq!(pq.coord_crs_epsg, Some(3857));
        assert_eq!(pq.dst_crs.as_ref().map(|(_, e)| *e), Some(4326));
        assert_eq!(pq.expr_raw.as_deref(), Some("(b2-b1)/(b2+b1)"));
        assert_eq!(pq.format_param.as_deref(), Some("webp"));
        assert_eq!(pq.histogram_bins, Some(16));
        assert_eq!(pq.histogram_range, Some((0.0, 100.0)));
        assert_eq!(pq.max_size, 512);
        assert_eq!(pq.maxzoom, Some(14));
        assert_eq!(pq.minzoom, Some(4));
        assert_eq!(pq.percentiles, vec![5.0, 95.0]);
        assert_eq!(pq.pixel_selection, Selection::Median);
        assert_eq!(pq.tile_format.as_deref(), Some("png"));
        assert_eq!(pq.tile_size, 512);
        assert!(pq.use_epsg);
    }

    #[test]
    fn shared_primitives_match_expected_semantics() {
        for t in ["true", "TRUE", "1", "yes", "on", "t", "y"] {
            assert_eq!(parse_bool(t), Some(true), "{t}");
        }
        for f in ["false", "FALSE", "0", "no", "off", "f", "n"] {
            assert_eq!(parse_bool(f), Some(false), "{f}");
        }
        assert_eq!(parse_bool(" true "), None);
        assert_eq!(parse_bool(" 0 "), None);
        assert_eq!(parse_bool_encoded("%20true%20"), Some(true));
        assert_eq!(parse_bool_encoded("%200%20"), Some(false));
        assert_eq!(parse_bool("maybe"), None);

        assert!(parse_nodata_value("nan").unwrap().is_nan());
        assert_eq!(parse_nodata_value("inf"), Some(f32::INFINITY));
        assert_eq!(parse_nodata_value("-inf"), Some(f32::NEG_INFINITY));
        assert_eq!(parse_nodata_value("-9999"), Some(-9999.0));
        assert_eq!(parse_nodata_value("bad"), None);

        assert_eq!(
            parse_histogram_bins_spec("10", 1000, 1001, true),
            Ok(HistogramBinsSpec::Count(10))
        );
        assert_eq!(
            parse_histogram_bins_spec("0,50,100", 1000, 1001, true),
            Ok(HistogramBinsSpec::Edges(vec![0.0, 50.0, 100.0]))
        );
        assert!(parse_histogram_bins_spec("0,50,50", 1000, 1001, true).is_err());
        assert!(parse_histogram_bins_spec("0,50,50", 1000, 1001, false).is_ok());

        assert_eq!(parse_histogram_range_spec("0,100", false), Ok((0.0, 100.0)));
        assert!(parse_histogram_range_spec("5,5", false).is_err());
        assert_eq!(parse_histogram_range_spec("5,5", true), Ok((5.0, 5.0)));
        assert_eq!(parse_histogram_range_strict("0,100", true), Ok((0.0, 100.0)));
        assert!(parse_histogram_range_strict("[0,100]", true).is_err());
        assert!(parse_histogram_range_strict(" 0 , 100 ", true).is_err());

        assert!(looks_like_rfc3339_datetime("2024-06-15"));
        assert!(looks_like_rfc3339_datetime("2024-06-15T12:30:45Z"));
        assert!(looks_like_rfc3339_datetime("2024-06-15T12:30:45.123+02:00"));
        assert!(!looks_like_rfc3339_datetime("not-a-date"));
    }

    #[test]
    fn zarr_request_shares_common_parser_for_all_12_fields_and_parses_5_zarr_fields() {
        let qs = concat!(
            "url=https://example.com/era5.zarr",
            "&variable=temperature",
            "&group=surface",
            "&sel=time=2024-01-01",
            "&sel=level=500",
            "&bidx=2",
            "&decode_times=false",
            "&show_times=true",
            "&rescale=250,310",
            "&colormap_name=viridis",
            "&resampling=bilinear",
            "&nodata=-9999",
            "&unscale=true",
            "&return_mask=false",
            "&max_size=512",
            "&tilesize=512",
            "&format=webp",
            "&coord_crs=EPSG:3857",
        );
        let base = parse_query(Some(qs));
        let zarr = parse_zarr_request(qs);
        // All 12 common fields must match `parse_query` identically.
        assert_eq!(zarr.common.urls, base.urls);
        assert_eq!(zarr.common.bidx, vec![2]);
        assert_eq!(zarr.common.rescale, vec![RescaleSpec::Numeric(250.0, 310.0)]);
        assert_eq!(zarr.common.colormap, base.colormap);
        assert_eq!(zarr.common.resample, ResampleMode::Bilinear);
        assert_eq!(zarr.common.nodata, Some(-9999.0));
        assert!(zarr.common.unscale);
        assert!(!zarr.common.return_mask);
        assert_eq!(zarr.common.max_size, 512);
        assert_eq!(zarr.common.tile_size, 512);
        assert_eq!(zarr.common.format_param.as_deref(), Some("webp"));
        assert_eq!(zarr.common.coord_crs_epsg, Some(3857));
        // The 5 Zarr-specific fields.
        let FamilyParams::Zarr(zp) = zarr.family else {
            panic!("expected FamilyParams::Zarr");
        };
        assert_eq!(zp.variable.as_deref(), Some("temperature"));
        assert_eq!(zp.group.as_deref(), Some("surface"));
        assert_eq!(zp.sel, vec!["time=2024-01-01", "level=500"]);
        assert!(!zp.decode_times);
        assert!(zp.show_times);
    }

    #[test]
    fn zarr_request_preserves_error_inputs_precedence_and_u64_bidx() {
        // Out-of-range tilesize (0 / 9999) is preserved for 400 validation; non-numeric stays None.
        let FamilyParams::Zarr(z0) = parse_zarr_request("tilesize=0").family else { unreachable!() };
        assert_eq!(z0.tilesize, Some(0));
        let FamilyParams::Zarr(z9) = parse_zarr_request("tilesize=9999").family else { unreachable!() };
        assert_eq!(z9.tilesize, Some(9999));
        let FamilyParams::Zarr(zabc) = parse_zarr_request("tilesize=abc").family else { unreachable!() };
        assert_eq!(zabc.tilesize, None);

        // Unsupported coord_crs is preserved as raw EPSG code so handlers return 400 instead of 4326.
        let FamilyParams::Zarr(zcrs) = parse_zarr_request("coord_crs=EPSG:9999").family else { unreachable!() };
        assert_eq!(zcrs.coord_crs_raw_epsg, Some(9999));

        // resampling/reproject is strictly last-write-wins, including overriding back to nearest.
        let FamilyParams::Zarr(zr1) = parse_zarr_request("resampling=bilinear&reproject=cubic").family else { unreachable!() };
        assert_eq!(zr1.resample, ResampleMode::Cubic);
        let FamilyParams::Zarr(zr2) = parse_zarr_request("reproject=bilinear&resampling=nearest").family else { unreachable!() };
        assert_eq!(zr2.resample, ResampleMode::Nearest);

        // bidx supports > u16::MAX (e.g. hourly ERA5) and is last-wins; rescale is last-wins.
        let req = parse_zarr_request("bidx=1&bidx=70001&rescale=0,100&rescale=250,310");
        let FamilyParams::Zarr(zb) = req.family else { unreachable!() };
        assert_eq!(zb.bidx, Some(70_000));
        assert_eq!(req.common.rescale.last().copied(), Some(RescaleSpec::Numeric(250.0, 310.0)));

        // Auto / percentile rescale tokens parse cleanly into RescaleSpec::Percentile and validate bounds.
        let p_auto = parse_query(Some("rescale=auto"));
        assert!(p_auto.errors.is_empty());
        assert_eq!(p_auto.rescale, vec![RescaleSpec::Percentile(2.0, 98.0)]);

        let p_frac = parse_query(Some("rescale=p0.5,p99.5;p98,p2"));
        assert!(p_frac.errors.is_empty());
        assert_eq!(
            p_frac.rescale,
            vec![RescaleSpec::Percentile(0.5, 99.5), RescaleSpec::Percentile(98.0, 2.0)]
        );

        for bad_qs in ["rescale=p-1,p98", "rescale=p2,p101", "rescale=p2,100", "rescale=pNaN,p98"] {
            assert!(!parse_query(Some(bad_qs)).errors.is_empty(), "expected error for {bad_qs}");
        }
    }

    #[test]
    fn all_five_families_share_identical_common_parameters() {
        let qs = concat!(
            "url=https://example.com/a.tif",
            "&bidx=2",
            "&rescale=10,250",
            "&colormap_name=viridis",
            "&resampling=bilinear",
            "&reproject=cubic",
            "&nodata=-9999",
            "&unscale=true",
            "&return_mask=false",
            "&max_size=512",
            "&tilesize=512",
            "&format=webp",
            "&coord_crs=EPSG:3857",
            "&algorithm=hillshade",
            "&pixel_selection=median",
        );
        let families = [
            ("cog", parse_cog_request(qs)),
            ("stac", parse_stac_request(qs)),
            ("mosaicjson", parse_mosaic_request(qs)),
            ("searches", parse_searches_request(qs)),
            ("zarr", parse_zarr_request(qs)),
        ];
        assert!(matches!(families[0].1.family, FamilyParams::Cog));
        assert!(matches!(families[1].1.family, FamilyParams::Stac));
        assert!(matches!(families[2].1.family, FamilyParams::MosaicJson));
        assert!(matches!(families[3].1.family, FamilyParams::Searches));
        assert!(matches!(families[4].1.family, FamilyParams::Zarr(_)));

        let base = &families[0].1.common;
        for (name, req) in &families[1..] {
            let c = &req.common;
            assert_eq!(c.urls, base.urls, "{name}: urls");
            assert_eq!(c.bidx, base.bidx, "{name}: bidx");
            assert_eq!(c.rescale, base.rescale, "{name}: rescale");
            assert_eq!(c.colormap, base.colormap, "{name}: colormap");
            assert_eq!(c.resample, base.resample, "{name}: resample");
            assert_eq!(c.reproject, base.reproject, "{name}: reproject");
            assert_eq!(c.nodata, base.nodata, "{name}: nodata");
            assert_eq!(c.unscale, base.unscale, "{name}: unscale");
            assert_eq!(c.return_mask, base.return_mask, "{name}: return_mask");
            assert_eq!(c.max_size, base.max_size, "{name}: max_size");
            assert_eq!(c.tile_size, base.tile_size, "{name}: tile_size");
            assert_eq!(c.format_param, base.format_param, "{name}: format_param");
            assert_eq!(c.coord_crs_epsg, base.coord_crs_epsg, "{name}: coord_crs_epsg");
            assert_eq!(c.algorithm, base.algorithm, "{name}: algorithm");
            assert_eq!(c.pixel_selection, base.pixel_selection, "{name}: pixel_selection");
            assert_eq!(c.keys, base.keys, "{name}: keys");
            assert_eq!(c.errors, base.errors, "{name}: errors");
        }
    }

    #[test]
    fn cast_algorithm_params_accepts_output_dtype_and_dtype_alias() {
        let pq_tt = parse_query(Some("algorithm=cast&algorithm_params=%7B%22output_dtype%22%3A%22int16%22%7D"));
        assert_eq!(pq_tt.cast_dtype.as_deref(), Some("int16"));
        assert!(pq_tt.errors.is_empty());

        let pq_alias = parse_query(Some("algorithm=cast&algorithm_params=%7B%22dtype%22%3A%22UINT16%22%7D"));
        assert_eq!(pq_alias.cast_dtype.as_deref(), Some("uint16"));
        assert!(pq_alias.errors.is_empty());

        // TiTiler's canonical `output_dtype` takes precedence if both are present
        let pq_both = parse_query(Some(
            "algorithm=cast&algorithm_params=%7B%22output_dtype%22%3A%22int16%22%2C%22dtype%22%3A%22uint8%22%7D",
        ));
        assert_eq!(pq_both.cast_dtype.as_deref(), Some("int16"));
    }

    #[test]
    fn terrain_stencil_algorithms_share_consistent_buffer_crop() {
        for alg in ["hillshade", "slope", "aspect"] {
            let pq3 = parse_query(Some(&format!("algorithm={alg}&buffer=3")));
            assert_eq!(pq3.buffer, 0.0, "{alg} with buffer=3 should crop to 0.0 (256x256)");
            let pq6 = parse_query(Some(&format!("algorithm={alg}&buffer=6")));
            assert_eq!(pq6.buffer, 3.0, "{alg} with buffer=6 should crop default 3 to 3.0");
            let pq_zero_crop = parse_query(Some(&format!(
                "algorithm={alg}&buffer=3&algorithm_params=%7B%22buffer%22%3A0%7D"
            )));
            assert_eq!(
                pq_zero_crop.buffer, 3.0,
                "{alg} with algorithm_params.buffer=0 should preserve full buffer=3"
            );
        }
    }

    #[test]
    fn dual_and_multi_window_datetime_parsing_and_caps() {
        let pq = parse_query(Some(
            "datetime_a=2025-07-01/2025-08-01&datetime_b=2026-07-01/2026-08-01&pixel_selection=medoid&pixel_selection_a=first",
        ));
        assert!(pq.errors.is_empty(), "{:?}", pq.errors);
        assert!(pq.has_temporal_windows());
        let wins = pq.temporal_windows().unwrap();
        assert_eq!(wins.len(), 2);
        assert_eq!(wins[0].datetime, "2025-07-01/2025-08-01");
        assert_eq!(wins[0].pixel_selection, Some(Selection::First));
        assert_eq!(wins[1].datetime, "2026-07-01/2026-08-01");
        assert_eq!(wins[1].pixel_selection, None);

        // Single datetime= does NOT trigger multi-window mode (keeps /collections/{id} behavior).
        let single_dt = parse_query(Some("datetime=2025-07-01/2025-08-01"));
        assert!(!single_dt.has_temporal_windows());
        assert!(single_dt.temporal_windows().unwrap().is_empty());

        // Repeatable datetime= up to 4 windows works; 5th window fails with 400.
        let rep4 = parse_query(Some(
            "datetime=2022-01-01/2022-02-01&datetime=2023-01-01/2023-02-01&datetime=2024-01-01/2024-02-01&datetime=2025-01-01/2025-02-01",
        ));
        assert_eq!(rep4.temporal_windows().unwrap().len(), 4);
        let rep5 = parse_query(Some(
            "datetime=2022-01-01/2022-02-01&datetime=2023-01-01/2023-02-01&datetime=2024-01-01/2024-02-01&datetime=2025-01-01/2025-02-01&datetime=2026-01-01/2026-02-01",
        ));
        assert!(rep5.temporal_windows().is_err());

        // > 4 named windows or missing datetime_b or invalid datetime fails cleanly.
        assert!(!parse_query(Some("datetime_e=2025-01-01/2025-02-01")).errors.is_empty());
        assert!(!parse_query(Some("datetime_a=not-a-date")).errors.is_empty());
        assert!(parse_query(Some("datetime_a=2025-07-01/2025-08-01")).temporal_windows().is_err());
        assert!(parse_query(Some("datetime_a=2025-07-01/2025-08-01&datetime_c=2026-07-01/2026-08-01")).temporal_windows().is_err());
    }

    #[test]
    fn tiff_options_parsing_and_validation() {
        use cogzilla_kernel::geotiff::{GeoTiffCompression, GeoTiffPredictor, GeoTiffWriteOptions};

        let def = parse_query(Some("url=a.tif"));
        assert!(def.errors.is_empty());
        assert_eq!(def.geotiff_write_options(), GeoTiffWriteOptions::default());
        assert!(def.geotiff_write_options().is_uncompressed_strip());

        let zstd = parse_query(Some(
            "tiff_compression=ZSTD&tiff_predictor=floating_point&tiff_tiled=true&tiff_tile_size=512&tiff_overviews=true",
        ));
        assert!(zstd.errors.is_empty(), "{:?}", zstd.errors);
        let opts = zstd.geotiff_write_options();
        assert_eq!(opts.compression, GeoTiffCompression::Zstd);
        assert_eq!(opts.predictor, GeoTiffPredictor::FloatingPoint);
        assert_eq!(opts.tile_size, Some(512));
        assert!(opts.overviews);

        let tiled_only = parse_query(Some("tiff_compression=deflate&tiff_tiled=true"));
        assert!(tiled_only.errors.is_empty());
        assert_eq!(tiled_only.geotiff_write_options().tile_size, Some(256));
        assert_eq!(
            tiled_only.geotiff_write_options().compression,
            GeoTiffCompression::Deflate
        );

        let zlib_alias = parse_query(Some("tiff_compression=zlib&tiff_predictor=2"));
        assert!(zlib_alias.errors.is_empty());
        assert_eq!(
            zlib_alias.geotiff_write_options().compression,
            GeoTiffCompression::Deflate
        );
        assert_eq!(
            zlib_alias.geotiff_write_options().predictor,
            GeoTiffPredictor::Horizontal
        );

        for bad_qs in [
            "tiff_compression=lzw",
            "tiff_predictor=9",
            "tiff_tiled=maybe",
            "tiff_tile_size=100",
            "tiff_tile_size=8",
            "tiff_tile_size=8192",
            "tiff_overviews=nope",
        ] {
            let bad = parse_query(Some(bad_qs));
            assert!(
                bad.errors.iter().any(|e| e.starts_with("invalid tiff_")),
                "expected invalid tiff_* error for {bad_qs}, got {:?}",
                bad.errors
            );
        }
    }
