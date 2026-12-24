use cogzilla_tiler::Selection;

use super::types::{parse_histogram_range_spec, parse_nodata_value};
use super::*;

fn zarr_params(qs: &str) -> ZarrParams {
    let FamilyParams::Zarr(zp) = parse_zarr_request(qs).family else {
        panic!("expected FamilyParams::Zarr for {qs}");
    };
    *zp
}

#[test]
fn shared_25_parameters_parse_consistently() {
    // Exercises every one of the 25 shared query parameters listed in #417.
    let qs = concat!(
        "algorithm=hillshade&algorithm_params=%7B%22azimuth%22%3A180%2C%22z_exaggeration%22%3A2.0%7D",
        "&asset_as_band=true&assets=red&assets=nir&bbox=-122.5,46.5,-121.5,47.5&c=1&c=2&categorical=true",
        "&colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D&colormap_name=viridis&coord_crs=epsg:3857",
        "&cover_scale=10&dst_crs=epsg:4326&expression=(b2-b1)/(b2%2Bb1)&f=png&format=webp",
        "&histogram_bins=0,1,2&histogram_bins=16&histogram_range=0,100&max_size=512&maxzoom=14&minzoom=4&p=5&p=95",
        "&pixel_selection=median&tile_format=png&tilesize=512&use_epsg=true",
    );
    let pq = parse_query(Some(qs));
    assert!(pq.errors.is_empty(), "unexpected errors: {:?}", pq.errors);
    assert_eq!(pq.algorithm.as_deref(), Some("hillshade"));
    assert!(pq.algorithm_params.is_some() && pq.algorithm_error.is_none());
    assert!(pq.asset_as_band && pq.categorical && pq.use_epsg);
    assert_eq!(pq.assets, vec!["red", "nir"]);
    assert_eq!(pq.bbox_param, Some([-122.5, 46.5, -121.5, 47.5]));
    assert_eq!(pq.categories, vec![1.0, 2.0]);
    assert_eq!(pq.colormap, "viridis".parse::<ColormapName>().unwrap());
    assert!(pq.custom_colormap_json.is_none()); // colormap_name wins over inline colormap JSON
    assert_eq!(pq.coord_crs_epsg, Some(3857));
    assert_eq!(pq.dst_crs.as_ref().map(|(_, e)| *e), Some(4326));
    assert_eq!(pq.expr_raw.as_deref(), Some("(b2-b1)/(b2+b1)"));
    assert_eq!(pq.format_param.as_deref(), Some("webp"));
    assert_eq!(
        (pq.histogram_bins, pq.histogram_range),
        (
            Some(HistogramBinsSpec::Count(
                cogzilla_tiler::HistogramBins::new(16).unwrap()
            )),
            Some((0.0, 100.0))
        )
    );
    assert_eq!(
        (pq.max_size.to_raw(), pq.minzoom, pq.maxzoom, pq.tile_size),
        (512, Some(4), Some(14), 512)
    );
    assert_eq!(pq.percentiles, vec![5.0, 95.0]);
    assert_eq!(pq.pixel_selection, Selection::Median);
    assert_eq!(pq.tile_format.as_deref(), Some("png"));
}

#[test]
fn shared_primitives_match_expected_semantics() {
    for t in ["true", "TRUE", "1", "yes", "on", "t", "y"] {
        assert_eq!(parse_bool(t), Some(true), "{t}");
    }
    for f in ["false", "FALSE", "0", "no", "off", "f", "n"] {
        assert_eq!(parse_bool(f), Some(false), "{f}");
    }
    for bad in [" true ", " 0 ", "maybe"] {
        assert_eq!(parse_bool(bad), None, "{bad}");
    }
    assert_eq!(
        (
            parse_bool_encoded("%20true%20"),
            parse_bool_encoded("%200%20")
        ),
        (Some(true), Some(false))
    );

    assert!(parse_nodata_value("nan").unwrap().is_nan());
    for (raw, want) in [
        ("inf", Some(f64::INFINITY)),
        ("-inf", Some(f64::NEG_INFINITY)),
        ("-9999", Some(-9999.0)),
        ("4294967295", Some(4294967295.0)),
        ("16777217", Some(16777217.0)),
        ("bad", None),
    ] {
        assert_eq!(parse_nodata_value(raw), want, "{raw}");
    }

    assert_eq!(
        parse_histogram_bins_spec("10", 1000, 1001, true),
        Ok(HistogramBinsSpec::Count(
            cogzilla_tiler::HistogramBins::new(10).unwrap()
        ))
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
    assert_eq!(
        parse_histogram_range_strict("0,100", true),
        Ok((0.0, 100.0))
    );
    assert!(parse_histogram_range_strict("[0,100]", true).is_err());
    assert!(parse_histogram_range_strict(" 0 , 100 ", true).is_err());

    for (s, ok) in [
        ("2024-06-15", true),
        ("2024-06-15T12:30:45Z", true),
        ("2024-06-15T12:30:45.123+02:00", true),
        ("not-a-date", false),
    ] {
        assert_eq!(looks_like_rfc3339_datetime(s), ok, "{s}");
    }
}

#[test]
fn zarr_request_shares_common_parser_for_all_12_fields_and_parses_5_zarr_fields() {
    let qs = concat!(
        "url=https://example.com/era5.zarr&variable=temperature&group=surface",
        "&sel=time=2024-01-01&sel=level=500&bidx=2&decode_times=false&show_times=true",
        "&rescale=250,310&colormap_name=viridis&resampling=bilinear&nodata=-9999",
        "&unscale=true&return_mask=false&max_size=512&tilesize=512&format=webp&coord_crs=EPSG:3857",
    );
    let base = parse_query(Some(qs));
    let zarr = parse_zarr_request(qs);
    let c = &zarr.common;
    assert_eq!(c.urls, base.urls);
    assert_eq!(c.bidx, vec![2]);
    assert_eq!(c.rescale, vec![RescaleSpec::Numeric(250.0, 310.0)]);
    assert_eq!(
        (c.colormap, c.resample, c.nodata),
        (base.colormap, ResampleMode::Bilinear, Some(-9999.0))
    );
    assert!(c.unscale && !c.return_mask);
    assert_eq!(
        (c.image_max_size(), c.tile_size, c.coord_crs_epsg),
        (512, 512, Some(3857))
    );
    assert_eq!(c.format_param.as_deref(), Some("webp"));
    let FamilyParams::Zarr(zp) = zarr.family else {
        panic!("expected FamilyParams::Zarr")
    };
    assert_eq!(
        (zp.variable.as_deref(), zp.group.as_deref()),
        (Some("temperature"), Some("surface"))
    );
    assert_eq!(c.zarr_sel, vec!["time=2024-01-01", "level=500"]);
    assert!(!zp.decode_times && zp.show_times);
}

#[test]
fn zarr_request_preserves_error_inputs_precedence_and_u64_bidx() {
    for qs in ["tilesize=0", "tilesize=9999", "tilesize=abc"] {
        let req = parse_zarr_request(qs);
        assert!(
            req.common
                .errors
                .iter()
                .any(|e| e.is_invalid_param("tilesize")),
            "expected invalid tilesize error for {qs}, got {:?}",
            req.common.errors
        );
    }
    assert_eq!(
        zarr_params("coord_crs=EPSG:9999").coord_crs_raw_epsg,
        Some(9999)
    );
    assert_eq!(zarr_params("dst_crs=32610").dst_crs_raw_epsg, Some(32610));
    for qs in [
        "resampling=bilinear&reproject=cubic",
        "reproject=cubic&resample=bilinear",
    ] {
        let zp = zarr_params(qs);
        assert_eq!(
            (zp.resample, zp.reproject),
            (ResampleMode::Bilinear, ResampleMode::Cubic),
            "{qs}"
        );
    }

    // bidx supports > u16::MAX (e.g. hourly ERA5), float-formatted integers, and preserves wire order; rescale is last-wins.
    let req = parse_zarr_request("bidx=1&bidx=70001&rescale=0,100&rescale=250,310");
    let FamilyParams::Zarr(zb) = req.family else {
        unreachable!()
    };
    assert_eq!(zb.bidx, vec![1, 70_001]);
    assert_eq!(zarr_params("bidx=2.0").bidx, vec![2]);
    assert_eq!(
        req.common.rescale.last().copied(),
        Some(RescaleSpec::Numeric(250.0, 310.0))
    );

    // Auto / percentile rescale tokens parse cleanly into RescaleSpec::Percentile and validate bounds.
    let p_auto = parse_query(Some("rescale=auto"));
    assert!(p_auto.errors.is_empty() && p_auto.rescale == vec![RescaleSpec::Percentile(2.0, 98.0)]);
    let p_frac = parse_query(Some("rescale=p0.5,p99.5;p98,p2"));
    assert!(p_frac.errors.is_empty());
    assert_eq!(
        p_frac.rescale,
        vec![
            RescaleSpec::Percentile(0.5, 99.5),
            RescaleSpec::Percentile(98.0, 2.0)
        ]
    );
    for bad_qs in [
        "rescale=p-1,p98",
        "rescale=p2,p101",
        "rescale=p2,100",
        "rescale=pNaN,p98",
    ] {
        assert!(
            !parse_query(Some(bad_qs)).errors.is_empty(),
            "expected error for {bad_qs}"
        );
    }
}

#[test]
fn all_five_families_share_identical_common_parameters() {
    let qs = concat!(
        "url=https://example.com/a.tif&bidx=2&rescale=10,250&colormap_name=viridis",
        "&resampling=bilinear&reproject=cubic&nodata=-9999&unscale=true&return_mask=false",
        "&max_size=512&tilesize=512&format=webp&coord_crs=EPSG:3857&algorithm=hillshade&pixel_selection=median",
    );
    let families = [
        ("cog", parse_simple_family(qs, FamilyParams::Cog, false)),
        ("stac", parse_simple_family(qs, FamilyParams::Stac, false)),
        (
            "mosaicjson",
            parse_simple_family(qs, FamilyParams::MosaicJson, false),
        ),
        ("searches", parse_searches_request(qs)),
        ("zarr", parse_zarr_request(qs)),
    ];
    assert!(matches!(families[0].1.family, FamilyParams::Cog));
    assert!(matches!(families[1].1.family, FamilyParams::Stac));
    assert!(matches!(families[2].1.family, FamilyParams::MosaicJson));
    assert!(matches!(families[3].1.family, FamilyParams::Searches));
    assert!(matches!(families[4].1.family, FamilyParams::Zarr(_)));

    let b = &families[0].1.common;
    for (name, req) in &families[1..] {
        let c = &req.common;
        assert_eq!(
            (&c.urls, &c.bidx, &c.rescale, c.colormap),
            (&b.urls, &b.bidx, &b.rescale, b.colormap),
            "{name}"
        );
        assert_eq!(
            (c.resample, c.reproject, c.nodata, c.unscale, c.return_mask),
            (b.resample, b.reproject, b.nodata, b.unscale, b.return_mask),
            "{name}"
        );
        assert_eq!(
            (
                c.image_max_size(),
                c.tile_size,
                &c.format_param,
                c.coord_crs_epsg
            ),
            (
                b.image_max_size(),
                b.tile_size,
                &b.format_param,
                b.coord_crs_epsg
            ),
            "{name}"
        );
        assert_eq!(
            (&c.algorithm, c.pixel_selection, &c.keys, &c.errors),
            (&b.algorithm, b.pixel_selection, &b.keys, &b.errors),
            "{name}"
        );
    }
}

#[test]
fn cast_algorithm_params_accepts_output_dtype_and_dtype_alias() {
    for (qs, want) in [
        (
            "algorithm=cast&algorithm_params=%7B%22output_dtype%22%3A%22int16%22%7D",
            "int16",
        ),
        (
            "algorithm=cast&algorithm_params=%7B%22dtype%22%3A%22UINT16%22%7D",
            "uint16",
        ),
        (
            "algorithm=cast&algorithm_params=%7B%22output_dtype%22%3A%22int16%22%2C%22dtype%22%3A%22uint8%22%7D",
            "int16",
        ),
    ] {
        let pq = parse_query(Some(qs));
        assert!(pq.errors.is_empty(), "{qs}: {:?}", pq.errors);
        assert_eq!(pq.cast_dtype.as_deref(), Some(want), "{qs}");
    }
}

#[test]
fn terrain_stencil_algorithms_share_consistent_buffer_crop() {
    for alg in ["hillshade", "slope", "aspect"] {
        assert_eq!(
            parse_query(Some(&format!("algorithm={alg}&buffer=3"))).buffer,
            0.0,
            "{alg} buf=3"
        );
        assert_eq!(
            parse_query(Some(&format!("algorithm={alg}&buffer=6"))).buffer,
            3.0,
            "{alg} buf=6"
        );
        assert_eq!(
            parse_query(Some(&format!(
                "algorithm={alg}&buffer=3&algorithm_params=%7B%22buffer%22%3A0%7D"
            )))
            .buffer,
            3.0,
            "{alg} algorithm_params.buffer=0"
        );
    }
}

#[test]
fn dual_and_multi_window_datetime_parsing_and_caps() {
    let pq = parse_query(Some(
        "datetime_a=2025-07-01/2025-08-01&datetime_b=2026-07-01/2026-08-01&pixel_selection=medoid&pixel_selection_a=first",
    ));
    assert!(pq.errors.is_empty() && pq.has_temporal_windows());
    let wins = pq.temporal_windows().unwrap();
    assert_eq!(wins.len(), 2);
    assert_eq!(
        (wins[0].datetime.as_str(), wins[0].pixel_selection),
        ("2025-07-01/2025-08-01", Some(Selection::First))
    );
    assert_eq!(
        (wins[1].datetime.as_str(), wins[1].pixel_selection),
        ("2026-07-01/2026-08-01", None)
    );

    // Single datetime= does NOT trigger multi-window mode.
    let single_dt = parse_query(Some("datetime=2025-07-01/2025-08-01"));
    assert!(!single_dt.has_temporal_windows() && single_dt.temporal_windows().unwrap().is_empty());

    // Repeatable datetime= up to 4 windows works; 5th window fails with 400.
    let d4 = "datetime=2022-01-01/2022-02-01&datetime=2023-01-01/2023-02-01&datetime=2024-01-01/2024-02-01&datetime=2025-01-01/2025-02-01";
    assert_eq!(parse_query(Some(d4)).temporal_windows().unwrap().len(), 4);
    assert!(
        parse_query(Some(&format!("{d4}&datetime=2026-01-01/2026-02-01")))
            .temporal_windows()
            .is_err()
    );

    // > 4 named windows, invalid datetime, or missing datetime_b fail cleanly.
    assert!(
        !parse_query(Some("datetime_e=2025-01-01/2025-02-01"))
            .errors
            .is_empty()
    );
    assert!(!parse_query(Some("datetime_a=not-a-date")).errors.is_empty());
    assert!(
        parse_query(Some("datetime_a=2025-07-01/2025-08-01"))
            .temporal_windows()
            .is_err()
    );
    assert!(
        parse_query(Some(
            "datetime_a=2025-07-01/2025-08-01&datetime_c=2026-07-01/2026-08-01"
        ))
        .temporal_windows()
        .is_err()
    );
}

#[test]
fn tiff_options_parsing_and_validation() {
    use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
    use cogzilla_tiff::{Compression, Predictor};

    let def = parse_query(Some("url=a.tif"));
    assert!(
        def.errors.is_empty()
            && def.geotiff_write_options() == GeoTiffWriteOptions::default()
            && def.geotiff_write_options().is_uncompressed_strip()
    );

    let zstd = parse_query(Some(
        "tiff_compression=ZSTD&tiff_predictor=floating_point&tiff_tiled=true&tiff_tile_size=512&tiff_overviews=true",
    ));
    assert!(zstd.errors.is_empty(), "{:?}", zstd.errors);
    let o = zstd.geotiff_write_options();
    assert_eq!(
        (o.compression, o.predictor, o.tile_size, o.overviews),
        (
            Compression::Zstd,
            Some(Predictor::FloatingPoint),
            Some(512),
            true
        )
    );

    let tiled = parse_query(Some("tiff_compression=deflate&tiff_tiled=true"));
    assert!(tiled.errors.is_empty());
    assert_eq!(
        (
            tiled.geotiff_write_options().compression,
            tiled.geotiff_write_options().tile_size
        ),
        (Compression::Deflate, Some(256))
    );

    let zlib = parse_query(Some("tiff_compression=zlib&tiff_predictor=2"));
    assert!(zlib.errors.is_empty());
    assert_eq!(
        (
            zlib.geotiff_write_options().compression,
            zlib.geotiff_write_options().predictor
        ),
        (Compression::Deflate, Some(Predictor::HorizontalInt))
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
            bad.errors
                .iter()
                .any(|e| e.is_invalid_value()
                    && e.param_name().is_some_and(|p| p.starts_with("tiff_"))),
            "expected invalid tiff_* error for {bad_qs}, got {:?}",
            bad.errors
        );
    }
}

#[test]
fn scale_param_respects_max_tilesize() {
    use super::parse_ext::checked_scale_tilesize;

    assert_eq!(checked_scale_tilesize(1, 512).unwrap(), 256);
    assert_eq!(checked_scale_tilesize(2, 512).unwrap(), 512);
    assert!(
        checked_scale_tilesize(3, 512)
            .unwrap_err()
            .to_string()
            .contains("exceeding maximum 512")
    );
    assert!(
        checked_scale_tilesize(4, 512)
            .unwrap_err()
            .to_string()
            .contains("exceeding maximum 512")
    );
    assert!(checked_scale_tilesize(0, 2048).is_err());
    assert!(checked_scale_tilesize(5, 2048).is_err());
}

#[test]
fn zarr_single_pass_preserves_bare_keys_plus_sel_scale_and_crs() {
    // Bare keys have an empty value for both the common and Zarr parsers.
    // Literal '+' in assets is preserved via per-key decoding.
    let req =
        parse_zarr_request("variable&group&assets=a+b&sel=time=2024-01-01,level=500&sel=band=1,2");
    let FamilyParams::Zarr(zp) = req.family else {
        unreachable!()
    };
    assert_eq!(zp.variable.as_deref(), Some(""));
    assert_eq!(zp.group.as_deref(), Some(""));
    assert_eq!(
        req.common.keys,
        vec!["variable", "group", "assets", "sel", "sel"]
    );
    assert_eq!(req.common.assets, vec!["a+b"]);
    assert_eq!(
        req.common.zarr_sel,
        vec!["time=2024-01-01", "level=500", "band=1,2"]
    );

    // Scale vs tilesize precedence: last valid setting wins.
    let s2 = parse_zarr_request("scale=2");
    assert!(s2.common.has_explicit_tile_size());
    assert_eq!(s2.common.tile_size, 512);

    let s2_then_ts = parse_zarr_request("scale=2&tilesize=128");
    assert_eq!(s2_then_ts.common.tile_size, 128);

    let ts_then_s2 = parse_zarr_request("tilesize=128&scale=2");
    assert_eq!(ts_then_s2.common.tile_size, 512);

    // Numeric EPSG fallback for both coord_crs and dst_crs.
    let crs_req = parse_zarr_request("coord_crs=EPSG:32610&dst_crs=4326");
    let FamilyParams::Zarr(zc) = crs_req.family else {
        unreachable!()
    };
    assert_eq!(zc.coord_crs_raw_epsg, Some(32610));
    assert_eq!(zc.dst_crs_raw_epsg, Some(4326));
}

#[tokio::test]
async fn invalid_algorithm_params_422_matches_fastapi_json_shape() {
    use http_body_util::BodyExt;
    let resp = invalid_algorithm_params_422("{bad-json");
    assert_eq!(resp.status(), hyper::StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        resp.headers()
            .get(hyper::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/json"),
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        val,
        serde_json::json!({
            "detail": [{
                "type": "value_error",
                "loc": ["query", "algorithm_params"],
                "msg": "Value error, invalid JSON content",
                "input": "{bad-json",
            }]
        })
    );
}

#[test]
fn query_dialect_enforces_standard_vs_strict_titiler_rules() {
    use super::parse::parse_query_with_dialect;

    // Case-sensitive colormap_name under StrictTiTilerPgStac vs case-insensitive under StandardCogzilla.
    let std_cm = parse_query_with_dialect(
        Some("colormap_name=VIRIDIS"),
        QueryDialect::StandardCogzilla,
    );
    assert!(std_cm.errors.is_empty());
    assert_eq!(std_cm.colormap, ColormapName::Viridis);

    let strict_cm_bad = parse_query_with_dialect(
        Some("colormap_name=VIRIDIS"),
        QueryDialect::StrictTiTilerPgStac,
    );
    assert!(!strict_cm_bad.colormap_name_set);
    // Strict-only uppercase rejection does not pollute common errors so point/info routes and
    // duplicate last-value-wins queries keep exact titiler-pgstac semantics.
    assert!(strict_cm_bad.errors.is_empty());
    assert_eq!(
        QueryDialect::StrictTiTilerPgStac.parse_colormap_name("VIRIDIS"),
        None
    );

    let strict_cm_ok = parse_query_with_dialect(
        Some("colormap_name=viridis"),
        QueryDialect::StrictTiTilerPgStac,
    );
    assert!(strict_cm_ok.errors.is_empty());
    assert_eq!(strict_cm_ok.colormap, ColormapName::Viridis);

    // Resampling/reproject allowlists: cubicspline, gauss-on-reproject, and max-on-resampling.
    let std_rs = parse_query_with_dialect(
        Some("resampling=cubicspline&reproject=gauss"),
        QueryDialect::StandardCogzilla,
    );
    assert!(std_rs.errors.is_empty());
    assert_eq!(std_rs.resample, ResampleMode::CubicSpline);
    assert_eq!(std_rs.reproject, ResampleMode::Gauss);

    for (param, value) in [
        ("resampling", "cubicspline"),
        ("reproject", "gauss"),
        ("resampling", "max"),
    ] {
        assert_eq!(
            QueryDialect::StrictTiTilerPgStac.parse_resample(param, value),
            None,
            "expected strict dialect to reject {param}={value}"
        );
        let strict = parse_query_with_dialect(
            Some(&format!("{param}={value}")),
            QueryDialect::StrictTiTilerPgStac,
        );
        assert_eq!(strict.resample, ResampleMode::Nearest);
        assert_eq!(strict.reproject, ResampleMode::Nearest);
        assert!(strict.errors.is_empty());
    }

    let strict_rs_ok = parse_query_with_dialect(
        Some("resampling=gauss&reproject=max"),
        QueryDialect::StrictTiTilerPgStac,
    );
    assert!(strict_rs_ok.errors.is_empty());
    assert_eq!(strict_rs_ok.resample, ResampleMode::Gauss);
    assert_eq!(strict_rs_ok.reproject, ResampleMode::Max);

    #[cfg(feature = "pgstac")]
    {
        use super::dialect::is_valid_strict_rescale;
        for ok in ["0,255", "0_1,100.5", "[0, 255]", "[[0, 1], [2, 3]]"] {
            assert!(
                is_valid_strict_rescale(ok),
                "expected valid strict rescale: {ok}"
            );
        }
        for bad in ["auto", "p2,p98", "0,1,2", "[]", "[1]"] {
            assert!(
                !is_valid_strict_rescale(bad),
                "expected invalid strict rescale: {bad}"
            );
        }
    }
}

#[test]
fn pmtiles_single_pass_parses_encoding_zoom_and_error_recovery() {
    let req = parse_pmtiles_request("encoding=bogus&terrain_encoding=terrarium&z=12&bidx=1");
    let FamilyParams::PmTiles(pp) = req.family else {
        unreachable!()
    };
    assert_eq!(
        pp.terrain_encoding,
        Some(Ok(cogzilla_tiler::pmtiles::TerrainEncoding::Terrarium))
    );
    assert_eq!(pp.z, Some(Ok(12)));
    assert_eq!(req.common.bidx, vec![1]);

    let bad = parse_pmtiles_request("z=2&z=notzoom&terrain_encoding=terrarium&encoding=bogus");
    let FamilyParams::PmTiles(pp_bad) = bad.family else {
        unreachable!()
    };
    assert!(matches!(&pp_bad.z, Some(Err(e)) if e.contains("invalid zoom parameter")));
    assert!(matches!(&pp_bad.terrain_encoding, Some(Err(e)) if e.contains("unsupported encoding")));

    let bare = parse_pmtiles_request("z");
    let FamilyParams::PmTiles(pp_bare) = bare.family else {
        unreachable!()
    };
    assert!(matches!(pp_bare.z, Some(Err(e)) if e.contains("invalid zoom parameter")));
}

#[cfg(feature = "pgstac")]
#[test]
fn pgstac_single_pass_normalizes_numbers_and_captures_pairs() {
    let req = parse_family_request(
        "/searches/abc/tiles/WebMercatorQuad/0/0/0.png",
        &["searches"],
        "tilesize=256.0&padding=100&width=0&buffer=1_0.5&bare&assets=red",
    );
    assert_eq!(req.dialect, QueryDialect::StrictTiTilerPgStac);
    let norm = req
        .normalized_query
        .as_deref()
        .expect("expected normalized query");
    assert_eq!(norm, "tilesize=256&padding=64&buffer=10.5&bare&assets=red");
    assert_eq!(req.common.tile_size, 256);
    assert_eq!(req.common.buffer, 10.5);
    assert_eq!(req.common.width, None);
    assert_eq!(req.common.assets, vec!["red"]);
    assert!(req.pairs.iter().any(|(k, v)| k == "bare" && v.is_empty()));
    assert!(!req.pairs.iter().any(|(k, _)| k == "width"));

    // `/searches` without trailing slash does not rewrite numbers, but still captures pairs.
    let list_req = parse_family_request("/searches", &["searches"], "limit=10&width=0");
    assert_eq!(list_req.dialect, QueryDialect::StrictTiTilerPgStac);
    assert!(list_req.normalized_query.is_none());
    assert!(list_req.pairs.iter().any(|(k, v)| k == "width" && v == "0"));

    // Exact-string normalization with encoded key, empty segments, dropped zero dim, bare key,
    // and encoded `&` delimiter inside a value.
    let exact = parse_family_request(
        "/collections/demo/tiles/WebMercatorQuad/0/0/0.png",
        &["collections"],
        "w%69dth=0&&bare&x=a%26b&padding=100&",
    );
    assert_eq!(
        exact.normalized_query.as_deref(),
        Some("&bare&x=a%26b&padding=64&")
    );
    assert_eq!(
        exact.pairs,
        vec![
            ("bare".to_string(), String::new()),
            ("x".to_string(), "a&b".to_string()),
            ("padding".to_string(), "64".to_string()),
        ]
    );
}

#[test]
fn tile_buffer_conformance_by_route_and_format() {
    use cogzilla_tiler::{HalfPixels, TileBuffer};

    for (query, units) in [
        ("", Some(0u16)),
        ("buffer=0.5", Some(1)),
        ("buffer=1", Some(2)),
        ("buffer=256", Some(512)),
        ("buffer=0", None),
        ("buffer=-0.5", None),
        ("buffer=0.25", None),
        ("buffer=0.500000001", None),
        ("buffer=256.5", None),
        ("buffer=NaN", None),
        ("buffer=inf", None),
        ("buffer=-inf", None),
        ("buffer=", None),
        ("buffer=xyz", None),
    ] {
        for family in ["cog", "stac", "zarr", "searches", "pmtiles"] {
            let path = format!("/{family}/tiles/WebMercatorQuad/0/0/0.png");
            let segs: Vec<_> = path[1..].split('/').collect();
            let req = parse_family_request(&path, &segs, query);
            assert_eq!(
                req.common.errors.is_empty(),
                units.is_some(),
                "{family} {query}"
            );
            #[cfg(feature = "pgstac")]
            if family == "searches" {
                assert_eq!(
                    crate::pgstac_http::query_params::tile_bounds_error(&req.pairs).is_none(),
                    units.is_some(),
                    "{query}"
                );
            }
            if let Some(n) = units {
                assert_eq!(req.common.buffer, f32::from(n) / 2.0);
                assert_eq!(
                    req.common.tile_buffer,
                    if query.is_empty() {
                        TileBuffer::Default
                    } else {
                        TileBuffer::Explicit(HalfPixels::from_f64(f64::from(n) / 2.0).unwrap())
                    }
                );
            }
        }
    }
    for family in ["cog", "stac", "zarr"] {
        for ext in ["mvt", "pbf"] {
            let path = format!("/{family}/tiles/WebMercatorQuad/0/0/0.{ext}");
            let segs: Vec<_> = path[1..].split('/').collect();
            let q = parse_family_request(&path, &segs, "buffer=0").common;
            assert!(q.errors.is_empty());
            assert_eq!(q.tile_buffer, TileBuffer::Explicit(HalfPixels::default()));
            assert!(
                !parse_family_request(&path, &segs, "buffer=0.25")
                    .common
                    .errors
                    .is_empty()
            );
        }
    }
    // Registered dataset tile aliases must honor vector-tile buffer=0 (#3355).
    for path in [
        "/tiles/dem/0/0/0.pbf",
        "/tiles/dem/0/0/0.mvt",
        "/datasets/dem/tiles/0/0/0.pbf",
        "/datasets/dem/tiles/WebMercatorQuad/0/0/0.pbf",
    ] {
        let segs: Vec<_> = path[1..].split('/').collect();
        let q = parse_family_request(path, &segs, "algorithm=contours&buffer=0").common;
        assert!(
            q.errors.is_empty(),
            "{path} with buffer=0 must be accepted: {:?}",
            q.errors
        );
        assert_eq!(q.tile_buffer, TileBuffer::Explicit(HalfPixels::default()));
    }
}

#[test]
fn statistics_request_conformance() {
    for (query, raw) in [
        ("", Some(1024)),
        ("max_size=0", Some(0)),
        ("max_size=1", Some(1)),
        ("max_size=1024", Some(1024)),
        ("max_size=4294967295", Some(u32::MAX)),
        ("max_size=-1", None),
        ("max_size=bad", None),
        ("max_size=1.5", None),
    ] {
        for req in [
            parse_query(Some(query)),
            parse_zarr_request(query).common,
            parse_searches_request(query).common,
        ] {
            assert_eq!(
                req.errors.is_empty().then(|| req.max_size.to_raw()),
                raw,
                "{query}"
            );
        }
        #[cfg(feature = "pgstac")]
        {
            let pairs = parse_searches_request(query).pairs;
            let parsed = crate::pgstac_http::query_params::parse_part_size_from_query(&pairs);
            assert_eq!(parsed.is_ok(), raw.is_some(), "{query}");
            if let Ok(cogzilla_tiler::pgstac_ops::PartSize::Query { max_size: size, .. }) = parsed {
                assert_eq!(size, raw.filter(|&n| n != 0 && !query.is_empty()));
            }
        }
    }
    for (query, valid) in [
        ("", true),
        ("bidx=1,2", true),
        ("bidx=65535", true),
        ("bidx=0", false),
        ("bidx=", false),
        ("bidx=1,0", false),
        ("bidx=-1", false),
        ("histogram_bins=0", false),
        ("histogram_bins=1", true),
        ("histogram_bins=1000", true),
        ("histogram_bins=0,2,4", true),
        ("histogram_bins=-1", false),
    ] {
        let pg = parse_searches_request(query);
        for req in [
            parse_query(Some(query)),
            parse_zarr_request(query).common,
            pg.common,
        ] {
            assert_eq!(req.errors.is_empty(), valid, "{query}");
        }
        #[cfg(feature = "pgstac")]
        if query.starts_with("bidx=") {
            assert_eq!(
                crate::pgstac_http::query_params::parse_assets_raw(&pg.pairs).is_ok(),
                valid,
                "{query}"
            );
        }
    }
}

#[test]
fn terrain_parameters_reach_dem_resolution_in_either_query_order() {
    use cogzilla_tiler::{
        AlgorithmId, DemAlgorithm, TerrainRgbSpec, algorithms::resolve_dem_algorithm,
    };
    for query in [
        r#"algorithm=terrainrgb&algorithm_params={"baseval":-5,"interval":0.5,"nodata_height":2}"#,
        r#"algorithm_params={"baseval":-5,"interval":0.5,"nodata_height":2}&algorithm=mapbox"#,
    ] {
        for q in [
            parse_query(Some(query)),
            parse_zarr_request(query).common,
            parse_searches_request(query).common,
        ] {
            assert!(q.algorithm_error.is_none());
            let dem = crate::http::band_request::to_style_inputs(&q).dem_params;
            assert_eq!(
                resolve_dem_algorithm(AlgorithmId::TerrainRgb, &dem),
                Some(DemAlgorithm::TerrainRgbCustom {
                    spec: TerrainRgbSpec::new(-5.0, 0.5).unwrap(),
                    nodata_height: Some(2.0)
                })
            );
        }
    }
    for params in [
        r#"{"interval":0}"#,
        r#"{"interval":-1}"#,
        r#"{"baseval":"NaN"}"#,
        r#"{"interval":"inf"}"#,
    ] {
        let q = parse_query(Some(&format!(
            "algorithm=terrainrgb&algorithm_params={params}"
        )));
        assert!(q.algorithm_error.is_some(), "{params}");
    }
}

#[test]
fn shaded_relief_bounds_share_contour_precedence() {
    for (params, expected) in [
        ("minz=100&maxz=500", (100., 500.)),
        (
            r#"minz=1&algorithm_params={"minz":100,"maxz":500}&maxz=600"#,
            (100., 600.),
        ),
        (
            r#"minz=1&maxz=2&algorithm_params={"minz":100,"maxz":500}"#,
            (100., 500.),
        ),
    ] {
        let q = parse_query(Some(&format!("algorithm=shaded_relief&{params}")));
        assert!(q.errors.is_empty(), "{:?}", q.errors);
        assert_eq!((q.minz_opt.unwrap(), q.maxz_opt.unwrap()), expected);
        assert_eq!((q.contour_minz, q.contour_maxz), expected);
    }
}

#[test]
fn shared_numbers_decode_exactly_once_and_validate_after_narrowing() {
    let q = parse_query(Some(
        "buffer=%31&max_size=%32%35%36&padding=%30&minzoom=%32&maxzoom=%37&width=%33&height=%34&scan_limit=%35&tiff_tile_size=%31%36&azimuth=%39%30&radius=%36&ambient_svf=%30%2E%35",
    ));
    assert!(q.errors.is_empty(), "{:?}", q.errors);
    assert_eq!(
        (q.buffer, q.image_max_size(), q.minzoom, q.maxzoom),
        (1., 256, Some(2), Some(7))
    );
    assert_eq!(
        (q.width, q.height, q.scan_limit, q.tiff_tile_size),
        (Some(3), Some(4), Some(5), Some(16))
    );
    assert_eq!((q.azimuth, q.radius, q.ambient_svf), (90., Some(6), 0.5));
    assert!(!parse_query(Some("width=%2531")).errors.is_empty());
    for value in ["1e-50", "1e50", "-1", "0"] {
        for param in [
            format!("increment={value}"),
            format!(r#"algorithm_params={{"increment":{value}}}"#),
        ] {
            assert!(!parse_query(Some(&param)).errors.is_empty(), "{param}");
            assert!(
                !parse_zarr_request(&param).common.errors.is_empty(),
                "{param}"
            );
        }
    }
    let q = parse_query(Some("increment=1e-40"));
    assert!(q.errors.is_empty() && q.contour_increment > 0.);
    let zp = zarr_params("decode_times=%30&show_times=%31");
    assert!(!zp.decode_times && zp.show_times);
    assert_eq!(
        parse_zarr_request("decode_times=nope&show_times=garbage")
            .common
            .errors
            .len(),
        2
    );
}
