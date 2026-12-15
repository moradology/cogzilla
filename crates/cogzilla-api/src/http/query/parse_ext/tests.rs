use super::*;
use crate::http::query::HistogramBinsSpec;
use crate::http::query::parse_query;
use cogzilla_tiff::{Compression, Predictor};
use cogzilla_tiler::CrsModel;
use cogzilla_tiler::Selection;

fn run_ext(pairs: &[(&str, &str)]) -> (ParsedQuery, Vec<QueryParseError>) {
    let mut pq = parse_query(None);
    let mut errors = Vec::new();
    let mut opts = super::super::parse::ParseOpts::default();
    for &(k, v) in pairs {
        parse_extended_param(k, v, &mut opts, &mut pq, &mut errors);
    }
    opts.colormap.apply(&mut pq);
    (pq, errors)
}

#[test]
fn checked_scale_tilesize_enforces_range_and_max_limit() {
    assert_eq!(
        checked_scale_tilesize(0, 1024),
        Err(ScaleTileSizeError::OutOfRange)
    );
    assert_eq!(
        checked_scale_tilesize(5, 4096),
        Err(ScaleTileSizeError::OutOfRange)
    );
    assert_eq!(
        ScaleTileSizeError::OutOfRange.to_string(),
        "expected scale in 1..=4"
    );

    assert_eq!(checked_scale_tilesize(1, 1024), Ok(256));
    assert_eq!(checked_scale_tilesize(2, 1024), Ok(512));
    assert_eq!(checked_scale_tilesize(3, 1024), Ok(768));
    assert_eq!(checked_scale_tilesize(4, 1024), Ok(1024));

    let err = checked_scale_tilesize(3, 512).unwrap_err();
    assert_eq!(
        err,
        ScaleTileSizeError::ExceedsMax {
            scale: 3,
            tile_size: 768,
            max_tile_size: 512
        }
    );
    assert!(err.to_string().contains("768") && err.to_string().contains("512"));
}

#[test]
fn rescale_parses_numeric_percentile_auto_and_rejects_invalid() {
    let (pq, errs) = run_ext(&[(
        "rescale",
        "0,100;[ -10.5 , 250.25 ];auto;p0,p100;P2.5,P97.5",
    )]);
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    assert_eq!(
        pq.rescale,
        vec![
            RescaleSpec::Numeric(0.0, 100.0),
            RescaleSpec::Numeric(-10.5, 250.25),
            RescaleSpec::Percentile(2.0, 98.0),
            RescaleSpec::Percentile(0.0, 100.0),
            RescaleSpec::Percentile(2.5, 97.5),
        ]
    );

    let (pq_bad, errs_bad) = run_ext(&[
        ("rescale", "100"),
        ("rescale", "p2,98"),
        ("rescale", "2,p98"),
        ("rescale", "p-1,p98"),
        ("rescale", "p2,p101"),
        ("rescale", "nan,10"),
        ("rescale", "0,inf"),
        ("rescale", "foo,bar"),
    ]);
    assert!(pq_bad.rescale.is_empty());
    assert_eq!(errs_bad.len(), 8);
}

#[test]
fn colormap_and_colormap_name_handle_json_names_empty_and_unknown() {
    let (pq_json, errs_json) = run_ext(&[("colormap", "%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%7D")]);
    assert!(errs_json.is_empty());
    assert_eq!(
        pq_json.custom_colormap_json.as_deref(),
        Some("{\"0\":[0,0,0,255]}")
    );

    let (pq_arr, errs_arr) = run_ext(&[("colormap", "[[[0,10],[255,0,0,255]]]")]);
    assert!(errs_arr.is_empty());
    assert_eq!(
        pq_arr.custom_colormap_json.as_deref(),
        Some("[[[0,10],[255,0,0,255]]]")
    );

    let (pq_named, errs_named) = run_ext(&[("colormap", "[[1,2]]"), ("colormap", "viridis")]);
    assert!(errs_named.is_empty());
    assert_eq!(pq_named.colormap, ColormapName::Viridis);
    assert!(pq_named.colormap_explicit && pq_named.custom_colormap_json.is_none());
    assert!(!pq_named.colormap_name_set);

    let (pq_cm_name, errs_cm_name) = run_ext(&[("colormap_name", "plasma")]);
    assert!(errs_cm_name.is_empty());
    assert_eq!(pq_cm_name.colormap, ColormapName::Plasma);
    assert!(pq_cm_name.colormap_explicit);
    assert!(pq_cm_name.colormap_name_set);

    let (_, errs_empty) = run_ext(&[("colormap", "")]);
    assert_eq!(errs_empty.len(), 1);
    assert_eq!(errs_empty[0].kind, QueryErrorKind::EmptyColormap);

    let (_, errs_bad) = run_ext(&[("colormap", "not_a_cm"), ("colormap_name", "not_a_cm")]);
    assert_eq!(errs_bad.len(), 2);
}

#[test]
fn nodata_booleans_urls_columns_and_buffer_parsing() {
    let (pq, errs) = run_ext(&[
        ("color_formula", "Gamma%20RGB%201.5"),
        ("nodata", "-9999.5"),
        ("unscale", "true"),
        ("strict", "1"),
        ("return_mask", "false"),
        ("return_geometry", "true"),
        ("shape_mask", "true"),
        ("area_weighted", "true"),
        ("use_epsg", "true"),
        ("categorical", "true"),
        ("tiff_tiled", "true"),
        ("tiff_overviews", "true"),
        ("rpc", "false"),
        ("sort_by_datetime", "true"),
        ("zones_url", "https%3A%2F%2Fexample.com%2Fzones.geojson"),
        ("dem_url", "https%3A%2F%2Fexample.com%2Fdem.tif"),
        ("id_field", "parcel_id"),
        ("variable", "temperature"),
        ("filter", "eo:cloud_cover<10"),
        ("columns", "a, b, a, "),
        ("columns", "b, c"),
        ("cover_scale", "2"),
        ("all_touched", "true"),
        ("buffer", "256"),
    ]);
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    assert_eq!(pq.color_formula.as_deref(), Some("Gamma RGB 1.5"));
    assert_eq!(pq.nodata, Some(-9999.5));
    assert!(pq.unscale && pq.strict && !pq.return_mask && pq.return_geometry);
    assert!(pq.shape_mask && pq.area_weighted && pq.use_epsg && pq.categorical);
    assert!(pq.tiff_tiled && pq.tiff_overviews);
    assert_eq!(pq.rpc_override, Some(false));
    assert_eq!(pq.sort_by_datetime, Some(true));
    assert_eq!(
        pq.zones_url.as_deref(),
        Some("https://example.com/zones.geojson")
    );
    assert_eq!(pq.dem_url.as_deref(), Some("https://example.com/dem.tif"));
    assert_eq!(pq.id_field.as_deref(), Some("parcel_id"));
    assert_eq!(pq.zarr_variable.as_deref(), Some("temperature"));
    assert_eq!(pq.filter.as_deref(), Some("eo:cloud_cover<10"));
    assert_eq!(pq.columns, Some(vec!["a".into(), "b".into(), "c".into()]));
    assert_eq!(pq.buffer, 256.0);

    let (pq_neg_buf, errs_neg) = run_ext(&[("buffer", "-12.0"), ("nodata", "nan")]);
    assert_eq!(errs_neg.len(), 1);
    assert_eq!(pq_neg_buf.buffer, 0.0);
    assert!(pq_neg_buf.nodata.unwrap().is_nan());

    let (_, errs_bad) = run_ext(&[
        ("nodata", "not_a_number"),
        ("unscale", "maybe"),
        ("rpc", "invalid"),
        ("zones_url", "   "),
        ("dem_url", ""),
        ("buffer", "nan"),
    ]);
    assert_eq!(errs_bad.len(), 6);
}

#[test]
fn tile_buffer_validates_before_narrowing_to_f32() {
    assert_eq!(parse_query(None).buffer, 0.0);
    for half_pixels in 1..=512 {
        let expected = half_pixels as f32 / 2.0;
        let (pq, errors) = run_ext(&[("buffer", &expected.to_string())]);
        assert!(errors.is_empty(), "{expected}: {errors:?}");
        assert_eq!(pq.buffer, expected);
    }
    for value in [
        "-1",
        "0",
        "0.3",
        "300",
        "NaN",
        "inf",
        "256.000001",
        "0.50000001",
        "256.5",
    ] {
        assert_eq!(run_ext(&[("buffer", value)]).1.len(), 1, "{value}");
    }
}

#[test]
fn crs_and_resampling_params_validate_and_reset_on_error() {
    let (pq, errs) = run_ext(&[
        ("coord_crs", "EPSG:3857"),
        ("dst_crs", "EPSG:4326"),
        ("crs", "EPSG:3857"),
        ("bbox-crs", "EPSG:4326"),
        ("resample", "bilinear"),
        ("reproject", "cubic"),
    ]);
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    assert!(pq.coord_crs_3857);
    assert_eq!(pq.coord_crs, Some(CrsModel::WEB_MERCATOR));
    assert_eq!(pq.coord_crs_epsg, Some(3857));
    assert_eq!(pq.dst_crs, Some((CrsModel::WGS84, 4326)));
    assert_eq!(pq.bounds_crs, Some((CrsModel::WEB_MERCATOR, 3857)));
    assert_eq!(pq.bbox_crs, Some((CrsModel::WGS84, 4326)));
    assert_eq!(pq.resample, ResampleMode::Bilinear);
    assert_eq!(pq.reproject, ResampleMode::Cubic);

    let (pq_bad, errs_bad) = run_ext(&[
        ("resample", "bilinear"),
        ("resample", "bogus_mode"),
        ("reproject", "cubic"),
        ("reproject", "bogus_reproj"),
        ("coord_crs", "not_a_crs"),
        ("dst_crs", "not_a_crs"),
    ]);
    assert_eq!(errs_bad.len(), 4);
    assert_eq!(pq_bad.resample, ResampleMode::Nearest);
    assert_eq!(pq_bad.reproject, ResampleMode::Nearest);
}

#[test]
fn sizing_quality_format_orientation_and_bounds_params() {
    let (pq, errs) = run_ext(&[
        ("tile_size", "256"),
        ("tile_scale", "2"),
        ("max_size", "0"),
        ("quality", "75.6"),
        ("padding", "64"),
        ("minzoom", "0"),
        ("maxzoom", "30"),
        ("width", "1"),
        ("height", "4096"),
        ("tile_format", "geotiff"),
        ("orientation", "vertical"),
    ]);
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    assert_eq!(pq.tile_size, 256);
    assert_eq!(pq.tile_scale, Some(2));
    assert_eq!(pq.max_size, cogzilla_tiler::MaxSize::Native);
    assert_eq!(pq.image_max_size(), 4096);
    assert_eq!(pq.webp_quality, Some(75.6));
    assert_eq!(pq.jpeg_quality, 76);
    assert_eq!(pq.minzoom, Some(0));
    assert_eq!(pq.maxzoom, Some(30));
    assert_eq!(pq.width, Some(1));
    assert_eq!(pq.height, Some(4096));
    assert_eq!(pq.tile_format.as_deref(), Some("tif"));
    assert!(pq.orientation_vertical);

    let (pq_alias, errs_alias) = run_ext(&[
        ("max_size", "99999"),
        ("quality", "lossless"),
        ("tile_format", "raw_f32"),
        ("orientation", "HORIZONTAL"),
    ]);
    assert!(errs_alias.is_empty());
    assert!(pq_alias.max_size.as_limit().is_some());
    assert_eq!(pq_alias.image_max_size(), 4096);
    assert_eq!(pq_alias.webp_quality, None);
    assert_eq!(pq_alias.tile_format.as_deref(), Some("f32"));
    assert!(!pq_alias.orientation_vertical);

    let (pq_clamp, errs_clamp) = run_ext(&[("quality", "150")]);
    assert!(errs_clamp.is_empty());
    assert_eq!(pq_clamp.webp_quality, Some(100.0));
    assert_eq!(pq_clamp.jpeg_quality, 100);

    let (_, errs_bad) = run_ext(&[
        ("tile_size", "0"),
        ("scale", "5"),
        ("tile_scale", "0"),
        ("max_size", "abc"),
        ("quality", "nan"),
        ("padding", "65"),
        ("minzoom", "31"),
        ("maxzoom", "abc"),
        ("width", "0"),
        ("height", "4097"),
        ("tile_format", "bmp"),
        ("orientation", "diagonal"),
    ]);
    assert_eq!(errs_bad.len(), 12);
}

#[test]
fn expr_and_quality_expr_handle_plus_decoding_heuristics() {
    let (pq_add, errs) = run_ext(&[("expr", "b1+b2")]);
    assert!(errs.is_empty());
    assert_eq!(pq_add.expr_raw.as_deref(), Some("b1+b2"));

    let (pq_spaced, errs2) = run_ext(&[("expression", "(b1+%2b+b2)+/+2")]);
    assert!(errs2.is_empty());
    assert_eq!(pq_spaced.expr_raw.as_deref(), Some("(b1 + b2) / 2"));

    let (pq_empty, errs3) = run_ext(&[("index", "   "), ("quality_expr", "b1+b2")]);
    assert!(errs3.is_empty());
    assert_eq!(pq_empty.expr_raw, None);
    assert_eq!(pq_empty.quality_expr.as_deref(), Some("b1+b2"));
}

#[test]
fn stats_pixel_selection_datetime_zarr_and_tiff_params() {
    let (pq, errs) = run_ext(&[
        ("p", "0,50,100"),
        ("histogram_bins", "16"),
        ("histogram_range", "0,255"),
        ("c", "1, 2.5, -3"),
        ("pixel_selection", "median"),
        ("pixel_selection_a", "first"),
        ("pixel_selection_b", "highest"),
        ("pixel_selection_c", "lowest"),
        ("pixel_selection_d", "mean"),
        ("datetime", "2025-01-01T00:00:00Z"),
        ("datetime", "2025-02-01T00:00:00Z"),
        ("datetime_a", "2025-01-01/2025-02-01"),
        ("datetime_b", "2025-03-01T00:00:00Z"),
        ("datetime_c", "2025-04-01/.."),
        ("datetime_d", "../2025-05-01"),
        ("colormap_type", "linear"),
        ("group", "measurements"),
        ("sel", "time=2025-01-01,band=red"),
        ("decode_times", "false"),
        ("rpc_height", "125.5"),
        ("rpc_height_offset", "-10.25"),
        ("collections", "col1, col2"),
        ("filter-lang", "CQL2-JSON"),
        ("scan_limit", "500"),
        ("tiff_compression", "zstd"),
        ("tiff_predictor", "fp"),
        ("tiff_tile_size", "512"),
    ]);
    assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    assert_eq!(pq.percentiles, vec![0.0, 50.0, 100.0]);
    assert_eq!(
        pq.histogram_bins,
        Some(HistogramBinsSpec::Count(
            cogzilla_tiler::HistogramBins::new(16).unwrap()
        ))
    );
    assert_eq!(pq.histogram_range, Some((0.0, 255.0)));
    assert_eq!(pq.categories, vec![1.0, 2.5, -3.0]);
    assert_eq!(pq.pixel_selection, Selection::Median);
    assert_eq!(pq.pixel_selection_a, Some(Selection::First));
    assert_eq!(pq.pixel_selection_b, Some(Selection::Highest));
    assert_eq!(pq.pixel_selection_c, Some(Selection::Lowest));
    assert_eq!(pq.pixel_selection_d, Some(Selection::Mean));
    assert_eq!(pq.datetime.as_deref(), Some("2025-02-01T00:00:00Z"));
    assert_eq!(pq.datetimes.len(), 2);
    assert_eq!(pq.datetime_a.as_deref(), Some("2025-01-01/2025-02-01"));
    assert_eq!(pq.datetime_b.as_deref(), Some("2025-03-01T00:00:00Z"));
    assert_eq!(pq.datetime_c.as_deref(), Some("2025-04-01/.."));
    assert_eq!(pq.datetime_d.as_deref(), Some("../2025-05-01"));
    assert!(pq.colormap_type_linear);
    assert_eq!(pq.zarr_group.as_deref(), Some("measurements"));
    assert_eq!(
        pq.zarr_sel,
        vec!["time=2025-01-01".to_string(), "band=red".to_string()]
    );
    assert!(!pq.zarr_decode_times);
    assert_eq!(pq.rpc_height, Some(125.5));
    assert_eq!(pq.rpc_height_offset, -10.25);
    assert_eq!(pq.collections, vec!["col1".to_string(), "col2".to_string()]);
    assert_eq!(pq.filter_lang.as_deref(), Some("cql2-json"));
    assert_eq!(pq.scan_limit, Some(500));
    assert_eq!(pq.tiff_compression, Compression::Zstd);
    assert_eq!(pq.tiff_predictor, Some(Predictor::FloatingPoint));
    assert_eq!(pq.tiff_tile_size, Some(512));
    assert!(pq.tiff_tiled);

    let (pq_edges, errs_edges) = run_ext(&[
        ("histogram_bins", "0,10,20"),
        ("colormap_type", "discrete"),
        ("tiff_compression", "zlib"),
        ("tiff_predictor", "auto"),
    ]);
    assert!(errs_edges.is_empty());
    assert_eq!(
        pq_edges.histogram_bins,
        Some(HistogramBinsSpec::Edges(vec![0.0, 10.0, 20.0]))
    );
    assert!(!pq_edges.colormap_type_linear);
    assert_eq!(pq_edges.tiff_compression, Compression::Deflate);
    assert_eq!(pq_edges.tiff_predictor, None);

    let (_, errs_bad) = run_ext(&[
        ("p", "101"),
        ("histogram_bins", "0"),
        ("histogram_range", "10,5"),
        ("c", "nan"),
        ("pixel_selection", "bogus"),
        ("pixel_selection_a", "bogus"),
        ("pixel_selection_e", "first"),
        ("datetime_a", "not-a-date"),
        ("datetime_e", "2025-01-01"),
        ("colormap_type", "radial"),
        ("rpc_height", "inf"),
        ("rpc_height_offset", "nan"),
        ("filter_lang", "sql"),
        ("scan_limit", "0"),
        ("tiff_compression", "lz4"),
        ("tiff_predictor", "9"),
        ("tiff_tile_size", "24"),
    ]);
    assert_eq!(errs_bad.len(), 17);
    assert_eq!(errs_bad[4].kind, QueryErrorKind::UnsupportedPixelSelection);
}

#[test]
fn percent_encoded_tilesize_scale_and_tile_scale_parse_cleanly() {
    let (pq_ts, errs_ts) = run_ext(&[("tilesize", "%32%35%36"), ("tile_scale", "%32")]);
    assert!(errs_ts.is_empty(), "unexpected errors: {errs_ts:?}");
    assert_eq!(pq_ts.tile_size, 256);
    assert_eq!(pq_ts.tile_scale, Some(2));

    let (pq_sc, errs_sc) = run_ext(&[("scale", "%32")]);
    assert!(errs_sc.is_empty(), "unexpected errors: {errs_sc:?}");
    assert_eq!(pq_sc.tile_size, 512);
}
