use super::*;
use crate::http::query::parse_query;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::Selection;

#[test]
fn filter_params_from_pq_propagates_filters_and_coverage_pruning_flag() {
    let pq_first = parse_query(Some(
        "assets=B04&assets=B03&datetime=2024-01-01/2024-12-31&collections=s2,l8&filter=eo:cloud_cover<10&filter-lang=cql2-text&scan_limit=50&sort_by_datetime=true&pixel_selection=first",
    ));
    let fp = filter_params_from_pq(&pq_first);
    assert_eq!(fp.assets, vec!["B04", "B03"]);
    assert_eq!(fp.datetime.as_deref(), Some("2024-01-01/2024-12-31"));
    assert_eq!(fp.collections, vec!["s2", "l8"]);
    assert_eq!(fp.filter.as_deref(), Some("eo:cloud_cover<10"));
    assert_eq!(fp.filter_lang.as_deref(), Some("cql2-text"));
    assert_eq!(fp.scan_limit, Some(50));
    assert_eq!(fp.sort_by_datetime, Some(true));
    assert!(fp.allow_coverage_pruning);

    let pq_mean = parse_query(Some("pixel_selection=mean"));
    assert_eq!(pq_mean.pixel_selection, Selection::Mean);
    assert!(!filter_params_from_pq(&pq_mean).allow_coverage_pruning);

    let pq_highest = parse_query(Some("pixel_selection=highest"));
    assert!(!filter_params_from_pq(&pq_highest).allow_coverage_pruning);
}

#[test]
fn catalog_query_from_pq_propagates_bbox_and_filters() {
    let pq = parse_query(Some(
        "collections=sentinel&scan_limit=12&pixel_selection=first",
    ));
    let bbox = [-1000.0, -2000.0, 1000.0, 2000.0];
    let q = catalog_query_from_pq(&pq, bbox, None);
    assert_eq!(q.bbox_3857, bbox);
    assert_eq!(q.collections, vec!["sentinel"]);
    assert_eq!(q.scan_limit, Some(12));
    assert!(q.grid.is_none());
}

#[test]
fn geoparquet_opts_from_pq_applies_overrides_and_keeps_defaults() {
    let def = geoparquet_opts_from_pq(&parse_query(None));
    let expected_def = cogzilla_catalog::geoparquet::GeoparquetOptions::default();
    assert_eq!(def.assets, expected_def.assets);
    assert_eq!(def.collections, expected_def.collections);
    assert_eq!(def.scan_limit, expected_def.scan_limit);
    assert_eq!(def.sort_by_datetime, expected_def.sort_by_datetime);

    let pq = parse_query(Some(
        "assets=red,nir&collections=landsat&scan_limit=77&sort_by_datetime=false",
    ));
    let opts = geoparquet_opts_from_pq(&pq);
    assert_eq!(opts.assets, vec!["red", "nir"]);
    assert_eq!(opts.collections, vec!["landsat"]);
    assert_eq!(opts.scan_limit, 77);
    assert!(!opts.sort_by_datetime);

    // Partial overrides leave untouched fields at GeoparquetOptions::default().
    let partial = geoparquet_opts_from_pq(&parse_query(Some("scan_limit=15")));
    assert_eq!(partial.assets, expected_def.assets);
    assert_eq!(partial.collections, expected_def.collections);
    assert_eq!(partial.scan_limit, 15);
    assert_eq!(partial.sort_by_datetime, expected_def.sort_by_datetime);
}

#[test]
fn validate_mosaic_tile_params_enforces_min_and_max_bounds() {
    let pq = parse_query(None);
    assert!(validate_mosaic_tile_params(&pq, 64).is_ok());
    assert!(validate_mosaic_tile_params(&pq, 256).is_ok());

    for bad in [0, 1, 63, u32::MAX] {
        let err = validate_mosaic_tile_params(&pq, bad).unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "tile_size={bad} should return BadRequest, got {err:?}"
        );
    }
}

#[test]
fn prepare_mosaic_pq_rewrites_asset_expressions_and_leaves_others_unchanged() {
    // No expression -> unchanged.
    let pq_none = parse_query(Some("assets=red,nir"));
    assert!(matches!(
        prepare_mosaic_pq(&pq_none).unwrap(),
        Cow::Borrowed(_)
    ));

    // Expression without assets -> unchanged.
    let pq_no_assets = parse_query(Some("expression=b1+b2"));
    assert!(matches!(
        prepare_mosaic_pq(&pq_no_assets).unwrap(),
        Cow::Borrowed(_)
    ));

    // Expression not referencing asset names -> unchanged.
    let pq_band_expr = parse_query(Some("assets=red,nir&expression=b1-b2"));
    assert!(matches!(
        prepare_mosaic_pq(&pq_band_expr).unwrap(),
        Cow::Borrowed(_)
    ));

    // Expression referencing asset names -> rewritten to b1/b2.
    let pq_asset_expr = parse_query(Some("assets=red,nir&expression=(nir-red)/(nir+red)"));
    let Cow::Owned(rewritten) = prepare_mosaic_pq(&pq_asset_expr).unwrap() else {
        panic!("expected rewritten query")
    };
    assert_eq!(rewritten.expr_raw.as_deref(), Some("(b2-b1)/(b2+b1)"));
}

#[test]
fn paint_rescales_respects_selected_band_count() {
    let style = RenderStyle::MultiBand {
        bands_1based: vec![1],
    };
    let pq_one = parse_query(Some("rescale=0,100"));
    assert_eq!(
        render_ops::paint_rescales(&pq_one.rescale, &style, 1).unwrap(),
        vec![(0.0, 100.0)]
    );
    assert_eq!(
        render_ops::paint_rescales(&pq_one.rescale, &style, 3).unwrap(),
        vec![(0.0, 100.0); 3]
    );

    // Unused 2nd channel percentile does not fail a 1-band gray selection, but fails 3-band RGB.
    let pq_extra_pct = parse_query(Some("rescale=0,100&rescale=p2,p98"));
    assert_eq!(
        render_ops::paint_rescales(&pq_extra_pct.rescale, &style, 1).unwrap(),
        vec![(0.0, 100.0)]
    );
    assert!(matches!(
        render_ops::paint_rescales(&pq_extra_pct.rescale, &style, 3),
        Err(TilerError::BadRequest(_))
    ));
}
