use super::*;

#[test]
fn param_error_implements_std_error_and_display() {
    fn into_boxed(e: ParamError) -> Result<(), Box<dyn std::error::Error>> {
        Err(e)?;
        Ok(())
    }

    let err = into_boxed(ParamError::Missing("assets")).unwrap_err();
    assert!(err.to_string().contains("assets"));

    let err2 = into_boxed(ParamError::invalid("query", "limit", "too large")).unwrap_err();
    assert!(err2.to_string().contains("limit"));
    assert!(err2.to_string().contains("too large"));

    assert_eq!(ParamError::NotFound.to_string(), "not found");
    assert_eq!(
        cogzilla_pgstac::Lookup::default(),
        cogzilla_pgstac::Lookup::Configured
    );
}

#[test]
fn parse_feature_or_fc_capped_rejects_oversized_fc() {
    let feat = json!({"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}, "properties": {}});
    let fc = json!({"type": "FeatureCollection", "features": [feat.clone(), feat.clone(), feat]});
    let bytes = serde_json::to_vec(&fc).unwrap();

    let (feats, single) = parse_feature_or_fc_capped(Some(&bytes), 3).unwrap();
    assert_eq!(feats.len(), 3);
    assert!(!single);

    let err = parse_feature_or_fc_capped(Some(&bytes), 2).unwrap_err();
    assert!(
        matches!(err, ParamError::BadRequest(ref msg) if msg.contains("max 2 features") && msg.contains("got 3"))
    );

    // 0 means unlimited
    assert_eq!(
        parse_feature_or_fc_capped(Some(&bytes), 0).unwrap().0.len(),
        3
    );
}

#[test]
fn parse_part_size_from_query_rejects_width_height_over_4096() {
    let pairs = |k: &str, v: &str| vec![(k.to_string(), v.to_string())];
    assert_eq!(
        parse_part_size_from_query(&pairs("width", "4096")).unwrap(),
        PartSize::Query {
            max_size: None,
            width: Some(4096),
            height: None,
        }
    );
    assert_eq!(
        parse_part_size_from_query(&pairs("height", "4096")).unwrap(),
        PartSize::Query {
            max_size: None,
            width: None,
            height: Some(4096),
        }
    );

    for key in ["width", "height"] {
        let err = parse_part_size_from_query(&pairs(key, "4097")).unwrap_err();
        assert!(
            matches!(err, ParamError::Invalid { loc: "query", name, ref msg } if name == key && msg.contains("4096")),
            "expected 4096 bound error for {key}=4097, got {err:?}"
        );
        let err_big = parse_part_size_from_query(&pairs(key, "100000")).unwrap_err();
        assert!(matches!(err_big, ParamError::Invalid { loc: "query", name, .. } if name == key));
    }
}

#[test]
fn typed_parse_error_classification_is_message_invariant() {
    // Rewording error messages must never change parameter attribution, own-error routing,
    // or 422 vs 400 classification.
    let width_err = QueryParseError::invalid_value("width", "totally reworded width failure");
    let cover_err = QueryParseError::with_kind(
        "cover_scale",
        QueryErrorKind::UnsupportedParam,
        "completely different cover_scale wording",
    );
    let ps_err = QueryParseError::with_kind(
        "pixel_selection",
        QueryErrorKind::UnsupportedPixelSelection,
        "reworded selection complaint",
    );
    let empty_cm = QueryParseError::with_kind(
        "colormap",
        QueryErrorKind::EmptyColormap,
        "reworded empty colormap",
    );
    let bad_cm = QueryParseError::invalid_value("colormap", "reworded bad colormap");
    let asset_bidx = QueryParseError::with_kind(
        "assets",
        QueryErrorKind::InvalidAssetBidx,
        "reworded pipe bidx failure without suffix",
    );
    let asset_other = QueryParseError::invalid_value("assets", "reworded other asset failure");
    let as_band = QueryParseError::invalid_value("asset_as_band", "reworded bool failure");
    let nodata_tricky = QueryParseError::invalid_value(
        "nodata",
        "invalid width=3 histogram_bins in |bidx= unsupported pixel_selection",
    );
    let dst_crs = QueryParseError::invalid_value("dst_crs", "reworded crs failure");
    let unsupported_nodata = QueryParseError::with_kind(
        "nodata",
        QueryErrorKind::UnsupportedParam,
        "reworded unsupported nodata",
    );

    assert_eq!(error_parameter(&width_err), Some("width"));
    assert_eq!(error_parameter(&cover_err), Some("cover_scale"));
    assert_eq!(error_parameter(&ps_err), Some("pixel_selection"));

    assert!(own_error(&ps_err));
    assert!(own_error(&empty_cm));
    assert!(!own_error(&bad_cm));
    assert!(own_error(&as_band));
    assert!(own_error(&asset_bidx));
    assert!(!own_error(&asset_other));
    assert!(!own_error(&nodata_tricky));

    assert!(own_size_error(&width_err));
    assert!(own_size_error(&QueryParseError::invalid_value(
        "height", "reworded"
    )));
    assert!(!own_size_error(&nodata_tricky));

    assert!(matches!(
        classify_parse_error(&dst_crs),
        ParamError::Invalid { loc: "query", name: "dst_crs", ref msg } if msg.contains("CRS")
    ));
    assert!(matches!(
        classify_parse_error(&nodata_tricky),
        ParamError::Invalid { loc: "query", name: "nodata", ref msg } if msg == "Input should be a valid value"
    ));
    assert!(matches!(
        classify_parse_error(&unsupported_nodata),
        ParamError::BadRequest(ref msg) if msg == "reworded unsupported nodata"
    ));
}
