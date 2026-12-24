use super::*;
use crate::http::query::{QueryParseError, parse_query};

fn zarr_query_with_error(err: QueryParseError) -> ZarrQuery {
    let mut common = parse_query(None);
    common.errors.push(err);
    ZarrQuery::from_parts(common, ZarrParams::default())
}

#[test]
fn zarr_query_error_routing_is_message_invariant() {
    let q_resample = zarr_query_with_error(QueryParseError::invalid_value(
        "resampling",
        "reworded resample diagnostic",
    ));
    assert!(matches!(
        q_resample.validate_resample(),
        Err(ZarrError::InvalidSelection { detail }) if detail == "reworded resample diagnostic"
    ));

    let q_quality = zarr_query_with_error(QueryParseError::invalid_value(
        "quality",
        "reworded quality diagnostic",
    ));
    assert!(matches!(
        parse_output_format(Some("webp"), &q_quality),
        Err(ZarrError::InvalidSelection { detail }) if detail == "reworded quality diagnostic"
    ));

    let q_tiff = zarr_query_with_error(QueryParseError::invalid_value(
        "tiff_compression",
        "reworded tiff diagnostic",
    ));
    assert!(matches!(
        zarr_render_spec_from_query(&q_tiff),
        Err(ZarrError::InvalidSelection { detail }) if detail == "reworded tiff diagnostic"
    ));

    // Unrelated error mentioning "invalid quality=" in prose must not trip quality check.
    let q_red_herring = zarr_query_with_error(QueryParseError::invalid_value(
        "nodata",
        "invalid quality=999 invalid resample=bogus invalid tiff_tiled=nope",
    ));
    assert!(q_red_herring.validate_resample().is_ok());
    assert!(parse_output_format(Some("png"), &q_red_herring).is_ok());
}

#[test]
fn zarr_render_spec_from_query_rejects_query_parse_errors() {
    let mut q = ZarrQuery::from_parts(parse_query(None), ZarrParams::default());
    q.common.algorithm_params_unread = Some("{bad".to_string());
    assert!(matches!(
        zarr_render_spec_from_query(&q),
        Err(ZarrError::InvalidSelection { detail })
            if detail == "algorithm_params is not valid JSON: {bad"
    ));

    // Buffer range check still takes precedence over algorithm_params_unread.
    let mut q_buf = q.clone();
    q_buf.common.buffer = 257.0;
    assert!(matches!(
        zarr_render_spec_from_query(&q_buf),
        Err(ZarrError::InvalidSelection { detail }) if detail.contains("out of range")
    ));

    let mut q_alg = ZarrQuery::from_parts(parse_query(None), ZarrParams::default());
    q_alg.common.algorithm_error = Some("bad alg param".to_string());
    assert!(matches!(
        zarr_render_spec_from_query(&q_alg),
        Err(ZarrError::InvalidSelection { detail }) if detail == "bad alg param"
    ));

    let mut q_cx = ZarrQuery::from_parts(parse_query(None), ZarrParams::default());
    q_cx.common.complex_mode_error = Some("unknown complex mode".to_string());
    assert!(matches!(
        zarr_render_spec_from_query(&q_cx),
        Err(ZarrError::InvalidSelection { detail }) if detail == "unknown complex mode"
    ));

    let q_tiff = zarr_query_with_error(QueryParseError::invalid_value(
        "tiff_tile_size",
        "bad tiff tile size",
    ));
    assert!(matches!(
        zarr_render_spec_from_query(&q_tiff),
        Err(ZarrError::InvalidSelection { detail }) if detail == "bad tiff tile size"
    ));
}

#[test]
fn zarr_query_distinguishes_omitted_vs_explicit_nearest_resample_and_wide_bidx() {
    use crate::http::query::{FamilyParams, parse_zarr_request};
    use cogzilla_tiler::ResampleMode;

    let to_zq = |qs: &str| {
        let req = parse_zarr_request(qs);
        let FamilyParams::Zarr(zp) = req.family else {
            unreachable!()
        };
        ZarrQuery::from_parts(req.common, *zp)
    };

    let omitted = to_zq("url=/tmp/a.zarr");
    assert_eq!(omitted.zp.resample, ResampleMode::Nearest);
    assert!(!omitted.resample_explicit());

    let explicit_nearest = to_zq("url=/tmp/a.zarr&resample=nearest");
    assert_eq!(explicit_nearest.zp.resample, ResampleMode::Nearest);
    assert!(explicit_nearest.resample_explicit());

    for qs in [
        "url=/tmp/a.zarr&resample=bilinear&reproject=cubic",
        "url=/tmp/a.zarr&reproject=cubic&resampling=bilinear",
    ] {
        let both = to_zq(qs);
        assert_eq!(both.zp.resample, ResampleMode::Bilinear, "{qs}");
        assert_eq!(both.zp.reproject, ResampleMode::Cubic, "{qs}");
        assert!(both.resample_explicit(), "{qs}");
    }

    let warp_only = to_zq("url=/tmp/a.zarr&reproject=cubic");
    assert_eq!(warp_only.zp.resample, ResampleMode::Nearest);
    assert!(!warp_only.resample_explicit());

    let wgs84 = cogzilla_tiler::CrsModel::WGS84;
    let web = cogzilla_tiler::CrsModel::WEB_MERCATOR;
    let cubic = (ResampleMode::Cubic, true);
    let unset = (ResampleMode::Nearest, false);
    assert_eq!(warp_only.resample_for(&wgs84, &wgs84, false), unset);
    assert_eq!(warp_only.resample_for(&web, &web, false), unset);
    assert_eq!(warp_only.resample_for(&wgs84, &wgs84, true), cubic);
    assert_eq!(warp_only.resample_for(&wgs84, &web, false), cubic);

    let wide_bidx = to_zq("url=/tmp/a.zarr&bidx=70001");
    assert!(
        wide_bidx.common.errors.is_empty(),
        "unexpected errors: {:?}",
        wide_bidx.common.errors
    );
    assert!(wide_bidx.common.bidx.is_empty());
    assert_eq!(wide_bidx.zp.bidx, vec![70_001]);
    assert!(wide_bidx.validate_single_band_bidx().is_ok());
    let open_opts = wide_bidx.to_open_opts(true, false).unwrap();
    assert_eq!(open_opts.bidx_0based, Some(70_000));

    let wide_bidx_float = to_zq("url=/tmp/a.zarr&bidx=70001.0");
    assert!(
        wide_bidx_float.common.errors.is_empty(),
        "unexpected errors: {:?}",
        wide_bidx_float.common.errors
    );
    assert!(wide_bidx_float.common.bidx.is_empty());
    assert_eq!(wide_bidx_float.zp.bidx, vec![70_001]);

    let mixed_bidx = to_zq("url=/tmp/a.zarr&bidx=70001,1");
    assert!(
        mixed_bidx.common.errors.is_empty(),
        "unexpected errors: {:?}",
        mixed_bidx.common.errors
    );
    assert_eq!(mixed_bidx.zp.bidx, vec![70_001, 1]);
    assert!(mixed_bidx.validate_single_band_bidx().is_err());
    assert_eq!(
        mixed_bidx.to_open_opts(true, false).unwrap().bidx_0based,
        Some(70_000)
    );

    let wide_multi = to_zq("url=/tmp/a.zarr&bidx=70001,70002");
    assert!(
        wide_multi.common.errors.is_empty(),
        "unexpected errors: {:?}",
        wide_multi.common.errors
    );
    assert_eq!(wide_multi.zp.bidx, vec![70_001, 70_002]);
    assert!(wide_multi.validate_single_band_bidx().is_err());

    let normal_bidx = to_zq("url=/tmp/a.zarr&bidx=2&sel=time=2024-01-01,level=500");
    let open_opts2 = normal_bidx.to_open_opts(true, false).unwrap();
    assert_eq!(open_opts2.bidx_0based, Some(1));
    assert_eq!(open_opts2.sel, vec!["time=2024-01-01", "level=500"]);
}

#[tokio::test]
async fn resolve_zarr_band_selections_labels_wide_bidx_accurately() {
    use crate::http::query::{FamilyParams, parse_zarr_request};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_wide_bidx_test_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
        .consolidated(false)
        .array_meta(
            "data",
            &[70005, 2, 2],
            &[1, 2, 2],
            "float32",
            &["band", "y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .coord_f64(
            "y",
            &[1.5, 0.5],
            serde_json::json!({"standard_name": "latitude", "units": "degrees_north"}),
        )
        .coord_f64(
            "x",
            &[0.5, 1.5],
            serde_json::json!({"standard_name": "longitude", "units": "degrees_east"}),
        )
        .write_to_dir(&dir);

    let qs = format!("url={}&variable=data&bidx=70001", dir.display());
    let req = parse_zarr_request(&qs);
    let FamilyParams::Zarr(zp) = req.family else {
        unreachable!()
    };
    let q = ZarrQuery::from_parts(req.common, *zp);
    assert!(
        q.common.errors.is_empty(),
        "unexpected errors: {:?}",
        q.common.errors
    );

    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let reader = open_zarr_reader(&engine, &q, true, false).await.unwrap();
    let bands = resolve_zarr_band_selections(&reader, &q).unwrap();
    assert_eq!(bands.len(), 1);
    assert_eq!(bands[0].0, "b70001");
    assert!(matches!(bands[0].1, ZarrBandSelection::Single(ref s) if s == &vec![(0, 70_000)]));

    // Mixed wide + narrow multi-band preserves wire order and rejects single-band routes.
    let qs_mixed = format!("url={}&variable=data&bidx=70001,1", dir.display());
    let req_mixed = parse_zarr_request(&qs_mixed);
    let FamilyParams::Zarr(zp_mixed) = req_mixed.family else {
        unreachable!()
    };
    let q_mixed = ZarrQuery::from_parts(req_mixed.common, *zp_mixed);
    assert!(q_mixed.common.errors.is_empty());
    assert!(q_mixed.validate_single_band_bidx().is_err());
    let bands_mixed = resolve_zarr_band_selections(&reader, &q_mixed).unwrap();
    assert_eq!(bands_mixed.len(), 2);
    assert_eq!(bands_mixed[0].0, "b70001");
    assert!(
        matches!(bands_mixed[0].1, ZarrBandSelection::Single(ref s) if s == &vec![(0, 70_000)])
    );
    assert_eq!(bands_mixed[1].0, "b1");
    assert!(matches!(bands_mixed[1].1, ZarrBandSelection::Single(ref s) if s == &vec![(0, 0)]));

    let _ = std::fs::remove_dir_all(&dir);
}
