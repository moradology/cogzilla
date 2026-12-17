use super::*;
use crate::http::format::GEOTIFF_CONTENT_TYPE;
use crate::http::query::parse_query;

#[tokio::test]
async fn empty_stac_items_preserve_requested_geotiff_encoding() {
    let pq = parse_query(Some("tiff_compression=deflate&tiff_tile_size=128"));
    let asked = array_asked(&pq, Some(&"preview.tif"));
    let typed = matches!(asked, Some(ArrayAsked::Typed(..)));
    assert!(typed);
    let fmt = OutputFormat::RawF32;
    let (stage, _) = finalize_route_output(
        Bytes::from(1f32.to_le_bytes().repeat(4)),
        GEOTIFF_CONTENT_TYPE,
        fmt,
        None,
        false,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        pq.return_mask,
        None,
        geotiff_stage_options(&pq, fmt, GEOTIFF_CONTENT_TYPE, typed),
    )
    .unwrap();
    let engine = TileEngine::new(0);
    assert!(
        cogzilla_tiff::parse_cog(&stage)
            .unwrap()
            .full_res()
            .is_stripped
    );
    let empty_opened = crate::http::stac::helpers::StacOpenedForRender {
        expanded: cogzilla_tiler::stac::route_ops::ResolvedStacExpanded {
            items: Vec::new(),
            names: Vec::new(),
            assets: Vec::new(),
            slot_bands: None,
            slot_epochs: Vec::new(),
            referenced_epochs: Vec::new(),
            footprint_mode: crate::stac::EpochFootprintMode::Union,
            slot_descriptions: None,
            selection_opts: Vec::new(),
            rewritten_expr: None,
        },
        logical_assets: Vec::new(),
        single_names: None,
        raw_rewritten_expr: None,
    };
    let result = stac_array_in_its_type_opened(
        &engine,
        asked,
        &empty_opened,
        fmt,
        GEOTIFF_CONTENT_TYPE,
        stage,
    )
    .await;
    let index = cogzilla_tiff::parse_cog(&result.unwrap()).unwrap();
    let ifd = index.full_res();
    assert_eq!(ifd.compression, cogzilla_tiler::Compression::Deflate);
    assert!(!ifd.is_stripped);
    assert_eq!((ifd.tile_width, ifd.tile_height), (128, 128));
}

#[tokio::test]
async fn failed_expression_rescale_never_serves_staged_float_tiff() {
    let engine = TileEngine::new(0);
    let pq = parse_query(Some("expression=b1;b2&rescale=p2,p98"));
    let (stage, _) = finalize_route_output(
        Bytes::from(1f32.to_le_bytes().repeat(8)),
        GEOTIFF_CONTENT_TYPE,
        OutputFormat::RawF32,
        None,
        false,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        true,
        None,
        GeoTiffWriteOptions::default(),
    )
    .unwrap();
    let status = |result: Result<Bytes, TilerError>| {
        crate::http::responses::to_http_response(
            &engine,
            result.map(|b| (b, GEOTIFF_CONTENT_TYPE)),
            None,
        )
        .status()
    };
    let source = crate::http::test_support::TempTestFile::write_geotiff(
        "unresolved",
        4326,
        [0., 0., 1., 1.],
        2,
        cogzilla_tiler::SampleType::Uint16,
        &[1., 2.],
        1,
        1,
    );
    let cogs = crate::http::request_helpers::open_query_urls(&engine, &[source.url()], None)
        .await
        .unwrap();
    let asked = array_asked(&pq, Some(&"preview.tif")).unwrap();
    let unresolved = apply_asked(asked.clone(), &cogs, None, stage.clone());
    assert_eq!(status(unresolved), hyper::StatusCode::BAD_REQUEST);
    let empty_opened = crate::http::stac::helpers::StacOpenedForRender {
        expanded: cogzilla_tiler::stac::route_ops::ResolvedStacExpanded {
            items: Vec::new(),
            names: Vec::new(),
            assets: Vec::new(),
            slot_bands: None,
            slot_epochs: Vec::new(),
            referenced_epochs: Vec::new(),
            footprint_mode: crate::stac::EpochFootprintMode::Union,
            slot_descriptions: None,
            selection_opts: Vec::new(),
            rewritten_expr: None,
        },
        logical_assets: Vec::new(),
        single_names: None,
        raw_rewritten_expr: None,
    };
    let missing = stac_array_in_its_type_opened(
        &engine,
        Some(asked),
        &empty_opened,
        OutputFormat::RawF32,
        GEOTIFF_CONTENT_TYPE,
        stage,
    )
    .await;
    assert_eq!(status(missing), hyper::StatusCode::INTERNAL_SERVER_ERROR);
    let numeric = parse_query(Some("expression=b1;b2&rescale=0,10"));
    for magic in [b"II*\0", b"II+\0"] {
        assert!(matches!(
            shown_array(&numeric, None, magic),
            Err(TilerError::Internal(_))
        ));
    }
    assert!(shown_array(&numeric, None, b"IIxx").unwrap().is_none());
}
