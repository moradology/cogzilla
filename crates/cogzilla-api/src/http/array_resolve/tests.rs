use super::*;
use crate::http::format::GEOTIFF_CONTENT_TYPE;
use crate::http::query::parse_query;

#[test]
fn empty_stac_assets_preserve_requested_geotiff_encoding() {
    let pq = parse_query(Some("tiff_compression=deflate&tiff_tile_size=128"));
    let asked = array_asked(&pq, Some(&"preview.tif"));
    let typed = matches!(asked, Some(ArrayAsked::Typed(..)));
    assert!(typed);
    let fmt = OutputFormat::RawF32;
    let (product, _) = try_finalize_array_product_with_nodata(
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
    let ArrayProduct::StagedTiff(ref stage) = product else {
        panic!("expected StagedTiff");
    };
    assert!(
        cogzilla_tiff::parse_cog(stage)
            .unwrap()
            .full_res()
            .is_stripped
    );
    let empty: [Arc<cogzilla_tiler::OpenedCog>; 0] = [];
    let result = stac_array_product_in_its_type(asked, &pq, &empty, &[], &[], None, product);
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
    let (product, _) = try_finalize_array_product_with_nodata(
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
    assert!(matches!(product, ArrayProduct::StagedTiff(_)));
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
    let unresolved =
        cog_array_product_in_its_type(Some(asked.clone()), &pq, &cogs, product.clone());
    assert_eq!(status(unresolved), hyper::StatusCode::BAD_REQUEST);
    let empty: [Arc<cogzilla_tiler::OpenedCog>; 0] = [];
    let missing = stac_array_product_in_its_type(Some(asked), &pq, &empty, &[], &[], None, product);
    assert_eq!(status(missing), hyper::StatusCode::INTERNAL_SERVER_ERROR);
    let numeric = parse_query(Some("expression=b1;b2&rescale=0,10"));
    for magic in [b"II*\0", b"II+\0"] {
        assert!(matches!(
            shown_array_product(&numeric, None, ShownProduct::StagedTiff(magic)),
            Err(TilerError::Internal(_))
        ));
    }
    assert!(
        shown_array_product(&numeric, None, ShownProduct::StagedF32Npy(b"IIxx"))
            .unwrap()
            .is_none()
    );
}
