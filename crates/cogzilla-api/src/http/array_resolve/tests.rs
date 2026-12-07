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
    let (stage, _) = finalize_image_output(
        Bytes::from(1f32.to_le_bytes().repeat(4)),
        GEOTIFF_CONTENT_TYPE,
        fmt,
        false,
        2,
        2,
        [0.0, 0.0, 1.0, 1.0],
        4326,
        85,
        pq.return_mask,
        geotiff_stage_options(&pq, fmt, GEOTIFF_CONTENT_TYPE, typed),
    );
    let result = stac_items_array_in_its_type(&TileEngine::new(0), asked, &[], stage.clone()).await;
    assert!(cogzilla_tiff::parse_cog(&stage).unwrap().full_res().is_stripped);
    let index = cogzilla_tiff::parse_cog(&result).unwrap();
    let ifd = index.full_res();
    assert_eq!(ifd.compression, cogzilla_tiler::Compression::Deflate);
    assert!(!ifd.is_stripped);
    assert_eq!((ifd.tile_width, ifd.tile_height), (128, 128));
}
