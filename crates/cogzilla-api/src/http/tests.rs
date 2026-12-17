use crate::engine::TileEngine;
use crate::http::array_resolve::{
    ArrayAsked, array_asked, attach_x_assets, attach_x_failed_assets, shown_array,
};
use crate::http::band_request::{
    algorithm_over_expression, aspect_preserving_dims, build_render_style,
    default_rescale_for_dtype,
};
use crate::http::format::{
    GEOTIFF_CONTENT_TYPE, wants_f32_geotiff, wants_u16_png,
};
use crate::http::geo::{
    bbox_to_wgs84, cog_standard_epsg, native_bbox_dims_in_crs, normalize_render_bbox,
    parse_coord_crs_with_epsg, reproject_wgs84_bounds, wgs84_bboxes_intersect,
};
use crate::http::mosaic_render::MAX_MEDIAN_BUFFER_BYTES;
use crate::http::ogc::{
    OgcTilesetParams, TileRequestParams, build_ogc_tileset_json, build_stac_render_entry,
    build_tile_request, build_tile_request_for_tms,
};
use crate::http::parsing::{
    apply_tilejson_overrides, parse_ext_format, parse_pixel_selection, parse_y_scale_ext,
    reads_whole_numbers, resolve_query_dims, resolve_query_dims_f64, resolve_zoom_range,
    validate_query,
};
use crate::http::query::{RescaleSpec, parse_query};
use crate::http::request_helpers::{
    MAX_POST_BODY_BYTES, check_feature_collection_len, read_limited_body_with_timeout,
};
use crate::http::responses::{classify_io_error, error_to_http_response};
use crate::http::router::{PreferredEncoding, X_REQUEST_ID, negotiate_encoding};
use crate::http::stac::helpers::resolve_bbox_dst_crs;
use crate::http::wms::{
    WmsNativeCrs, WmsVersion, build_wms_capabilities, build_wms_service_exception,
    negotiate_wms_version, parse_wms_format, validate_wms_layers,
};
use crate::http::{array_type, paint, zarr};
use crate::stac::get_colormap_image;
use crate::stats::{
    PolygonMask, WmtsParams, build_wmts_capabilities, encode_rgba_output, get_algorithm_json,
    list_algorithms_json,
};
use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_kernel::{
    ColorFormula, ColormapKeys, ColormapName, ColormapSpace, CustomColormap, CustomColormapLookup,
    DemAlgorithm, OutputFormat, ResampleMode,
};
use cogzilla_tiler::ExprProgram;
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::TileCoord;
use cogzilla_tiler::TilerError;
use http_body_util::Full;
use hyper::header::{CACHE_CONTROL, CONTENT_TYPE};
use hyper::{Method, Response, StatusCode};
use std::sync::Arc;
#[cfg(feature = "pgstac")]
use tokio::net::TcpListener;

fn single(rescale: (f32, f32), colormap: ColormapName) -> RenderStyle {
    RenderStyle::SingleBand {
        band_1based: 1,
        rescale,
        colormap,
    }
}

fn selected(bands: usize, values: &[f32]) -> Selected {
    Selected {
        bands,
        values: values.to_vec(),
    }
}

use crate::http::test_support::send_req;

async fn get_req(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, hyper::HeaderMap, Bytes) {
    send_req(engine, Method::GET, uri, &[], Bytes::new()).await
}

fn read_npy_f32(npy: &[u8]) -> Vec<f32> {
    let hdr_len = usize::from(u16::from_le_bytes([npy[8], npy[9]]));
    npy[10 + hdr_len..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_ct_vary(hdrs: &hyper::HeaderMap, ct_prefix: &str, ctx: &str) {
    assert!(
        hdrs.get(CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with(ct_prefix),
        "{ctx}: bad content-type"
    );
    assert!(
        hdrs.get(hyper::header::VARY)
            .unwrap()
            .to_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("accept"),
        "{ctx}: missing Vary: Accept"
    );
}

fn paint_selected_from_pq(
    selected: Selected,
    pixels: usize,
    bands: &RenderStyle,
    pq: &crate::http::query::ParsedQuery,
    custom: Option<&CustomColormapLookup>,
) -> Result<Vec<u8>, TilerError> {
    let formula = pq.parse_color_formula()?;
    let rescales =
        cogzilla_tiler::mosaic::render_ops::paint_rescales(&pq.rescale, bands, selected.bands)?;
    Ok(cogzilla_tiler::mosaic::render_ops::paint_selected(
        selected,
        pixels,
        bands,
        &rescales,
        pq.colormap,
        custom,
        formula.as_ref(),
    ))
}

#[test]
fn a_pixel_selection_is_painted_by_rio_tilers_rules() {
    let pq = parse_query(None);
    let nan = f32::NAN;
    let grey = single((0.0, 255.0), ColormapName::Grayscale);
    assert_eq!(
        paint_selected_from_pq(selected(1, &[33.0, 244.0, nan]), 3, &grey, &pq, None).unwrap(),
        [33, 33, 33, 255, 244, 244, 244, 255, 0, 0, 0, 0]
    );
    assert_eq!(
        paint_selected_from_pq(
            selected(1, &[0.3]),
            1,
            &single((0.0, 0.3), ColormapName::Grayscale),
            &pq,
            None
        )
        .unwrap(),
        [255, 255, 255, 255]
    );
    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    assert_eq!(
        paint_selected_from_pq(
            selected(3, &[10.0, nan, nan, 20.0, 20.0, nan, 30.0, nan, nan]),
            3,
            &rgb,
            &pq,
            None
        )
        .unwrap(),
        [10, 20, 30, 255, 0, 20, 0, 255, 0, 0, 0, 0]
    );
    // Non-finite samples (±Inf) are treated as transparent nodata (#2785).
    assert_eq!(
        paint_selected_from_pq(
            selected(1, &[f32::INFINITY, f32::NEG_INFINITY]),
            2,
            &grey,
            &pq,
            None
        )
        .unwrap(),
        [0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        paint_selected_from_pq(
            selected(1, &[2.0, 3.0, 4.0]),
            3,
            &single((3.0, 3.0), ColormapName::Grayscale),
            &pq,
            None
        )
        .unwrap(),
        [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]
    );
}

#[test]
fn a_pixel_selection_keeps_the_colour_maps_a_raster_or_a_request_brings() {
    let pq = parse_query(None);
    let grey = single((0.0, 255.0), ColormapName::Grayscale);
    let values = selected(1, &[1.0, 2.0, 7.0, f32::NAN, 300.0]);
    let mut palette = vec![[0u8; 4]; 256];
    palette[1] = [10, 20, 30, 255];
    palette[2] = [40, 50, 60, 128];
    let own = CustomColormapLookup::from_rgba_palette(&palette);
    let rgba = paint_selected_from_pq(values.clone(), 5, &grey, &pq, Some(&own)).unwrap();
    assert_eq!(
        (&rgba[..8], &rgba[8..]),
        (&[10, 20, 30, 255, 40, 50, 60, 128][..], &[0u8; 12][..])
    );

    let classes = CustomColormapLookup::from_json(
        r##"{"1": [1, 2, 3, 200], "300": "#ff0000"}"##,
        cogzilla_kernel::colormap::JsonKind::Discrete,
        ColormapKeys::Raw,
    )
    .unwrap()
    .unwrap();
    let rgba = paint_selected_from_pq(values.clone(), 5, &grey, &pq, Some(&classes)).unwrap();
    assert_eq!(
        (&rgba[..4], &rgba[4..16], &rgba[16..]),
        (&[1, 2, 3, 200][..], &[0u8; 12][..], &[255, 0, 0, 255][..])
    );

    let spans = CustomColormapLookup::from_json(
        "[[[0, 5], [9, 9, 9, 255]], [[5, 10], [7, 7, 7, 255]]]",
        cogzilla_kernel::colormap::JsonKind::Discrete,
        ColormapKeys::Raw,
    )
    .unwrap()
    .unwrap();
    let rgba = paint_selected_from_pq(values, 5, &grey, &pq, Some(&spans)).unwrap();
    assert_eq!(
        (&rgba[..12], &rgba[12..]),
        (
            &[9, 9, 9, 255, 9, 9, 9, 255, 7, 7, 7, 255][..],
            &[0u8; 8][..]
        )
    );

    let ramp = CustomColormapLookup::from_json(
        r#"{"0": [0, 0, 0, 255], "255": [255, 255, 255, 255]}"#,
        cogzilla_kernel::colormap::JsonKind::Linear(ColormapSpace::Srgb),
        ColormapKeys::Rescaled,
    )
    .unwrap()
    .unwrap();
    let rgba = paint_selected_from_pq(
        selected(1, &[0.0, 50.0, 100.0]),
        3,
        &single((0.0, 100.0), ColormapName::Grayscale),
        &pq,
        Some(&ramp),
    )
    .unwrap();
    assert_eq!([rgba[0], rgba[8]], [0, 255]);
    assert!((126..=128).contains(&rgba[4]), "{}", rgba[4]);

    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    assert_eq!(
        paint_selected_from_pq(selected(3, &[1.0, 2.0, 3.0]), 1, &rgb, &pq, Some(&own)).unwrap(),
        [1, 2, 3, 255]
    );
}

#[test]
fn an_array_asked_with_a_rescale_is_the_pictures_bytes() {
    let f32_npy = |values: &[f32], mask: bool| {
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
            Bytes::from(raw),
            values.len() / 2,
            1,
            2,
            mask,
        )
    };
    let body = |npy: &[u8]| npy[10 + usize::from(u16::from_le_bytes([npy[8], npy[9]]))..].to_vec();
    let shown = |q: &str, npy: &[u8]| {
        shown_array(&parse_query(Some(q)), None, npy)
            .unwrap()
            .unwrap()
    };

    let grey = shown("rescale=0,100", &f32_npy(&[50.0, f32::NAN], true));
    let hdr = std::str::from_utf8(&grey[10..80]).unwrap();
    assert!(hdr.contains("'descr': '|u1'") && hdr.contains("'shape': (2, 1, 2)"));
    assert_eq!(body(&grey), [127, 0, 255, 0]);

    let mapped = shown(
        "rescale=0,100&colormap_name=viridis",
        &f32_npy(&[50.0, f32::NAN], true),
    );
    let rgb = ColormapName::Viridis.lut().rgb()[127];
    assert_eq!(body(&mapped), [rgb[0], 0, rgb[1], 0, rgb[2], 0, 255, 0]);

    let bare = shown(
        "rescale=0,100&return_mask=false",
        &f32_npy(&[50.0, 100.0], false),
    );
    assert_eq!(body(&bare), [127, 255]);

    let two = shown(
        "rescale=0,100&rescale=0,200",
        &f32_npy(&[50.0, f32::NAN, 100.0, 200.0], true),
    );
    assert!(
        std::str::from_utf8(&two[10..80])
            .unwrap()
            .contains("'shape': (3, 1, 2)")
    );
    assert_eq!(body(&two), [127, 0, 127, 255, 255, 255]);

    let four = shown(
        "rescale=0,100",
        &f32_npy(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], true),
    );
    assert!(
        std::str::from_utf8(&four[10..80])
            .unwrap()
            .contains("'shape': (5, 1, 2)")
    );
    assert_eq!(body(&four).len(), 10);

    let pq_ae = parse_query(Some("assets=red|expression=b1*2&rescale=0,100"));
    assert!(matches!(
        array_asked(&pq_ae, Some(&"tile.npy")),
        Some(ArrayAsked::Shown(_))
    ));
    assert!(
        shown_array(&parse_query(Some("rescale=0,100")), None, b"not an array")
            .unwrap()
            .is_none()
    );
}

#[test]
fn a_pixel_selection_keeps_a_range_given_upside_down() {
    let pq = parse_query(None);
    assert_eq!(
        paint_selected_from_pq(
            selected(1, &[0.0, 51.0, 255.0, f32::NAN]),
            4,
            &single((255.0, 0.0), ColormapName::Grayscale),
            &pq,
            None
        )
        .unwrap(),
        [
            255, 255, 255, 255, 204, 204, 204, 255, 0, 0, 0, 255, 0, 0, 0, 0
        ]
    );
    assert_eq!(
        paint_selected_from_pq(
            selected(1, &[0.0]),
            1,
            &single((255.0, 0.0), ColormapName::Viridis),
            &pq,
            None
        )
        .unwrap()[..3],
        ColormapName::Viridis.lut().rgb()[255]
    );
    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0, 100.0, 0.0],
        rescale_max: [100.0, 0.0, 100.0],
    };
    assert_eq!(
        paint_selected_from_pq(selected(3, &[20.0, 20.0, 20.0]), 1, &rgb, &pq, None).unwrap(),
        [51, 204, 51, 255]
    );
}

#[test]
fn a_pixel_selection_paints_whatever_bands_the_request_leaves() {
    let pq = parse_query(None);
    let prog = || ExprProgram::compile("b1").unwrap();
    let math = RenderStyle::ExprRgb {
        progs: [prog(), prog(), prog()],
        rescale_min: [0.0; 3],
        rescale_max: [100.0, 200.0, 400.0],
    };
    assert_eq!(
        paint_selected_from_pq(selected(3, &[100.0, 100.0, 100.0]), 1, &math, &pq, None).unwrap(),
        [255, 127, 63, 255]
    );
    let terrain = RenderStyle::Terrain {
        band_1based: 1,
        algorithm: DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        math: None,
    };
    assert_eq!(
        paint_selected_from_pq(selected(3, &[128.0, 7.0, 255.0]), 1, &terrain, &pq, None).unwrap(),
        [128, 7, 255, 255]
    );
    let four = RenderStyle::MultiBand {
        bands_1based: vec![1, 2, 3, 4],
    };
    assert_eq!(
        paint_selected_from_pq(selected(4, &[1.0, 2.0, 3.0, 4.0]), 1, &four, &pq, None).unwrap(),
        [1, 2, 3, 255]
    );
    let two = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };
    assert_eq!(
        paint_selected_from_pq(
            selected(2, &[64.0, 200.0]),
            1,
            &two,
            &parse_query(Some("colormap_name=viridis")),
            None
        )
        .unwrap()[..3],
        ColormapName::Viridis.lut().rgb()[64]
    );
    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [4000.0; 3],
    };
    assert_eq!(
        paint_selected_from_pq(selected(1, &[2.0]), 1, &rgb, &pq, None).unwrap(),
        [2, 2, 2, 255]
    );
    assert_eq!(
        paint_selected_from_pq(
            selected(3, &[1.0, 2.0, 3.0]),
            1,
            &single((0.0, 4000.0), ColormapName::Viridis),
            &pq,
            None
        )
        .unwrap(),
        [1, 2, 3, 255]
    );
}

#[test]
fn a_pixel_selection_takes_a_colour_formula_before_the_colour_map() {
    let pq = parse_query(Some("color_formula=gamma%20rgb%202"));
    let formula = ColorFormula::parse("gamma rgb 2").unwrap();
    let levels = paint::formula_levels(&formula);
    assert_ne!(levels[64], 64);

    let rgba = paint_selected_from_pq(
        selected(1, &[64.0, f32::NAN]),
        2,
        &single((0.0, 255.0), ColormapName::Viridis),
        &pq,
        None,
    )
    .unwrap();
    assert_eq!(
        (&rgba[..3], &rgba[3..]),
        (
            &ColormapName::Viridis.lut().rgb()[usize::from(levels[64])][..],
            &[255, 0, 0, 0, 0][..]
        )
    );
    assert_eq!(
        paint_selected_from_pq(
            selected(1, &[64.0]),
            1,
            &single((0.0, 255.0), ColormapName::Grayscale),
            &pq,
            None
        )
        .unwrap(),
        [levels[64], levels[64], levels[64], 255]
    );

    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    assert_eq!(
        paint_selected_from_pq(selected(3, &[64.0, 0.0, 255.0]), 1, &rgb, &pq, None).unwrap(),
        [levels[64], 0, 255, 255]
    );

    let classes = CustomColormapLookup::from_json(
        r#"{"64": [1, 2, 3, 255]}"#,
        cogzilla_kernel::colormap::JsonKind::Discrete,
        ColormapKeys::Raw,
    )
    .unwrap()
    .unwrap();
    let rgba = paint_selected_from_pq(
        selected(1, &[64.0]),
        1,
        &single((0.0, 255.0), ColormapName::Grayscale),
        &pq,
        Some(&classes),
    )
    .unwrap();
    let mut px = [[1u8, 2, 3, 255]];
    formula.apply_rgba(&mut px, cogzilla_kernel::color_formula::Transparent::Skip);
    let mapped = px[0];
    assert_ne!(mapped, [1, 2, 3, 255]);
    assert_eq!(rgba, mapped);

    let bad = parse_query(Some("color_formula=nonsense"));
    assert!(matches!(
        paint_selected_from_pq(
            selected(1, &[1.0]),
            1,
            &single((0.0, 255.0), ColormapName::Grayscale),
            &bad,
            None
        ),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn a_painted_pixel_selection_is_encoded_as_any_other_picture() {
    let rgba = paint_selected_from_pq(
        selected(1, &[33.0, f32::NAN, 200.0, 90.0]),
        4,
        &single((0.0, 255.0), ColormapName::Grayscale),
        &parse_query(None),
        None,
    )
    .unwrap();
    assert_eq!(
        encode_rgba_output(2, 2, &rgba, OutputFormat::RawRgba, true).as_ref(),
        rgba.as_slice()
    );
    let png = encode_rgba_output(2, 2, &rgba, OutputFormat::Png, true);
    let unmasked = encode_rgba_output(2, 2, &rgba, OutputFormat::Png, false);
    assert_eq!(png[..8], [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
    assert_eq!(unmasked[..8], png[..8]);
    assert_ne!(unmasked, png, "return_mask=false leaves the mask out");
    assert_eq!(
        encode_rgba_output(2, 2, &rgba, OutputFormat::Jpeg { quality: 75 }, true)[..2],
        [0xff, 0xd8]
    );
}

#[test]
fn unrescaled_uint16_png_emits_16_bit_png_and_clamps_overshoot() {
    use cogzilla_tiler::SampleType as T;
    let (pq_plain, pq_rescaled, pq_cmap, pq_no_mask) = (
        parse_query(None),
        parse_query(Some("rescale=0,1000")),
        parse_query(Some("colormap_name=viridis")),
        parse_query(Some("return_mask=false")),
    );
    let s1 = single((0.0, 65535.0), ColormapName::Grayscale);
    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [65535.0; 3],
    };
    let two_b = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };
    let four_b = RenderStyle::MultiBand {
        bands_1based: vec![1, 2, 3, 4],
    };
    for (pq, br, st, want) in [
        (&pq_plain, &s1, T::Uint16, true),
        (&pq_plain, &rgb, T::Uint16, true),
        (&pq_plain, &two_b, T::Uint16, false),
        (&pq_no_mask, &two_b, T::Uint16, false),
        (&pq_no_mask, &four_b, T::Uint16, false),
        (&pq_plain, &s1, T::Uint8, false),
        (&pq_rescaled, &s1, T::Uint16, false),
        (&pq_cmap, &s1, T::Uint16, false),
    ] {
        assert_eq!(
            wants_u16_png(OutputFormat::Png, "image/png", pq, None, br, st),
            want
        );
    }

    let raw: Vec<u8> = [-1.0f32, 123.6, 70000.0, f32::NAN]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let (png, ct) = cogzilla_tiler::output::finalize::finalize_staged(
        cogzilla_tiler::output::finalize::StagedInput::RawF32 {
            bytes: Bytes::from(raw),
            width: 4,
            height: 1,
        },
        cogzilla_tiler::output::finalize::FinalDestination::Png16 { return_mask: true },
    )
    .unwrap();
    assert_eq!(ct, "image/png");
    assert_eq!(
        (&png[..8], png[24], png[25]),
        (&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a][..], 16, 4)
    );
    let (mut idat, mut pos) = (Vec::new(), 8usize);
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        if &png[pos + 4..pos + 8] == b"IDAT" {
            idat.extend_from_slice(&png[pos + 8..pos + 8 + len]);
        }
        pos += 12 + len;
    }
    let mut scanline = vec![0u8; 17];
    assert_eq!(
        libdeflater::Decompressor::new()
            .zlib_decompress(&idat, &mut scanline)
            .unwrap(),
        17
    );
    assert_eq!(scanline[0], 0);
    let decoded: Vec<(u16, u16)> = scanline[1..]
        .chunks_exact(4)
        .map(|c| {
            (
                u16::from_be_bytes([c[0], c[1]]),
                u16::from_be_bytes([c[2], c[3]]),
            )
        })
        .collect();
    assert_eq!(
        decoded,
        vec![(0, 65535), (124, 65535), (65535, 65535), (0, 0)]
    );

    let res = build_tile_request_for_tms(
        None,
        &parse_query(Some("bidx=1&bidx=2")),
        &TileRequestParams {
            tile: TileCoord::new(0, 0, 0),
            scale_opt: None,
            ext_opt: Some("png"),
            default_bands: 2,
            sample_type: T::Uint16,
        },
        "WebMercatorQuad",
        None,
        false,
    );
    assert!(
        matches!(res, Err(TilerError::BadRequest(_))),
        "got: {res:?}"
    );
}

#[test]
fn pixel_selection_names_keep_their_aliases_and_any_case() {
    for (name, method) in [
        ("first", Selection::First),
        ("highest", Selection::Highest),
        ("Highest", Selection::Highest),
        ("lowest", Selection::Lowest),
        ("mean", Selection::Mean),
        ("median", Selection::Median),
        ("stdev", Selection::Stdev),
        ("std", Selection::Stdev),
        ("STD", Selection::Stdev),
        ("StDev", Selection::Stdev),
        ("count", Selection::Count),
        ("LastBandLow", Selection::LastBandLow),
        ("LASTBANDHIGH", Selection::LastBandHigh),
        ("p10", Selection::Percentile(10)),
        ("p20", Selection::Percentile(20)),
        ("p25", Selection::Percentile(25)),
        ("p50", Selection::Median),
        ("p75", Selection::Percentile(75)),
        ("p90", Selection::Percentile(90)),
        ("percentile_25", Selection::Percentile(25)),
        ("PERCENTILE_50", Selection::Median),
        ("iqr", Selection::Iqr),
        ("IQR", Selection::Iqr),
        ("medoid", Selection::Medoid),
        ("MEDOID", Selection::Medoid),
        ("quality_high", Selection::QualityHigh),
        ("qualityhigh", Selection::QualityHigh),
        ("quality_low", Selection::QualityLow),
        ("qualitylow", Selection::QualityLow),
    ] {
        assert_eq!(parse_pixel_selection(name), Some(method), "{name}");
        let pq = parse_query(Some(&format!("pixel_selection={name}")));
        assert_eq!(pq.pixel_selection, method, "{name}");
        assert!(pq.errors.is_empty(), "{name}: {:?}", pq.errors);
    }
    assert_eq!(parse_query(None).pixel_selection, Selection::First);
    for name in [
        "sum",
        "",
        "stddev",
        "last",
        "p0",
        "p100",
        "percentile_0",
        "percentile_100",
        "p-5",
    ] {
        assert_eq!(parse_pixel_selection(name), None, "{name}");
    }
    let ps_errors = parse_query(Some("pixel_selection=sum")).errors;
    assert_eq!(ps_errors.len(), 1);
    assert_eq!(ps_errors[0].param_name(), Some("pixel_selection"));
    assert_eq!(
        ps_errors[0].kind,
        crate::http::query::QueryErrorKind::UnsupportedPixelSelection
    );
    assert_eq!(
        ps_errors[0].message,
        "unsupported pixel_selection 'sum' (expected first, highest, lowest, mean, median, stdev, count, lastbandlow, lastbandhigh, iqr, medoid, quality_high, quality_low, p1..p99, or percentile_1..percentile_99)"
    );
}

#[test]
fn mean_and_median_are_cast_back_only_for_a_raster_s_own_whole_numbers() {
    use cogzilla_tiler::SampleType as T;
    let s = single((0.0, 255.0), ColormapName::Grayscale);
    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    let multi = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };
    for bands in [&s, &rgb, &multi] {
        for kind in [T::Uint8, T::Int8, T::Uint16, T::Int16, T::Uint32, T::Int32] {
            assert!(
                reads_whole_numbers(false, bands, kind) && !reads_whole_numbers(true, bands, kind),
                "{bands:?} {kind:?}"
            );
        }
        for kind in [T::Float32, T::Float64] {
            assert!(
                !reads_whole_numbers(false, bands, kind),
                "{bands:?} {kind:?}"
            );
        }
    }
    let math = build_render_style(&parse_query(Some("expression=b1/2")), 1, T::Uint8).unwrap();
    assert!(!reads_whole_numbers(false, &math, T::Uint8));
}

#[test]
fn the_median_budget_is_64_mib_of_held_scenes() {
    assert_eq!(MAX_MEDIAN_BUFFER_BYTES, 64 * 1024 * 1024);
    assert!(
        Fold::<f32>::held_bytes(Selection::Median, 64, 3, 256 * 256) <= MAX_MEDIAN_BUFFER_BYTES
    );
    assert!(
        Fold::<f32>::held_bytes(Selection::Median, 1, 3, 2048 * 2048) <= MAX_MEDIAN_BUFFER_BYTES
    );
    assert!(
        Fold::<f32>::held_bytes(Selection::Median, 2, 3, 2048 * 2048) > MAX_MEDIAN_BUFFER_BYTES
    );
    assert_eq!(
        Fold::<f32>::held_bytes(Selection::Mean, 64, 3, 2048 * 2048),
        0
    );
}

#[test]
fn colormap_param_sets_explicit_for_hillshade_and_stac_bbox_accepts_coord_crs() {
    let pq = parse_query(Some("algorithm=hillshade&colormap=terrain"));
    assert!(pq.colormap_explicit);
    match build_render_style(&pq, 1, cogzilla_tiler::SampleType::Float32).unwrap() {
        RenderStyle::Dem { colormap, .. } => {
            assert_eq!(colormap, "terrain".parse::<ColormapName>().unwrap())
        }
        other => panic!("expected RenderStyle::Dem, got {other:?}"),
    }
    assert!(
        validate_query(
            &["stac", "bbox", "0,0,1000,1000.png"],
            &parse_query(Some("url=foo.json&coord_crs=EPSG:3857"))
        )
        .is_ok()
    );
}

#[test]
fn xyz_bounds_and_http_error_status_mapping() {
    use cogzilla_tiler::SampleType as T;
    let pq = parse_query(None);
    assert_eq!(
        (pq.resample, pq.reproject, pq.colormap),
        (
            ResampleMode::Nearest,
            ResampleMode::Nearest,
            ColormapName::Grayscale
        )
    );

    for (x, y, crs84, ok) in [
        (3, 3, false, true),
        (4, 0, false, false),
        (0, 4, false, false),
        (7, 3, true, true),
        (8, 0, true, false),
        (0, 4, true, false),
    ] {
        let r = build_tile_request(
            None,
            &pq,
            &TileRequestParams {
                tile: TileCoord::new(2, x, y),
                scale_opt: None,
                ext_opt: Some("png"),
                default_bands: 3,
                sample_type: T::Uint8,
            },
            crs84,
            None,
        );
        if ok {
            assert!(r.is_ok());
        } else {
            assert!(matches!(r, Err(TilerError::OutOfBounds(_))));
        }
    }

    let pq_rp = parse_query(Some("resampling=bilinear&reproject=cubic"));
    assert!(
        pq_rp.errors.is_empty()
            && pq_rp.resample == ResampleMode::Bilinear
            && pq_rp.reproject == ResampleMode::Cubic
    );
    assert!(
        validate_query(
            &["cog", "tiles", "WebMercatorQuad", "0", "0", "0.png"],
            &pq_rp
        )
        .is_ok()
    );

    for (qs, want) in [
        (
            "expression=%28b1+-+b2%29+%2F+%28b1+%2B+b2%29",
            "(b1 - b2) / (b1 + b2)",
        ),
        ("expression=10+%2A+log10%28b1%29", "10 * log10(b1)"),
        ("expression=(b1-b2)/(b1+b2)", "(b1-b2)/(b1+b2)"),
    ] {
        assert_eq!(
            parse_query(Some(qs)).expr_raw.as_deref(),
            Some(want),
            "{qs}"
        );
    }

    let (y_p, sc_p, ext_o) = parse_y_scale_ext("1@2x").unwrap();
    assert_eq!((y_p, sc_p, ext_o), (1, Some(2), None));
    let (treq, ct) = build_tile_request(
        None,
        &parse_query(Some("format=webp")),
        &TileRequestParams {
            tile: TileCoord::new(2, 1, y_p),
            scale_opt: sc_p,
            ext_opt: ext_o,
            default_bands: 3,
            sample_type: T::Uint8,
        },
        false,
        None,
    )
    .unwrap();
    assert_eq!(ct, "image/webp");
    assert!(matches!(treq.format, OutputFormat::Webp { .. }));

    assert!(
        validate_query(
            &["cog", "WebMercatorQuad", "tilejson.json"],
            &parse_query(Some("minzoom=14&maxzoom=8"))
        )
        .is_err()
    );
    assert_eq!(default_rescale_for_dtype(T::Uint16, false), (0.0, 65535.0));
    assert_eq!(
        default_rescale_for_dtype(T::Int16, true),
        (-32768.0, 32767.0)
    );
    assert_eq!(
        aspect_preserving_dims([0.0, 0.0, 2.0, 1.0], 512),
        (512, 256)
    );
    assert_eq!(
        aspect_preserving_dims([0.0, 0.0, 1.0, 4.0], 512),
        (128, 512)
    );
    let hex_lut = CustomColormap::from_json(
        r##"{"0":"#112233","255":"#ff000080"}"##,
        cogzilla_kernel::colormap::JsonKind::Discrete,
    )
    .unwrap();
    assert_eq!(
        (hex_lut.color_at(0.0), hex_lut.color_at(255.0)),
        ([0x11, 0x22, 0x33, 0xff], [0xff, 0x00, 0x00, 0x80])
    );

    let pq_nd = parse_query(Some(
        "nodata=nan&rescale=[0,%201000]&algorithm_params=%7B%22z_exaggeration%22:2.5%7D",
    ));
    assert!(
        pq_nd.errors.is_empty()
            && pq_nd.nodata.unwrap().is_nan()
            && pq_nd.rescale == vec![RescaleSpec::Numeric(0.0, 1000.0)]
            && (pq_nd.z_factor - 2.5).abs() < 1e-6
    );

    let pq_cm = parse_query(Some(
        "colormap=%7B%220%22:[0,0,0,255]%7D&colormap_name=viridis",
    ));
    assert!(
        pq_cm.errors.is_empty()
            && pq_cm.custom_colormap_json.is_none()
            && pq_cm.colormap == "viridis".parse::<ColormapName>().unwrap()
    );

    let pq_tj = parse_query(Some("url=a.tif&minzoom=4&maxzoom=14&tile_format=webp"));
    assert!(
        pq_tj.errors.is_empty()
            && validate_query(&["cog", "WebMercatorQuad", "tilejson.json"], &pq_tj).is_ok()
    );
    assert!(
        validate_query(
            &["cog", "tiles", "WebMercatorQuad", "4", "0", "0.png"],
            &pq_tj
        )
        .is_err()
    );
    let mut tj =
        serde_json::json!({"minzoom": 0, "maxzoom": 10, "center": [0.0, 0.0, 0], "tiles": []});
    apply_tilejson_overrides(
        &mut tj,
        &pq_tj,
        "http://host",
        "cog",
        "WebMercatorQuad",
        "url=a.tif&minzoom=4&maxzoom=14&tile_format=webp",
    );
    assert_eq!(
        (
            &tj["minzoom"],
            &tj["maxzoom"],
            &tj["center"][2],
            &tj["tiles"][0]
        ),
        (
            &serde_json::json!(4),
            &serde_json::json!(14),
            &serde_json::json!(4),
            &serde_json::json!("http://host/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.webp?url=a.tif")
        )
    );

    // HTTP status mapping
    for (io_err, want) in [
        (
            cogzilla_tiler::IoError::HttpStatus {
                status: 404,
                url: "https://example.com/missing.tif".into(),
            },
            StatusCode::NOT_FOUND,
        ),
        (
            cogzilla_tiler::IoError::Fs(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "missing",
            )),
            StatusCode::NOT_FOUND,
        ),
        (
            cogzilla_tiler::IoError::Tiff(cogzilla_tiff::TiffError::Corrupt("not a tiff")),
            StatusCode::BAD_REQUEST,
        ),
        (
            cogzilla_tiler::IoError::LimitExceeded {
                what: "source blocks per operation",
                limit: 512,
                actual: 513,
            },
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
        (
            cogzilla_tiler::IoError::Tiff(cogzilla_tiff::TiffError::UnsupportedPhotometric {
                code: 8,
                name: "CIELab",
            }),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            cogzilla_tiler::IoError::Tiff(
                cogzilla_tiff::TiffError::UnsupportedPredictorForSampleType {
                    predictor: 3,
                    predictor_name: "floating-point",
                    sample_type: "uint16 (16-bit unsigned integer)",
                },
            ),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            cogzilla_tiler::IoError::Tiff(cogzilla_tiff::TiffError::UnsupportedCompression(34712)),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            cogzilla_tiler::IoError::Tiff(cogzilla_tiff::TiffError::UnsupportedPredictor(99)),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            cogzilla_tiler::IoError::Tiff(cogzilla_tiff::TiffError::UnsupportedSampleFormat {
                format: 4,
                bits: 32,
            }),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            cogzilla_tiler::IoError::Tiff(cogzilla_tiff::TiffError::UnsupportedGcpGeoreferencing(
                2,
            )),
            StatusCode::NOT_IMPLEMENTED,
        ),
        (
            cogzilla_tiler::IoError::Codec(cogzilla_tiler::CodecError::Deflate(
                "corrupt deflate payload".into(),
            )),
            StatusCode::BAD_GATEWAY,
        ),
        (
            cogzilla_tiler::IoError::Codec(cogzilla_tiler::CodecError::OutputLimitExceeded {
                limit: 1024,
            }),
            StatusCode::BAD_GATEWAY,
        ),
        (
            cogzilla_tiler::IoError::Tiff(cogzilla_tiff::TiffError::Codec(
                cogzilla_tiler::CodecError::OutputLimitExceeded { limit: 1024 },
            )),
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
        (
            cogzilla_tiler::IoError::Fs(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "denied",
            )),
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
        (
            cogzilla_tiler::IoError::RangeNotSupported {
                url: "https://example.com/a.tif".into(),
            },
            StatusCode::BAD_GATEWAY,
        ),
        (
            cogzilla_tiler::IoError::ResponseTooLarge {
                limit: 1024,
                actual: Some(2048),
            },
            StatusCode::BAD_GATEWAY,
        ),
        (
            cogzilla_tiler::IoError::UpstreamTimeout("fetch deadline exceeded".into()),
            StatusCode::GATEWAY_TIMEOUT,
        ),
    ] {
        assert_eq!(
            error_to_http_response(&TilerError::Io(io_err)).status(),
            want
        );
    }
    assert_eq!(
        zarr::zarr_error_status(&cogzilla_zarr::ZarrError::UnsupportedCodec {
            chunk_key: "0.0".into(),
            codec: "jpeg2000".into(),
            supported: "gzip, zstd"
        }),
        StatusCode::NOT_IMPLEMENTED
    );

    // AlgorithmFactory JSON responses (/algorithms and /algorithms/{id})
    let algs = list_algorithms_json("http://localhost:8080");
    let list = algs["algorithms"].as_array().unwrap();
    assert_eq!(
        (list.len(), &list[0]["id"], &list[0]["links"][0]["href"]),
        (
            41,
            &serde_json::json!("hillshade"),
            &serde_json::json!("http://localhost:8080/algorithms/hillshade")
        )
    );
    for (id, title) in [
        ("hillshade", "Hillshade"),
        ("isobands", "Filled Isobands"),
        ("polygonize", "Discrete Polygonize"),
        ("multidirectional_hillshade", "Multidirectional Hillshade"),
        ("shaded_relief", "Shaded Relief"),
        ("svf", "Sky-View Factor"),
        ("openness", "Topographic Openness"),
        ("shadows", "Solar Cast Shadows"),
        ("contours", "Contours"),
        ("curvature", "Surface Curvature"),
        ("pansharpen", "Pansharpening"),
        ("normalizedIndex", "Normalized Difference Index"),
        ("grayscale", "Transform a RGB Image to Grayscale"),
        ("bitonal", "Transform an Image to Bitonal"),
    ] {
        assert_eq!(get_algorithm_json(id).unwrap()["title"], title, "{id}");
    }
    let sr = get_algorithm_json("shaded_relief").unwrap();
    assert_eq!(
        (
            &sr["outputs"]["nbands"],
            &sr["outputs"]["dtype"],
            &sr["parameters"]["multidirectional"]["type"],
            &sr["parameters"]["blend_intensity"]["default"],
            &sr["parameters"]["cast_shadows"]["default"],
            &sr["parameters"]["ambient_svf"]["default"],
            &sr["parameters"]["shadow_radius"]["default"]
        ),
        (
            &serde_json::json!(3),
            &serde_json::json!("uint8"),
            &serde_json::json!("boolean"),
            &serde_json::json!(0.6),
            &serde_json::json!(false),
            &serde_json::json!(0.0),
            &serde_json::json!(32)
        )
    );
    let svf = get_algorithm_json("svf").unwrap();
    assert_eq!(
        (
            &svf["outputs"]["dtype"],
            &svf["parameters"]["radius"]["default"],
            &svf["parameters"]["radius"]["maximum"],
            &svf["parameters"]["directions"]["default"]
        ),
        (
            &serde_json::json!("float32"),
            &serde_json::json!(32),
            &serde_json::json!(64),
            &serde_json::json!(8)
        )
    );
    assert_eq!(
        (
            &get_algorithm_json("openness").unwrap()["outputs"]["dtype"],
            &get_algorithm_json("openness").unwrap()["parameters"]["kind"]["default"]
        ),
        (
            &serde_json::json!("float32"),
            &serde_json::json!("positive")
        )
    );
    let shd = get_algorithm_json("shadows").unwrap();
    assert_eq!(
        (
            &shd["outputs"]["dtype"],
            &shd["parameters"]["azimuth"]["default"],
            &shd["parameters"]["altitude"]["default"],
            &shd["parameters"]["penumbra_deg"]["default"]
        ),
        (
            &serde_json::json!("float32"),
            &serde_json::json!(315.0),
            &serde_json::json!(25.0),
            &serde_json::json!(0.53)
        )
    );
    for alg_name in ["svf", "openness", "shadows"] {
        let pq_alg = parse_query(Some(&format!("algorithm={alg_name}")));
        let req_alg = build_render_style(&pq_alg, 1, T::Float32).unwrap();
        assert!(wants_f32_geotiff(
            GEOTIFF_CONTENT_TYPE,
            &pq_alg,
            None,
            &req_alg,
            T::Float32
        ));
    }
    let sr_pq = parse_query(Some(
        "algorithm=shaded_relief&rescale=0,4400&colormap_name=terrain",
    ));
    assert!(matches!(
        array_asked(&sr_pq, Some(&"tile.npy")),
        Some(ArrayAsked::Typed(..))
    ));
    assert_eq!(
        array_type::ArrayRule::of(&sr_pq)
            .unwrap()
            .kind(&[T::Float32], None),
        Some(T::Uint8)
    );
    assert!(!wants_f32_geotiff(
        GEOTIFF_CONTENT_TYPE,
        &parse_query(Some("algorithm=shaded_relief")),
        None,
        &build_render_style(&sr_pq, 1, T::Float32).unwrap(),
        T::Float32
    ));
    assert_eq!(
        (
            &get_algorithm_json("curvature").unwrap()["outputs"]["dtype"],
            &get_algorithm_json("curvature").unwrap()["parameters"]["kind"]["default"]
        ),
        (&serde_json::json!("float32"), &serde_json::json!("mean"))
    );
    assert_eq!(
        (
            &get_algorithm_json("tri").unwrap()["outputs"]["dtype"],
            &get_algorithm_json("roughness").unwrap()["outputs"]["min"]
        ),
        (&serde_json::json!("float32"), &serde_json::json!([0.0]))
    );
    assert_eq!(
        (
            &get_algorithm_json("tpi").unwrap()["parameters"]["radius"]["default"],
            &get_algorithm_json("tpi").unwrap()["parameters"]["radius"]["maximum"]
        ),
        (&serde_json::json!(1), &serde_json::json!(32))
    );
    assert_eq!(
        (
            &get_algorithm_json("hillshade").unwrap()["inputs"]["nbands"],
            &get_algorithm_json("hillshade").unwrap()["outputs"]["dtype"]
        ),
        (&serde_json::json!(1), &serde_json::json!("uint8"))
    );
    assert!(matches!(
        get_algorithm_json("nonexistent"),
        Err(cogzilla_tiler::TilerError::NotFound(_))
    ));

    // WMTSCapabilities.xml & colormap PNG & WMS
    let xml = build_wmts_capabilities(
        "WebMercatorQuad",
        8,
        10,
        &WmtsParams {
            host: "http://localhost:8080",
            family: "cog",
            title: "Test & <Layer>",
            bounds: [-122.7, 37.7, -122.5, 37.8],
            tile_format: "webp",
            tile_scale: 2,
            tile_query: "url=https://ex.com/a.tif&rescale=0,100",
            capabilities_query: "url=https://ex.com/a.tif&rescale=0,100&tile_format=webp&tile_scale=2",
            use_epsg: false,
            layer_identifier: None,
        },
    );
    for needle in [
        "xmlns=\"http://www.opengis.net/wmts/1.0\"",
        "Test &amp; &lt;Layer&gt;",
        "http://localhost:8080/cog/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}@2x.webp?url=https://ex.com/a.tif&amp;rescale=0,100",
        "<TileWidth>512</TileWidth>",
        "<ows:Identifier>8</ows:Identifier>",
        "<ows:Identifier>10</ows:Identifier>",
    ] {
        assert!(xml.contains(needle), "missing {needle}");
    }
    let vpng = get_colormap_image("viridis", OutputFormat::Png, true, None, None).unwrap();
    let sized =
        get_colormap_image("viridis", OutputFormat::Png, false, Some(128), Some(16)).unwrap();
    assert_eq!(
        (&sized[16..20], &sized[20..24]),
        (&128u32.to_be_bytes()[..], &16u32.to_be_bytes()[..])
    );
    assert_eq!(
        (
            &vpng[0..8],
            u32::from_be_bytes([vpng[16], vpng[17], vpng[18], vpng[19]]),
            u32::from_be_bytes([vpng[20], vpng[21], vpng[22], vpng[23]])
        ),
        (&b"\x89PNG\r\n\x1a\n"[..], 20, 256)
    );

    let pq_wh = parse_query(Some("url=a.tif&width=320&height=240"));
    assert!(
        validate_query(&["cog", "preview.png"], &pq_wh).is_ok()
            && validate_query(&["cog", "preview", "256x256.png"], &pq_wh).is_err()
    );
    assert_eq!(
        (
            resolve_query_dims(512, 256, Some(200), None),
            resolve_query_dims(512, 256, None, Some(100)),
            resolve_query_dims_f64(204.8, 16.64, None, Some(32))
        ),
        ((200, 100), (200, 100), (394, 32))
    );
    let pq_ori = parse_query(Some("f=png&orientation=vertical"));
    assert!(
        validate_query(&["colorMaps", "viridis"], &pq_ori).is_ok()
            && validate_query(&["cog", "info"], &pq_ori).is_err()
    );

    let pq_wmts = parse_query(Some(
        "url=a.tif&minzoom=4&maxzoom=12&tile_format=png&tile_scale=2",
    ));
    assert!(
        validate_query(
            &["cog", "WebMercatorQuad", "WMTSCapabilities.xml"],
            &pq_wmts
        )
        .is_ok()
    );
    let pq_wms = parse_query(Some(
        "url=https://example.com/a.tif&SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=CRS:84&BBOX=-123,37,-122,38&WIDTH=256&HEIGHT=256&FORMAT=image/png",
    ));
    assert!(pq_wms.errors.is_empty() && validate_query(&["cog", "wms"], &pq_wms).is_ok());
    assert_eq!(parse_coord_crs_with_epsg("CRS:84").unwrap().1, 4326);
    assert!(
        parse_wms_format(Some("image/png"), None, 85).is_ok()
            && parse_wms_format(Some("image/tiff"), None, 85).is_ok()
            && parse_wms_format(Some("IMAGE/PNG"), None, 85).is_ok()
            && parse_wms_format(Some("image/gif"), None, 85).is_err()
    );
    let cap = build_wms_capabilities(
        "https://example.com",
        "url=https://example.com/a.tif&SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0",
        [-123.0, 37.0, -122.0, 38.0],
        Some(WmsNativeCrs {
            epsg: 32610,
            bounds: [500000.0, 4150000.0, 561440.0, 4211440.0],
            latitude_first: false,
        }),
        WmsVersion::V1_3_0,
    );
    assert!(cap.contains("<WMS_Capabilities version=\"1.3.0\"") && cap.contains("<CRS>EPSG:32610</CRS>") && cap.contains("<BoundingBox CRS=\"EPSG:4326\" minx=\"37\" miny=\"-123\" maxx=\"38\" maxy=\"-122\"/>") && cap.contains("xlink:href=\"https://example.com/cog/wms?url=https://example.com/a.tif&amp;\"") && !cap.contains("REQUEST=GetCapabilities"));
    for (asked, answered) in [
        (None, WmsVersion::V1_3_0),
        (Some("1.3.0"), WmsVersion::V1_3_0),
        (Some("1.1.1"), WmsVersion::V1_1_1),
        (Some("1.2"), WmsVersion::V1_1_1),
        (Some("1.0.0"), WmsVersion::V1_1_1),
        (Some("1.4.0"), WmsVersion::V1_3_0),
        (Some(" "), WmsVersion::V1_3_0),
    ] {
        assert_eq!(negotiate_wms_version(asked).unwrap(), answered, "{asked:?}");
    }
    assert!(
        negotiate_wms_version(Some("1.x")).is_err()
            && negotiate_wms_version(Some("1.1.1.1")).is_err()
    );
    // A geographic EPSG CRS is latitude first in WMS 1.3.0 and longitude first in WMS 1.1.1.
    let nad83 = Some(WmsNativeCrs {
        epsg: 4269,
        bounds: [-100.0, 39.0, -99.0, 40.0],
        latitude_first: true,
    });
    let cap_130 = build_wms_capabilities(
        "https://example.com",
        "url=a.tif",
        [-100.0, 39.0, -99.0, 40.0],
        nad83,
        WmsVersion::V1_3_0,
    );
    let cap_111 = build_wms_capabilities(
        "https://example.com",
        "url=a.tif",
        [-100.0, 39.0, -99.0, 40.0],
        nad83,
        WmsVersion::V1_1_1,
    );
    assert!(
        cap_130.contains(
            "<BoundingBox CRS=\"EPSG:4269\" minx=\"39\" miny=\"-100\" maxx=\"40\" maxy=\"-99\"/>"
        ),
        "{cap_130}"
    );
    assert!(cap_111.contains("<WMT_MS_Capabilities version=\"1.1.1\">") && cap_111.contains("<BoundingBox SRS=\"EPSG:4269\" minx=\"-100\" miny=\"39\" maxx=\"-99\" maxy=\"40\"/>") && !cap_111.contains("CRS"), "{cap_111}");
    assert!(
        validate_query(
            &["mosaicjson", "WorldCRS84Quad", "WMTSCapabilities.xml"],
            &pq_wmts
        )
        .is_ok()
            && validate_query(&["mosaicjson", "NotATms", "WMTSCapabilities.xml"], &pq_wmts)
                .is_err()
    );
}

#[test]
fn geospatial_bounds_reproject_and_user_defined_crs_parity() {
    use cogzilla_tiler::CrsModel;
    // 1. reproject_wgs84_bounds includes interior points for UTM31, NZTM, LAEA
    for (epsg, bbox, lon, lat) in [
        (32631, [-180.0, -85.0, 180.0, 85.0], 12.5, 41.9),
        (2193, [-180.0, -85.0, 180.0, 85.0], 170.5, -43.5),
        (3035, [-180.0, -90.0, 180.0, 90.0], 13.4, 52.5),
    ] {
        let crs = CrsModel::from_epsg(epsg).unwrap();
        let b = reproject_wgs84_bounds(bbox, &crs).unwrap();
        let (x, y) = crs.from_lonlat_deg(lon, lat);
        assert!(
            x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3],
            "EPSG:{epsg} ({x},{y}) outside {b:?}"
        );
    }

    // 2. cog_standard_epsg: user-defined (32767) -> None, standard projected -> Some(32610), geographic -> Some(4326)
    let mut gk = {
        let mut gk = cogzilla_tiff::GeoKeys::default();
        gk.model_type = Some(1);
        gk.projected_cs_type = Some(32767);
        gk.geographic_type = Some(4326);
        gk
    };
    assert_eq!(cog_standard_epsg(&gk), None);
    gk.projected_cs_type = Some(32610);
    assert_eq!(cog_standard_epsg(&gk), Some(32610));
    assert_eq!(
        cog_standard_epsg(&{
            let mut gk = cogzilla_tiff::GeoKeys::default();
            gk.model_type = Some(2);
            gk.geographic_type = Some(4326);
            gk
        }),
        Some(4326)
    );

    // 3. GEOTIFF_CONTENT_TYPE matches parse_ext_format("tif", ...)
    assert_eq!(
        parse_ext_format("tif", None, 85).unwrap().1,
        GEOTIFF_CONTENT_TYPE
    );

    // 4. PolygonMask::check_work_budget rejects O(W*H*V) DoS payloads
    let ring: Vec<serde_json::Value> = (0..10_000)
        .map(|i| {
            let a = (i as f64) * std::f64::consts::TAU / 10_000.0;
            serde_json::json!([a.cos(), a.sin()])
        })
        .collect();
    let (pm, _) =
        PolygonMask::from_geojson(&serde_json::json!({"type": "Polygon", "coordinates": [ring]}))
            .unwrap();
    assert!(pm.check_work_budget(256 * 256).is_err() && pm.check_work_budget(64 * 64).is_ok());

    // 5-10. Per-asset bidx, linear_unit_metres, resolve_bbox_dst_crs, form exprs, resolve_zoom_range, WMTS tif, map.html
    let pq_ab = parse_query(Some("assets=visual|bidx=2&assets=nir&asset_as_band=true"));
    assert!(
        pq_ab.assets == ["visual", "nir"]
            && pq_ab.bidx.is_empty()
            && pq_ab.asset_bidx == [("visual".to_string(), vec![2])]
            && pq_ab.asset_as_band
    );
    assert!(
        (CrsModel::from_epsg(2227).unwrap().linear_unit().metres() - 1200.0 / 3937.0).abs() < 1e-6
    );
    assert!((CrsModel::from_epsg(32610).unwrap().linear_unit().metres() - 1.0).abs() < 1e-9);
    assert_eq!(
        resolve_bbox_dst_crs(&parse_query(Some("url=a.tif&coord_crs=EPSG:32610"))).map(|(_, e)| e),
        Some(32610)
    );
    assert_eq!(
        parse_query(Some("expression=b1+%3E+100"))
            .expr_raw
            .as_deref(),
        Some("b1 > 100")
    );
    assert_eq!(
        parse_query(Some("expression=b1%3B+b2%3B+b3"))
            .expr_raw
            .as_deref(),
        Some("b1; b2; b3")
    );
    assert_eq!(resolve_zoom_range(10, 15, None, Some(5)), (5, 5));
    let tif_xml = build_wmts_capabilities(
        "WebMercatorQuad",
        5,
        5,
        &WmtsParams {
            host: "http://localhost:8080",
            family: "cog",
            title: "Test",
            bounds: [-122.7, 37.7, -122.5, 37.8],
            tile_format: "tif",
            tile_scale: 1,
            tile_query: "url=a.tif",
            capabilities_query: "url=a.tif&tile_format=tif",
            use_epsg: false,
            layer_identifier: None,
        },
    );
    assert!(tif_xml.contains("<Format>image/tiff; application=geotiff</Format>"));
    let pq_mh = parse_query(Some("url=a.tif&width=256"));
    assert!(
        validate_query(&["cog", "map.html"], &pq_mh).is_err()
            && validate_query(&["cog", "map"], &pq_mh).is_ok()
    );

    // 11-18. Antimeridian, polar, CDB buffer cap, 0..360 bbox intersection, OGC tileset prefix
    let utm01s = CrsModel::from_epsg(32701).unwrap();
    let fiji_b = reproject_wgs84_bounds([177.0, -20.0, -178.0, -16.0], &utm01s).unwrap();
    let (fx, fy) = utm01s.from_lonlat_deg(179.5, -18.0);
    assert!(
        fx >= fiji_b[0]
            && fx <= fiji_b[2]
            && fy >= fiji_b[1]
            && fy <= fiji_b[3]
            && (fiji_b[2] - fiji_b[0]) < 1_000_000.0
    );

    let fiji_geo = normalize_render_bbox([177.0, -20.0, -178.0, -16.0], &CrsModel::WGS84).unwrap();
    assert_eq!(
        (fiji_geo, aspect_preserving_dims(fiji_geo, 512)),
        ([177.0, -20.0, 182.0, -16.0], (512, 410))
    );
    assert!(normalize_render_bbox([0.0, 10.0, 1.0, -10.0], &CrsModel::WGS84).is_err());
    assert!(normalize_render_bbox([10.0, 0.0, 5.0, 1.0], &CrsModel::WEB_MERCATOR).is_err());

    let am_wgs = bbox_to_wgs84(
        [800_000.0, 0.0, 900_000.0, 100_000.0],
        Some(&CrsModel::from_epsg(32660).unwrap()),
    )
    .unwrap();
    assert!(am_wgs[0] > 179.0 && am_wgs[2] > 180.0 && (am_wgs[2] - am_wgs[0]) < 2.0);

    let utm31 = CrsModel::from_epsg(32631).unwrap();
    let utm31_global = reproject_wgs84_bounds([-180.0, -90.0, 180.0, 90.0], &utm31).unwrap();
    assert!(utm31.from_lonlat_deg(3.0, 78.0).1 <= utm31_global[3]);

    assert!(
        build_tile_request_for_tms(
            None,
            &parse_query(Some("url=a.tif&buffer=64")),
            &TileRequestParams {
                tile: TileCoord::new(0, 0, 0),
                scale_opt: Some(4),
                ext_opt: Some("png"),
                default_bands: 1,
                sample_type: cogzilla_tiler::SampleType::Uint8
            },
            "CDB1GlobalGrid",
            None,
            true
        )
        .is_err()
    );

    let m = 20_037_508.342_789_244;
    let glob_3857 = bbox_to_wgs84([-m, -m, m, m], Some(&CrsModel::WEB_MERCATOR)).unwrap();
    assert!((glob_3857[0] + 180.0).abs() < 1e-6 && (glob_3857[2] - 180.0).abs() < 1e-6);
    let polar_wgs = bbox_to_wgs84(
        [-2_000_000.0, -2_000_000.0, 2_000_000.0, 2_000_000.0],
        Some(&CrsModel::from_epsg(3413).unwrap()),
    )
    .unwrap();
    assert_eq!(
        (polar_wgs[0], polar_wgs[2], polar_wgs[3]),
        (-180.0, 180.0, 90.0)
    );
    assert!(reproject_wgs84_bounds([0.0, 89.5, 10.0, 90.0], &utm31).is_err());
    let cea_strip = bbox_to_wgs84(
        [-100_000.0, 7_000_000.0, 100_000.0, 7_400_000.0],
        Some(&CrsModel::from_epsg(6933).unwrap()),
    )
    .unwrap();
    assert!(cea_strip[2] - cea_strip[0] < 10.0);

    for (a, b, want) in [
        (
            [235.0, 32.0, 245.0, 42.0],
            [-170.0, 35.0, -160.0, 40.0],
            false,
        ),
        (
            [235.0, 32.0, 245.0, 42.0],
            [-122.0, 35.0, -118.0, 40.0],
            true,
        ),
        (
            [-245.0, 32.0, -235.0, 42.0],
            [160.0, 35.0, 170.0, 40.0],
            false,
        ),
        (
            [-245.0, 32.0, -235.0, 42.0],
            [118.0, 35.0, 122.0, 40.0],
            true,
        ),
    ] {
        assert_eq!(wgs84_bboxes_intersect(a, b), want);
    }

    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let ts_str = build_ogc_tileset_json(&OgcTilesetParams {
        host: "https://api.example.com/prod",
        forwarded_prefix: "/prod",
        route_prefix: "cog",
        tms_def: tms,
        raw_query: "url=a.tif",
        bounds: Some([-122.5, 37.5, -122.0, 38.0]),
        minzoom: Some(0),
        maxzoom: Some(12),
    })
    .to_string();
    assert!(!ts_str.contains("/prod/prod") && ts_str.contains("https://api.example.com/prod/cog/"));
}

#[tokio::test]
async fn sweep22_body_limits_timeout_and_feature_collection_cap() {
    assert!(
        check_feature_collection_len(200).is_ok() && check_feature_collection_len(1_000).is_ok()
    );
    assert!(check_feature_collection_len(crate::config::DEFAULT_MAX_STATISTICS_FEATURES).is_ok());
    assert!(
        check_feature_collection_len(crate::config::DEFAULT_MAX_STATISTICS_FEATURES + 1).is_err()
    );

    let err = read_limited_body_with_timeout(
        Full::new(Bytes::from(vec![b'a'; MAX_POST_BODY_BYTES + 1])),
        5,
    )
    .await
    .unwrap_err();
    assert_eq!(
        error_to_http_response(&err).status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
    assert!(
        err.to_string()
            .contains("request body exceeds 16 MiB limit")
    );

    struct NeverBody;
    impl hyper::body::Body for NeverBody {
        type Data = Bytes;
        type Error = std::io::Error;
        fn poll_frame(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
            std::task::Poll::Pending
        }
    }
    let err_to = read_limited_body_with_timeout(NeverBody, 1)
        .await
        .unwrap_err();
    assert_eq!(
        error_to_http_response(&err_to).status(),
        StatusCode::REQUEST_TIMEOUT
    );
}

#[test]
fn ogc_tileset_filters_template_query_and_skips_negative_cdb_matrices_and_stac_renders_encodes() {
    let cdb = cogzilla_tms::lookup_tms("CDB1GlobalGrid").unwrap();
    let ts = build_ogc_tileset_json(&OgcTilesetParams {
        host: "example.com",
        forwarded_prefix: "",
        route_prefix: "cog",
        tms_def: cdb,
        raw_query: "url=a.tif&minzoom=0&maxzoom=2&crs=EPSG:4326&bidx=1",
        bounds: Some([-10.0, -10.0, 10.0, 10.0]),
        minzoom: Some(0),
        maxzoom: Some(2),
    });
    assert!(
        ts["tileMatrixSetLimits"]
            .as_array()
            .unwrap()
            .iter()
            .all(|l| !l["tileMatrix"].as_str().unwrap().starts_with('-'))
    );
    let item_href = ts["links"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["rel"] == "item")
        .unwrap()["href"]
        .as_str()
        .unwrap();
    assert!(
        item_href.contains("url=a.tif")
            && item_href.contains("bidx=1")
            && !item_href.contains("minzoom=")
            && !item_href.contains("maxzoom=")
            && !item_href.contains("crs=")
    );

    let entry = build_stac_render_entry(
        "example.com",
        "",
        "https://s3.example/item.json?a=1&b=2",
        "true color",
        &serde_json::json!({"assets": ["red"], "colormap": {"1": [255, 0, 0, 255]}}),
    );
    let links = entry["links"].as_array().unwrap();
    assert!(links[0]["href"].as_str().unwrap().contains(
        "/stac/renders/true%20color?url=https%3A%2F%2Fs3.example%2Fitem.json%3Fa%3D1%26b%3D2"
    ));
    assert!(
        links[1]["href"]
            .as_str()
            .unwrap()
            .contains("colormap=%7B%221%22%3A%5B255%2C0%2C0%2C255%5D%7D")
    );
}

#[test]
fn audit87_header_accepts_gzip_rfc9110_precedence_and_nan() {
    for (hdr, want) in [
        ("gzip;q=0, *", PreferredEncoding::Brotli),
        ("*, gzip;q=0", PreferredEncoding::Brotli),
        ("x-gzip;q=0, *;q=1", PreferredEncoding::Brotli),
        ("gzip;q=NaN", PreferredEncoding::None),
        ("gzip;q=inf", PreferredEncoding::None),
        ("gzip;q=-0.5", PreferredEncoding::None),
        ("br, deflate", PreferredEncoding::Brotli),
        ("br, *;q=0.5", PreferredEncoding::Brotli),
        ("x-gzip;q=0.1", PreferredEncoding::Gzip),
        ("gzip, deflate", PreferredEncoding::Gzip),
    ] {
        assert_eq!(negotiate_encoding([hdr]), want, "{hdr}");
    }
}

#[test]
fn audit88_attach_x_failed_assets_redacts_credentials_and_presigned_queries() {
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .body(Full::new(Bytes::new()))
        .unwrap();
    attach_x_failed_assets(
        &mut resp,
        &[
            "https://user:secret@s3.example.com/bucket/a.tif?X-Amz-Signature=deadbeef".into(),
            "/local/ok.tif".into(),
        ],
    );
    let hv = resp
        .headers()
        .get("x-failed-assets")
        .unwrap()
        .to_str()
        .unwrap();
    assert!(
        !hv.contains("secret")
            && !hv.contains("deadbeef")
            && hv.contains("https://s3.example.com/bucket/a.tif")
            && hv.contains("/local/ok.tif"),
        "{hv}"
    );
}

#[test]
fn audit91_native_bbox_dims_aspect_antimeridian_and_0_360() {
    let make_ifd = |w: u32, h: u32, a: f64, e: f64, c: f64, f: f64| {
        let p2c = cogzilla_tiler::Affine2D {
            a,
            b: 0.0,
            c,
            d: 0.0,
            e,
            f,
        };
        cogzilla_tiff::fixture::IfdMetaBuilder::new(w, h)
            .tile_size(256, 256)
            .pixel_to_crs(p2c)
            .offsets_and_counts(Vec::new(), Vec::new())
            .build()
    };
    let (geo, merc) = (
        cogzilla_tiler::CrsModel::WGS84,
        cogzilla_tiler::CrsModel::WEB_MERCATOR,
    );
    let m = 20_037_508.342_789_244;

    assert_eq!(
        native_bbox_dims_in_crs(
            &make_ifd(
                21600,
                10800,
                360.0 / 21600.0,
                -180.0 / 10800.0,
                -180.0,
                90.0
            ),
            &geo,
            &geo,
            [-180.0, -90.0, 180.0, 90.0],
            [-180.0, -90.0, 180.0, 90.0]
        ),
        (4096, 2048)
    );
    let ifd_360 = make_ifd(1440, 720, 0.25, -0.25, 0.0, 90.0);
    assert_eq!(
        native_bbox_dims_in_crs(
            &ifd_360,
            &geo,
            &geo,
            [-180.0, -90.0, 180.0, 90.0],
            [-180.0, -90.0, 180.0, 90.0]
        ),
        (1440, 720)
    );
    let (mw, mh) = native_bbox_dims_in_crs(
        &ifd_360,
        &geo,
        &merc,
        [-180.0, -85.05, 180.0, 85.05],
        [-m, -m, m, m],
    );
    assert!((1100..=1500).contains(&mw) && (1100..=1500).contains(&mh));
    let (gw, gh) = native_bbox_dims_in_crs(
        &make_ifd(1024, 1024, 2.0 * m / 1024.0, -2.0 * m / 1024.0, -m, m),
        &merc,
        &geo,
        [-180.0, -85.05, 180.0, 85.05],
        [-180.0, -85.05, 180.0, 85.05],
    );
    assert!((1200..=1400).contains(&gw) && (550..=700).contains(&gh));
    let utm60 = cogzilla_tiler::CrsModel::from_epsg(32660).unwrap();
    let ((x0, y0), (x1, y1)) = (
        utm60.from_lonlat_deg(179.0, 1.0),
        utm60.from_lonlat_deg(-179.0, -1.0),
    );
    let (aw, ah) = native_bbox_dims_in_crs(
        &make_ifd(512, 512, (x1 - x0) / 512.0, (y1 - y0) / 512.0, x0, y0),
        &utm60,
        &geo,
        [179.0, -1.0, 181.0, 1.0],
        [179.0, -1.0, 181.0, 1.0],
    );
    assert!((450..=580).contains(&aw) && (450..=580).contains(&ah));
}

#[test]
fn attach_x_assets_redacts_secrets_and_preserves_plain_names() {
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .body(Full::new(Bytes::new()))
        .unwrap();
    attach_x_assets(
        &mut resp,
        &[
            "https://user:secret@example.com/a.tif?X-Amz-Signature=deadbeef&sig=123".into(),
            "red".into(),
            "B04".into(),
        ],
    );
    let hv = resp.headers().get("x-assets").unwrap().to_str().unwrap();
    assert_eq!(hv, "https://example.com/a.tif,red,B04");
}

#[tokio::test]
async fn forwarded_prefix_rejects_protocol_relative_and_invalid_host() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024).with_trust_proxy_headers(true));
    let (st, _, body) = send_req(
        &engine,
        Method::GET,
        "/docs",
        &[
            ("x-forwarded-prefix", "//evil.com"),
            ("x-forwarded-host", "attacker@evil.com/bad"),
            ("host", "127.0.0.1:8080"),
        ],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let html = std::str::from_utf8(&body).unwrap();
    assert!(!html.contains("//evil.com") && !html.contains("attacker@"));
}

#[tokio::test]
async fn sweep45_qq1_colormaps_html_npy_and_rr1_accept_negotiation_vary() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let browser = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8";

    let (st, hdrs, _) = get_req(&engine, "/colorMaps/viridis?f=html").await;
    assert_eq!(st, StatusCode::OK);
    assert_ct_vary(&hdrs, "text/html", "f=html");

    let (st, _, body) = get_req(&engine, "/colorMaps/viridis?f=npy").await;
    assert_eq!(st, StatusCode::OK);
    let hlen = u16::from_le_bytes([body[8], body[9]]) as usize;
    let hdr = std::str::from_utf8(&body[10..10 + hlen]).unwrap();
    assert_eq!(
        (&body[0..6], body.len()),
        (&b"\x93NUMPY"[..], 10 + hlen + 4 * 20 * 256)
    );
    assert!(
        hdr.contains("'|u1'") && hdr.contains("(4, 20, 256)"),
        "{hdr}"
    );

    for (uri, accept, ct) in [
        ("/tileMatrixSets", browser, "text/html"),
        ("/tileMatrixSets/WebMercatorQuad", browser, "text/html"),
        ("/conformance", browser, "text/html"),
        ("/algorithms", browser, "text/html"),
        ("/colorMaps/viridis", browser, "text/html"),
        ("/tileMatrixSets?f=json", browser, "application/json"),
        ("/tileMatrixSets", "*/*", "application/json"),
    ] {
        let (st, hdrs, _) = send_req(
            &engine,
            Method::GET,
            uri,
            &[("accept", accept)],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{uri}");
        assert_ct_vary(&hdrs, ct, uri);
    }

    for q in [
        "return_mask=bogus",
        "unscale=maybe",
        "strict=nope",
        "categorical=2",
        "area_weighted=invalid",
        "use_epsg=nah",
        "asset_as_band=wat",
    ] {
        assert!(
            !parse_query(Some(q)).errors.is_empty(),
            "expected error for {q}"
        );
    }
    assert!(
        parse_query(Some("return_mask=false&unscale=1&categorical=yes"))
            .errors
            .is_empty()
    );
}

#[tokio::test]
async fn readyz_and_graceful_shutdown_drain() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    for (method, want_st, check_cc) in [
        (Method::GET, StatusCode::OK, true),
        (Method::HEAD, StatusCode::OK, true),
        (Method::POST, StatusCode::METHOD_NOT_ALLOWED, false),
    ] {
        let (st, hdrs, _) = send_req(&engine, method, "/readyz", &[], Bytes::new()).await;
        assert_eq!(st, want_st);
        if check_cc {
            assert_eq!(
                hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok()),
                Some("no-store")
            );
        }
    }

    #[cfg(feature = "pgstac")]
    {
        let dead_port = TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let pg = Arc::new(
            cogzilla_pgstac::PgStac::new(
                cogzilla_pgstac::PgStacConfig::from_connection_string(&format!(
                    "postgresql://u:p@127.0.0.1:{dead_port}/db?connect_timeout=1"
                ))
                .unwrap(),
            )
            .unwrap(),
        );
        let pg_engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
        pg_engine.set_pgstac(pg);
        let (st, hdrs, _) = get_req(&pg_engine, "/readyz").await;
        assert_eq!(
            (st, hdrs.get(CACHE_CONTROL).and_then(|v| v.to_str().ok())),
            (StatusCode::SERVICE_UNAVAILABLE, Some("no-store"))
        );
    }
}

#[test]
fn negotiate_encoding_prefers_brotli_and_honours_rfc9110_q_values() {
    for (hdrs, want) in [
        (&["gzip, deflate, br"][..], PreferredEncoding::Brotli),
        (&["br"], PreferredEncoding::Brotli),
        (&["gzip, deflate"], PreferredEncoding::Gzip),
        (&["br;q=0, gzip"], PreferredEncoding::Gzip),
        (&["gzip;q=1.0, br;q=0.5"], PreferredEncoding::Gzip),
        (&["gzip;q=0.5, br;q=0.8"], PreferredEncoding::Brotli),
        (&["gzip;q=0.5, *"], PreferredEncoding::Brotli),
        (&["br;q=0.5, *"], PreferredEncoding::Gzip),
        (&["*"], PreferredEncoding::Gzip),
        (&["gzip;q=0, *"], PreferredEncoding::Brotli),
        (&["gzip;q=0, br;q=0, *"], PreferredEncoding::None),
        (&["identity;q=1.0, br;q=0.5"], PreferredEncoding::None),
        (&["br;q=NaN"], PreferredEncoding::None),
        (&["gzip", "br"], PreferredEncoding::Brotli),
        (&["*", "gzip;q=0", "br;q=0"], PreferredEncoding::None),
    ] {
        assert_eq!(negotiate_encoding(hdrs.iter().copied()), want, "{hdrs:?}");
    }
}

#[tokio::test]
async fn x_request_id_echoes_valid_generates_when_absent_or_invalid_and_on_429() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let (_, h1, _) = get_req(&engine, "/healthz").await;
    let (_, h2, _) = get_req(&engine, "/healthz").await;
    let (id1, id2) = (
        h1.get(&X_REQUEST_ID).unwrap().to_str().unwrap(),
        h2.get(&X_REQUEST_ID).unwrap().to_str().unwrap(),
    );
    assert!(id1.len() == 21 && id1.as_bytes()[8] == b'-' && id1 != id2);
    assert!(
        id1[..8]
            .bytes()
            .chain(id1[9..].bytes())
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    );
    assert_eq!(
        h1.get(hyper::header::ACCESS_CONTROL_EXPOSE_HEADERS)
            .and_then(|v| v.to_str().ok()),
        Some("X-Request-Id")
    );

    let exact_128 = "a".repeat(128);
    for valid in ["trace-abc-123_XYZ", exact_128.as_str()] {
        let (_, h, _) = send_req(
            &engine,
            Method::GET,
            "/healthz",
            &[("x-request-id", valid)],
            Bytes::new(),
        )
        .await;
        assert_eq!(h.get(&X_REQUEST_ID).unwrap().to_str().unwrap(), valid);
    }
    let too_long = "a".repeat(129);
    for invalid in ["", "bad id with spaces", "bad\tid", too_long.as_str()] {
        let (_, h, _) = send_req(
            &engine,
            Method::GET,
            "/healthz",
            &[("x-request-id", invalid)],
            Bytes::new(),
        )
        .await;
        let out = h.get(&X_REQUEST_ID).unwrap().to_str().unwrap();
        assert!(out != invalid && out.len() == 21, "{invalid}");
    }

    let tight = Arc::new(
        TileEngine::new(8 * 1024 * 1024)
            .with_aimd(crate::aimd::AimdLimiter::new(true, 1, 1, 1, 150)),
    );
    let _held = tight.aimd.try_acquire().unwrap();
    let (st, h, _) = send_req(
        &tight,
        Method::GET,
        "/cog/info",
        &[("x-request-id", "shed-req-42")],
        Bytes::new(),
    )
    .await;
    assert_eq!(
        (st, h.get(&X_REQUEST_ID).unwrap().to_str().unwrap()),
        (StatusCode::TOO_MANY_REQUESTS, "shed-req-42")
    );
}

#[test]
fn a_cast_to_float_over_band_math_keeps_the_band_math_s_range() {
    use cogzilla_tiler::SampleType as T;
    let pq = parse_query(Some(
        "expression=b1&algorithm=cast&algorithm_params=%7B%22dtype%22%3A%22float32%22%7D",
    ));
    let (lo, hi) = default_rescale_for_dtype(T::Float32, true);
    assert_eq!(
        algorithm_over_expression(&pq, Some(T::Float32))
            .unwrap()
            .unwrap()
            .rescale,
        [RescaleSpec::Numeric(lo, hi)]
    );
    let pq = parse_query(Some(
        "expression=b1&algorithm=cast&algorithm_params=%7B%22dtype%22%3A%22int16%22%7D",
    ));
    assert_eq!(
        algorithm_over_expression(&pq, Some(T::Float32))
            .unwrap()
            .unwrap()
            .rescale,
        [RescaleSpec::Numeric(-32768.0, 32767.0)]
    );
}

#[tokio::test]
async fn landing_page_preserves_templates_and_organized_gallery_invariants() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024).with_trust_proxy_headers(true));
    let (st, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/",
        &[
            ("host", "example.com"),
            ("x-forwarded-prefix", "/tiles"),
            ("accept", "text/html,application/xhtml+xml,*/*;q=0.8"),
        ],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_ct_vary(&hdrs, "text/html", "/");
    let html = std::str::from_utf8(&body).unwrap();
    assert!(
        html.contains(concat!("v", env!("CARGO_PKG_VERSION")))
            && !html.contains("{{VERSION}}")
            && !html.contains("{{BASE_PATH}}")
            && !html.contains("{{BASE_PATH_JS}}")
    );
    for needle in [
        r#"href="/tiles/docs""#,
        r#"const BASE_PATH = "/tiles";"#,
        r#"id="demo-search""#,
        r#"id="cat-pills""#,
        r#"id="show-upcoming""#,
        r#"id="demos""#,
        r#"id="compare-toggle""#,
        r#"id="split-curtain""#,
        r#"id="custom""#,
        r#"id="point-hud""#,
        r#"id="tile-url""#,
        "/algorithms?f=json",
        "/openapi.json",
        // The 3D demos ask for `raster-dem` tiles as PNG, with 0 m where the DEM has no sample (#1049).
        r#"'algorithm=terrarium&tile_format=png&algorithm_params=' + encodeURIComponent('{"nodata_height":0}')"#,
    ] {
        assert!(html.contains(needle), "landing.html missing: {needle}");
    }
}

#[tokio::test]
async fn jxl_cog_serves_info_tiles_point_statistics_and_501_502_mapping() {
    assert_eq!(
        classify_io_error(&cogzilla_tiler::IoError::Codec(
            cogzilla_tiler::CodecError::Unsupported("CMYK JXL".into())
        ))
        .status(),
        StatusCode::NOT_IMPLEMENTED
    );
    assert_eq!(
        classify_io_error(&cogzilla_tiler::IoError::Codec(
            cogzilla_tiler::CodecError::Jxl("corrupt JXL frame".into())
        ))
        .status(),
        StatusCode::BAD_GATEWAY
    );

    fn pack_jxl_2x2_f32(vals: [f32; 4]) -> Vec<u8> {
        struct Bw(Vec<u8>, u64, usize);
        impl Bw {
            fn w(&mut self, n: usize, v: u64) {
                self.1 |= (if n == 64 { v } else { v & ((1u64 << n) - 1) }) << self.2;
                self.2 += n;
                while self.2 >= 8 {
                    self.0.push((self.1 & 0xFF) as u8);
                    self.1 >>= 8;
                    self.2 -= 8;
                }
            }
            fn e(&mut self, v: u32) {
                if v < 2 {
                    self.w(2, v as u64);
                } else {
                    self.w(2, 2);
                    self.w(4, (v - 2) as u64);
                }
            }
            fn pad(&mut self) {
                if self.2 > 0 {
                    self.0.push((self.1 & 0xFF) as u8);
                    self.1 = 0;
                    self.2 = 0;
                }
            }
        }
        let mut h = Bw(Vec::new(), 0, 0);
        h.w(16, 0x0AFF);
        h.w(1, 0);
        h.w(2, 0);
        h.w(9, 1);
        h.w(3, 0);
        h.w(2, 0);
        h.w(9, 1); // 2x2
        h.w(1, 0);
        h.w(1, 0);
        h.w(1, 1);
        h.w(2, 0);
        h.w(4, 7);
        h.w(1, 0);
        h.w(2, 0);
        h.w(1, 0); // Float32
        h.w(1, 0);
        h.w(1, 0);
        h.e(1);
        h.e(1);
        h.w(1, 0);
        h.e(13);
        h.e(1);
        h.w(2, 0);
        h.w(1, 1);
        h.pad();
        h.w(1, 0);
        h.w(2, 0);
        h.w(1, 1);
        h.w(2, 0);
        h.w(1, 0);
        h.w(2, 0);
        h.w(2, 1);
        h.w(2, 0);
        h.w(1, 0);
        h.w(2, 0);
        h.w(1, 1);
        h.w(2, 0);
        h.w(1, 0);
        h.w(1, 0);
        h.w(2, 0);
        h.w(2, 0);
        h.w(2, 0);

        let mut b = Bw(Vec::new(), 0, 0);
        b.w(1, 1);
        b.w(1, 0);
        b.w(1, 0);
        b.w(1, 1);
        b.w(2, 0);
        b.w(1, 0);
        b.w(1, 1);
        b.w(2, 0);
        b.w(1, 1);
        b.w(4, 0);
        b.w(1, 0);
        b.w(1, 0);
        b.w(1, 1);
        b.w(4, 0);
        b.w(1, 1);
        b.w(4, 5);
        b.w(5, 31);
        b.w(2, 0);
        for _ in 0..7 {
            b.w(2, 0);
        }
        b.w(2, 3);
        b.w(1, 1);
        b.w(1, 0);
        for _ in 0..10 {
            b.w(2, 0);
        }
        for v in vals {
            let s = v.to_bits() as i32;
            let u = if s >= 0 {
                (s as u32) << 1
            } else {
                ((!s as u32) << 1) | 1
            };
            if u == 0 {
                b.w(6, 0);
            } else {
                let n = 31 - u.leading_zeros();
                b.w(6, (((n + 1) as u8).reverse_bits() >> 2) as u64);
                if n > 0 {
                    b.w(n as usize, (u & ((1u32 << n) - 1)) as u64);
                }
            }
        }
        b.pad();
        h.w(1, 0);
        h.pad();
        h.w(2, 0);
        h.w(10, b.0.len() as u64);
        h.pad();
        h.0.extend_from_slice(&b.0);
        h.0
    }

    let jxl_tile = pack_jxl_2x2_f32([125.5, 250.25, 375.75, 500.0]);
    let (scale_off, tie_off, geokey_off, tile_off) = (182u32, 206u32, 254u32, 286u32);
    let mut tiff = Vec::from(&b"II\x2a\x00\x08\x00\x00\x00"[..]);
    tiff.extend_from_slice(&14u16.to_le_bytes());
    for (tag, ty, cnt, val) in [
        (256u16, 4u16, 1u32, 2u32),
        (257, 4, 1, 2),
        (258, 3, 1, 32),
        (259, 3, 1, 50002),
        (262, 3, 1, 1),
        (277, 3, 1, 1),
        (322, 4, 1, 2),
        (323, 4, 1, 2),
        (324, 4, 1, tile_off),
        (325, 4, 1, jxl_tile.len() as u32),
        (339, 3, 1, 3),
        (33550, 12, 3, scale_off),
        (33922, 12, 6, tie_off),
        (34735, 3, 16, geokey_off),
    ] {
        tiff.extend_from_slice(&tag.to_le_bytes());
        tiff.extend_from_slice(&ty.to_le_bytes());
        tiff.extend_from_slice(&cnt.to_le_bytes());
        tiff.extend_from_slice(&val.to_le_bytes());
    }
    tiff.extend_from_slice(&0u32.to_le_bytes());
    for v in [180.0f64, 90.0, 0.0, 0.0, 0.0, 0.0, -180.0, 90.0, 0.0] {
        tiff.extend_from_slice(&v.to_le_bytes());
    }
    for v in [
        1u16, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326,
    ] {
        tiff.extend_from_slice(&v.to_le_bytes());
    }
    tiff.extend_from_slice(&jxl_tile);

    let tmp = std::env::temp_dir().join(format!("cogzilla_jxl_http_{}.tif", std::process::id()));
    std::fs::write(&tmp, &tiff).unwrap();
    let url = tmp.display().to_string();
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));

    let (st, _, b) = get_req(&engine, &format!("/cog/info?url={url}")).await;
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(
        (st, &j["driver"], &j["dtype"]),
        (
            StatusCode::OK,
            &serde_json::json!("GTiff"),
            &serde_json::json!("float32")
        )
    );

    let (st, _, b) = get_req(&engine, &format!("/cog/validate?url={url}")).await;
    assert_eq!(
        (
            st,
            &serde_json::from_slice::<serde_json::Value>(&b).unwrap()["Compression"]
        ),
        (StatusCode::OK, &serde_json::json!("JXL"))
    );

    let (st, _, b) = get_req(
        &engine,
        &format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&rescale=0,500"),
    )
    .await;
    assert!(st == StatusCode::OK && b.starts_with(b"\x89PNG"));

    let (st, _, b) = get_req(&engine, &format!("/cog/point/-90,45?url={url}")).await;
    assert_eq!(
        (
            st,
            &serde_json::from_slice::<serde_json::Value>(&b).unwrap()["values"][0]
        ),
        (StatusCode::OK, &serde_json::json!(125.5))
    );

    let (st, _, b) = get_req(&engine, &format!("/cog/statistics?url={url}")).await;
    let s: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(
        (st, &s["b1"]["min"], &s["b1"]["max"]),
        (
            StatusCode::OK,
            &serde_json::json!(125.5),
            &serde_json::json!(500.0)
        )
    );
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn focal_morphological_expr_e2e_routes_and_point_guards() {
    let world = 20_037_508.342_789_244_f64;
    let pid = std::process::id();
    let write_f32_cog = |name: &str, w: u32, h: u32, raw: &[u8], bbox: [f64; 4]| {
        let p = std::env::temp_dir().join(format!("cogzilla_focal_{name}_{pid}.tif"));
        std::fs::write(
            &p,
            cogzilla_tiff::geotiff::encode_geotiff_f32(w, h, raw, bbox, 3857, false),
        )
        .unwrap();
        p
    };

    // 1. 512x512 2-band EPSG:3857 GeoTIFF aligned to WebMercatorQuad zoom 1 (cloud pixel at (255, 128) = 8.0)
    let mut raw_2band: Vec<u8> = (0..512 * 512)
        .flat_map(|_| 10_000.0f32.to_le_bytes())
        .collect();
    raw_2band.extend(
        (0..512 * 512)
            .flat_map(|i| (if i == 128 * 512 + 255 { 8.0f32 } else { 4.0f32 }).to_le_bytes()),
    );
    let tmp_cog = write_f32_cog("e2e", 512, 512, &raw_2band, [-world, -world, world, world]);
    let cog_url = tmp_cog.display().to_string();

    // 2. Mixed-grid STAC item: 64x64 B04 (10_000.0) + 32x32 SCL (cloud at (16, 16) = 8.0)
    let raw_b04: Vec<u8> = (0..64 * 64)
        .flat_map(|_| 10_000.0f32.to_le_bytes())
        .collect();
    let raw_scl: Vec<u8> = (0..32 * 32)
        .flat_map(|i| (if i == 16 * 32 + 16 { 8.0f32 } else { 4.0f32 }).to_le_bytes())
        .collect();
    let tmp_b04 = write_f32_cog("b04", 64, 64, &raw_b04, [0.0, 0.0, 640.0, 640.0]);
    let tmp_scl = write_f32_cog("scl", 32, 32, &raw_scl, [0.0, 0.0, 640.0, 640.0]);
    let tmp_stac = std::env::temp_dir().join(format!("cogzilla_focal_item_{pid}.json"));
    let stac_item = serde_json::json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "focal-mixed",
        "geometry": { "type": "Polygon", "coordinates": [[[-0.01,-0.01],[0.01,-0.01],[0.01,0.01],[-0.01,0.01],[-0.01,-0.01]]] },
        "bbox": [-0.01, -0.01, 0.01, 0.01], "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "b04": { "href": tmp_b04.display().to_string(), "type": "image/tiff; application=geotiff" },
            "scl": { "href": tmp_scl.display().to_string(), "type": "image/tiff; application=geotiff" }
        }
    });
    std::fs::write(&tmp_stac, stac_item.to_string()).unwrap();
    let stac_url = tmp_stac.display().to_string();
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));

    // A. Adjacent WebMercatorQuad tiles (1,0,0) and (1,1,0) with cloud-mask dilation r=4 across seam.
    let expr_cloud = "where(focal_max(in(b2,%203,%208,%209),%204),%20nan,%20b1)";
    let (st_l, _, npy_l) = get_req(&engine, &format!("/cog/tiles/WebMercatorQuad/1/0/0.npy?url={cog_url}&expression={expr_cloud}&resampling=nearest&return_mask=false")).await;
    let (st_r, _, npy_r) = get_req(&engine, &format!("/cog/tiles/WebMercatorQuad/1/1/0.npy?url={cog_url}&expression={expr_cloud}&resampling=nearest&return_mask=false")).await;
    assert_eq!((st_l, st_r), (StatusCode::OK, StatusCode::OK));
    let (left_vals, right_vals) = (read_npy_f32(&npy_l), read_npy_f32(&npy_r));
    assert_eq!((left_vals.len(), right_vals.len()), (256 * 256, 256 * 256));
    for y in 0..256 {
        for x in 0..256 {
            let (v_l, v_r) = (left_vals[y * 256 + x], right_vals[y * 256 + x]);
            if (251..=255).contains(&x) && (124..=132).contains(&y) {
                assert!(v_l.is_nan(), "L({x},{y})={v_l}");
            } else {
                assert_eq!(v_l, 10_000.0);
            }
            if (0..=3).contains(&x) && (124..=132).contains(&y) {
                assert!(v_r.is_nan(), "R({x},{y})={v_r}");
            } else {
                assert_eq!(v_r, 10_000.0);
            }
        }
    }

    // B. Nested morphological opening/closing + constant focal_std == 0.0
    let (st_std, _, npy_std) = get_req(&engine, &format!("/cog/tiles/WebMercatorQuad/1/0/0.npy?url={cog_url}&expression=focal_std(b1,%203)&resampling=nearest&return_mask=false")).await;
    assert!(st_std == StatusCode::OK && read_npy_f32(&npy_std).iter().all(|&v| v == 0.0));
    let (st_ol, _, npy_ol) = get_req(&engine, &format!("/cog/tiles/WebMercatorQuad/1/0/0.npy?url={cog_url}&expression=focal_min(focal_max(in(b2,%208),%203),%203)&resampling=nearest&return_mask=false")).await;
    let (st_or, _, npy_or) = get_req(&engine, &format!("/cog/tiles/WebMercatorQuad/1/1/0.npy?url={cog_url}&expression=focal_min(focal_max(in(b2,%208),%203),%203)&resampling=nearest&return_mask=false")).await;
    assert_eq!(
        (
            st_ol,
            st_or,
            read_npy_f32(&npy_ol)[128 * 256 + 255],
            read_npy_f32(&npy_or)[128 * 256]
        ),
        (StatusCode::OK, StatusCode::OK, 1.0, 0.0)
    );

    // C. /cog/bbox parity
    let (st_bb, _, npy_bb) = get_req(&engine, &format!("/cog/bbox/{},{},{},{}/64x64.npy?coord_crs=EPSG:3857&dst_crs=EPSG:3857&url={cog_url}&expression=focal_std(b1,%204)&resampling=nearest&return_mask=false", -world, -world, world, world)).await;
    assert!(st_bb == StatusCode::OK && read_npy_f32(&npy_bb).iter().all(|&v| v == 0.0));

    // D. STAC mixed-grid (10m b04 + 20m scl) cloud-mask dilation via /stac/bbox
    let (st_stac, _, npy_stac) = get_req(&engine, &format!("/stac/bbox/0,0,640,640/64x64.npy?coord_crs=EPSG:3857&dst_crs=EPSG:3857&url={stac_url}&assets=b04&assets=scl&expression=where(focal_max(in(scl,3,8,9),4),nan,b04)&resampling=nearest&return_mask=false")).await;
    assert_eq!(
        st_stac,
        StatusCode::OK,
        "stac body={}",
        String::from_utf8_lossy(&npy_stac)
    );
    let stac_vals = read_npy_f32(&npy_stac);
    assert_eq!(stac_vals.len(), 64 * 64);
    for y in 0..64 {
        for x in 0..64 {
            let v = stac_vals[y * 64 + x];
            if (28..=37).contains(&x) && (28..=37).contains(&y) {
                assert!(v.is_nan(), "STAC({x},{y})={v}");
            } else {
                assert_eq!(v, 10_000.0);
            }
        }
    }

    // E. 400 Bad Request rejections on /point, /points, /profile, /statistics, and DEM math
    let pts = r#"{"type":"Point","coordinates":[0.0,0.0]}"#;
    let prof = r#"{"type":"LineString","coordinates":[[0.0,0.0],[1.0,1.0]]}"#;
    for (method, uri, body) in [
        (
            Method::GET,
            format!("/cog/point/0,0?url={cog_url}&expression=focal_max(b1,2)"),
            "",
        ),
        (
            Method::POST,
            format!("/cog/points?url={cog_url}&expression=focal_mean(b1,2)"),
            pts,
        ),
        (
            Method::POST,
            format!("/cog/profile?url={cog_url}&expression=grad(b1)"),
            prof,
        ),
        (
            Method::GET,
            format!("/cog/statistics?url={cog_url}&expression=focal_max(b1,2)"),
            "",
        ),
        (
            Method::GET,
            format!(
                "/cog/tiles/WebMercatorQuad/1/0/0.png?url={cog_url}&algorithm=hillshade&expression=focal_max(b1,2)"
            ),
            "",
        ),
        (
            Method::GET,
            format!("/stac/point/0.002,0.002?url={stac_url}&assets=b04&expression=focal_max(b1,2)"),
            "",
        ),
        (
            Method::POST,
            format!("/stac/points?url={stac_url}&assets=b04&expression=focal_std(b1,2)"),
            pts,
        ),
    ] {
        let hdrs: &[(&str, &str)] = if body.is_empty() {
            &[]
        } else {
            &[("content-type", "application/json")]
        };
        let (st, _, resp_b) = send_req(&engine, method, &uri, hdrs, Bytes::from(body)).await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "expected 400 for {uri}, got {st}: {}",
            String::from_utf8_lossy(&resp_b)
        );
    }

    for p in [&tmp_cog, &tmp_b04, &tmp_scl, &tmp_stac] {
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn parsed_query_dem_params_registry_and_band_algorithm_defaults_agree_919() {
    use cogzilla_tiler::algorithms::{
        DEFAULT_BITONAL_THRESHOLD, DEFAULT_SPECKLE_LOOKS, DEFAULT_SPECKLE_TO_DB,
        DEFAULT_SPECKLE_WINDOW, DemParams, ParamDefault, lookup_algorithm,
    };
    use cogzilla_tiler::pgstac_ops::BandAlgorithm;

    let pq = parse_query(None);
    let dp = DemParams::default();
    assert_eq!(pq.azimuth, dp.azimuth);
    assert_eq!(pq.azimuth_param, dp.azimuth_param);
    assert_eq!(pq.altitude, dp.altitude);
    assert_eq!(pq.z_factor, dp.z_factor);
    assert_eq!(pq.blend_intensity, dp.blend_intensity);
    assert_eq!(pq.multidirectional, dp.multidirectional);
    assert_eq!(pq.curvature_kind, dp.curvature_kind);
    assert_eq!(pq.openness_kind, dp.openness_kind);
    assert_eq!(pq.radius, dp.radius);
    assert_eq!(pq.tpi_radius_m, dp.tpi_radius_m);
    assert_eq!(pq.dem_normalize, dp.dem_normalize);
    assert_eq!(pq.directions, dp.directions);
    assert_eq!(pq.penumbra_deg, dp.penumbra_deg);
    assert_eq!(pq.cast_shadows, dp.cast_shadows);
    assert_eq!(pq.ambient_svf, dp.ambient_svf);
    assert_eq!(pq.shadow_radius, dp.shadow_radius);
    assert_eq!(pq.contour_increment, dp.contour_increment);
    assert_eq!(pq.contour_thickness, dp.contour_thickness);
    assert_eq!(pq.contour_minz, dp.contour_minz);
    assert_eq!(pq.contour_maxz, dp.contour_maxz);
    assert_eq!(pq.minz_opt, dp.minz_opt);
    assert_eq!(pq.maxz_opt, dp.maxz_opt);
    assert_eq!(pq.threshold, DEFAULT_BITONAL_THRESHOLD as f32);
    assert_eq!(pq.speckle_window, DEFAULT_SPECKLE_WINDOW);
    assert_eq!(pq.speckle_looks, DEFAULT_SPECKLE_LOOKS as f32);
    assert_eq!(pq.speckle_to_db, DEFAULT_SPECKLE_TO_DB);

    let empty = serde_json::Map::new();
    let sr_def = lookup_algorithm("shaded_relief").unwrap();
    let BandAlgorithm::ShadedRelief {
        blend_intensity,
        shadow_radius,
        penumbra_deg,
        ..
    } = BandAlgorithm::from_checked_params(sr_def, &empty)
        .unwrap()
        .unwrap()
    else {
        panic!("expected ShadedRelief")
    };
    assert_eq!(pq.blend_intensity, blend_intensity as f32);
    assert_eq!(usize::from(pq.shadow_radius), shadow_radius);
    assert_eq!(pq.penumbra_deg, penumbra_deg as f32);

    let svf_def = lookup_algorithm("svf").unwrap();
    let ParamDefault::Int(reg_dirs) = svf_def
        .params
        .iter()
        .find(|p| p.name == "directions")
        .unwrap()
        .default
    else {
        panic!("expected int default for svf.directions");
    };
    assert_eq!(i64::from(pq.directions), reg_dirs);

    let c_def = lookup_algorithm("contours").unwrap();
    let BandAlgorithm::Contours {
        increment,
        thickness,
        minz,
        maxz,
    } = BandAlgorithm::from_checked_params(c_def, &empty)
        .unwrap()
        .unwrap()
    else {
        panic!("expected Contours")
    };
    assert_eq!(pq.contour_increment, increment as f32);
    assert_eq!(pq.contour_thickness, thickness as u32);
    assert_eq!(pq.contour_minz, minz as f32);
    assert_eq!(pq.contour_maxz, maxz as f32);
}

#[tokio::test]
async fn mosaic_tile_selects_scenes_once_and_preserves_headers_across_miss_and_hit_956() {
    use cogzilla_catalog::catalog::SceneCatalog;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingCatalog {
        scene_uri: String,
        queries: Arc<AtomicUsize>,
    }

    impl SceneCatalog for CountingCatalog {
        fn query_bbox_3857(
            &self,
            _min_x: f64,
            _min_y: f64,
            _max_x: f64,
            _max_y: f64,
        ) -> Vec<String> {
            self.queries.fetch_add(1, Ordering::SeqCst);
            vec![self.scene_uri.clone()]
        }

        fn len(&self) -> usize {
            1
        }
    }

    let world = 20_037_508.342_789_244_f64;
    let pid = std::process::id();
    let raw: Vec<u8> = (0..16 * 16).flat_map(|_| 120.0f32.to_le_bytes()).collect();
    let tmp_cog = std::env::temp_dir().join(format!("cogzilla_mosaic_956_{pid}.tif"));
    std::fs::write(
        &tmp_cog,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            16,
            16,
            &raw,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();

    let queries = Arc::new(AtomicUsize::new(0));
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(16 * 1024 * 1024)),
        4 * 1024 * 1024,
    ));
    engine.register_catalog(
        "counting_956",
        Arc::new(CountingCatalog {
            scene_uri: tmp_cog.display().to_string(),
            queries: Arc::clone(&queries),
        }),
    );

    // 1. WebMercatorQuad cache miss must perform exactly 1 scene selection (not 2).
    let uri_3857 = "/mosaic/counting_956/tiles/WebMercatorQuad/0/0/0.png?rescale=0,255";
    let (st1, hdrs1, body1) = get_req(&engine, uri_3857).await;
    assert_eq!(
        st1,
        StatusCode::OK,
        "body={}",
        String::from_utf8_lossy(&body1)
    );
    assert!(body1.starts_with(b"\x89PNG"));
    assert_eq!(
        queries.load(Ordering::SeqCst),
        1,
        "miss must run 1 scene query, not 2"
    );
    let x_assets_1 = hdrs1
        .get("x-assets")
        .expect("miss must return x-assets")
        .to_str()
        .unwrap()
        .to_string();
    assert!(
        x_assets_1.contains("cogzilla_mosaic_956_"),
        "x-assets={x_assets_1}"
    );

    // 2. WebMercatorQuad warm cache hit preserves exact bytes and x-assets header.
    let (st2, hdrs2, body2) = get_req(&engine, uri_3857).await;
    assert_eq!(st2, StatusCode::OK);
    assert_eq!(body2, body1);
    assert_eq!(hdrs2.get("x-assets").unwrap().to_str().unwrap(), x_assets_1);
    assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 1);
    assert_eq!(
        queries.load(Ordering::SeqCst),
        2,
        "hit runs 1 freshness scene query and 0 render/header queries"
    );

    // 3. Non-WebMercatorQuad TMS (WorldCRS84Quad) also performs exactly 1 scene selection on miss.
    let before_crs84 = queries.load(Ordering::SeqCst);
    let uri_crs84 = "/mosaic/counting_956/tiles/WorldCRS84Quad/0/0/0.png?rescale=0,255";
    let (st3, hdrs3, body3) = get_req(&engine, uri_crs84).await;
    assert_eq!(
        st3,
        StatusCode::OK,
        "body={}",
        String::from_utf8_lossy(&body3)
    );
    assert!(body3.starts_with(b"\x89PNG"));
    assert_eq!(
        queries.load(Ordering::SeqCst) - before_crs84,
        1,
        "non-3857 miss must run 1 scene query"
    );
    let x_assets_3 = hdrs3
        .get("x-assets")
        .expect("non-3857 miss must return x-assets")
        .to_str()
        .unwrap()
        .to_string();

    let (st4, hdrs4, body4) = get_req(&engine, uri_crs84).await;
    assert_eq!(st4, StatusCode::OK);
    assert_eq!(body4, body3);
    assert_eq!(hdrs4.get("x-assets").unwrap().to_str().unwrap(), x_assets_3);
    assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 2);

    let _ = std::fs::remove_file(&tmp_cog);
}

#[tokio::test]
async fn stac_tile_only_freshens_and_opens_selected_assets_956() {
    use std::sync::atomic::Ordering;

    let world = 20_037_508.342_789_244_f64;
    let pid = std::process::id();
    let raw_a: Vec<u8> = (0..16 * 16).flat_map(|_| 80.0f32.to_le_bytes()).collect();
    let raw_b: Vec<u8> = (0..16 * 16).flat_map(|_| 160.0f32.to_le_bytes()).collect();
    let tmp_selected = std::env::temp_dir().join(format!("cogzilla_stac_sel_956_{pid}.tif"));
    let tmp_unselected = std::env::temp_dir().join(format!("cogzilla_stac_unsel_956_{pid}.tif"));
    let tmp_item = std::env::temp_dir().join(format!("cogzilla_stac_item_956_{pid}.json"));

    std::fs::write(
        &tmp_selected,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            16,
            16,
            &raw_a,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();
    std::fs::write(
        &tmp_unselected,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            16,
            16,
            &raw_b,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();

    let mut assets_map = serde_json::Map::new();
    assets_map.insert(
        "b04".into(),
        serde_json::json!({ "href": tmp_selected.display().to_string(), "type": "image/tiff; application=geotiff" }),
    );
    assets_map.insert(
        "unused_real".into(),
        serde_json::json!({ "href": tmp_unselected.display().to_string(), "type": "image/tiff; application=geotiff" }),
    );
    for i in 0..8 {
        assets_map.insert(
            format!("unused_missing_{i}"),
            serde_json::json!({ "href": format!("/nonexistent/cogzilla_956_unused_{i}.tif"), "type": "image/tiff; application=geotiff" }),
        );
    }
    let item_json = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "multi-asset-956",
        "geometry": { "type": "Polygon", "coordinates": [[[-180.0,-85.0],[180.0,-85.0],[180.0,85.0],[-180.0,85.0],[-180.0,-85.0]]] },
        "bbox": [-180.0, -85.0, 180.0, 85.0],
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": assets_map,
    });
    std::fs::write(&tmp_item, item_json.to_string()).unwrap();

    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(16 * 1024 * 1024)),
        4 * 1024 * 1024,
    ));
    let uri = format!(
        "/stac/tiles/WebMercatorQuad/0/0/0.png?url={}&assets=b04&rescale=0,255",
        tmp_item.display()
    );

    // 1. Cold request opens ONLY the selected asset `b04`, not any unselected asset.
    let (st1, hdrs1, body1) = get_req(&engine, &uri).await;
    assert_eq!(
        st1,
        StatusCode::OK,
        "body={}",
        String::from_utf8_lossy(&body1)
    );
    assert!(body1.starts_with(b"\x89PNG"));
    assert_eq!(hdrs1.get("x-assets").unwrap().to_str().unwrap(), "b04");
    assert_eq!(
        engine.store.open_uri_count(),
        1,
        "only selected asset b04 should be opened"
    );

    // 2. Pre-open `unused_real` into the store, then overwrite it on disk with different size.
    //    Because `unused_real` is NOT selected by `?assets=b04`, freshness checks must ignore it
    //    and the tile request must stay a warm cache hit with unchanged invalidation epoch.
    let _ = engine
        .store
        .open_uri(&tmp_unselected.display().to_string())
        .await
        .unwrap();
    let epoch_before = engine.store.invalidation_epoch.load(Ordering::Acquire);
    let raw_b_bigger: Vec<u8> = (0..32 * 32).flat_map(|_| 200.0f32.to_le_bytes()).collect();
    std::fs::write(
        &tmp_unselected,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            32,
            32,
            &raw_b_bigger,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();

    let (st2, hdrs2, body2) = get_req(&engine, &uri).await;
    assert_eq!(st2, StatusCode::OK);
    assert_eq!(body2, body1);
    assert_eq!(hdrs2.get("x-assets").unwrap().to_str().unwrap(), "b04");
    assert_eq!(
        engine.store.invalidation_epoch.load(Ordering::Acquire),
        epoch_before,
        "unselected asset must not be freshness-checked"
    );
    assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 1);

    // 3. Overwriting the SELECTED asset `b04` MUST trigger freshness invalidation and re-render.
    let raw_a_updated: Vec<u8> = (0..32 * 32).flat_map(|_| 220.0f32.to_le_bytes()).collect();
    std::fs::write(
        &tmp_selected,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            32,
            32,
            &raw_a_updated,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();

    let (st3, hdrs3, body3) = get_req(&engine, &uri).await;
    assert_eq!(st3, StatusCode::OK);
    assert_ne!(
        body3, body1,
        "updated selected asset must invalidate tile cache and re-render"
    );
    assert_eq!(hdrs3.get("x-assets").unwrap().to_str().unwrap(), "b04");
    assert!(engine.store.invalidation_epoch.load(Ordering::Acquire) > epoch_before);

    for p in [&tmp_selected, &tmp_unselected, &tmp_item] {
        let _ = std::fs::remove_file(p);
    }
}

#[tokio::test]
async fn cog_get_statistics_coalesces_singleflight_and_invalidates_on_change_956() {
    use std::sync::atomic::Ordering;

    let world = 20_037_508.342_789_244_f64;
    let pid = std::process::id();
    let raw_v1: Vec<u8> = (0..16 * 16).flat_map(|_| 10.0f32.to_le_bytes()).collect();
    let tmp_cog = std::env::temp_dir().join(format!("cogzilla_stats_956_{pid}.tif"));
    std::fs::write(
        &tmp_cog,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            16,
            16,
            &raw_v1,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();

    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(16 * 1024 * 1024)),
        4 * 1024 * 1024,
    ));
    let uri = format!("/cog/statistics?url={}", tmp_cog.display());

    // 1. 8 concurrent identical GET /cog/statistics requests coalesce into 1 compute.
    let mut handles = Vec::new();
    for _ in 0..8 {
        let eng = Arc::clone(&engine);
        let u = uri.clone();
        handles.push(tokio::spawn(async move { get_req(&eng, &u).await }));
    }
    let mut etag_v1 = None;
    for h in handles {
        let (st, hdrs, body) = h.await.unwrap();
        assert_eq!(
            st,
            StatusCode::OK,
            "body={}",
            String::from_utf8_lossy(&body)
        );
        let j: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(j["b1"]["mean"].as_f64().unwrap(), 10.0);
        let etag = hdrs
            .get(hyper::header::ETAG)
            .expect("GET /cog/statistics must emit ETag")
            .to_str()
            .unwrap()
            .to_string();
        if let Some(ref prev) = etag_v1 {
            assert_eq!(prev, &etag);
        } else {
            etag_v1 = Some(etag);
        }
    }
    assert_eq!(
        engine.tile_cache.misses.load(Ordering::Relaxed),
        1,
        "concurrent GET /cog/statistics must coalesce into 1 miss"
    );
    assert_eq!(
        engine.tile_cache.hits.load(Ordering::Relaxed)
            + engine.tile_cache.coalesced.load(Ordering::Relaxed),
        7
    );

    // 2. Conditional GET with matching If-None-Match returns 304 Not Modified.
    let etag_v1 = etag_v1.unwrap();
    let (st_304, _, body_304) = send_req(
        &engine,
        Method::GET,
        &uri,
        &[("if-none-match", etag_v1.as_str())],
        Bytes::new(),
    )
    .await;
    assert_eq!(st_304, StatusCode::NOT_MODIFIED);
    assert!(body_304.is_empty());

    // 3. Updating the underlying COG invalidates cached statistics and changes the ETag.
    let raw_v2: Vec<u8> = (0..32 * 32).flat_map(|_| 42.0f32.to_le_bytes()).collect();
    std::fs::write(
        &tmp_cog,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            32,
            32,
            &raw_v2,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();

    let (st_v2, hdrs_v2, body_v2) = get_req(&engine, &uri).await;
    assert_eq!(
        st_v2,
        StatusCode::OK,
        "body={}",
        String::from_utf8_lossy(&body_v2)
    );
    let j_v2: serde_json::Value = serde_json::from_slice(&body_v2).unwrap();
    assert_eq!(j_v2["b1"]["mean"].as_f64().unwrap(), 42.0);
    let etag_v2 = hdrs_v2.get(hyper::header::ETAG).unwrap().to_str().unwrap();
    assert_ne!(etag_v2, etag_v1, "ETag must change when input COG changes");
    assert_eq!(engine.tile_cache.misses.load(Ordering::Relaxed), 2);

    let _ = std::fs::remove_file(&tmp_cog);
}

#[tokio::test]
async fn mvt_and_pbf_tiles_emit_stable_etag_and_honour_if_none_match() {
    use std::sync::atomic::Ordering;

    let world = 20_037_508.342_789_244_f64;
    let pid = std::process::id();
    let w = 32usize;
    let h = 32usize;
    let mut raw = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let elev = (x as f32) * 5.0 + (y as f32) * 3.0;
            raw.extend_from_slice(&elev.to_le_bytes());
        }
    }
    let tmp_cog = std::env::temp_dir().join(format!("cogzilla_mvt_etag_1145_{pid}.tif"));
    std::fs::write(
        &tmp_cog,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            w as u32,
            h as u32,
            &raw,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();

    for (cache_bytes, label) in [
        (0usize, "cache-disabled"),
        (4 * 1024 * 1024, "cache-enabled"),
    ] {
        let engine = Arc::new(TileEngine::with_store_and_tile_cache(
            Arc::new(cogzilla_tiler::CogStore::new(16 * 1024 * 1024)),
            cache_bytes,
        ));

        for ext in ["mvt", "pbf"] {
            let uri = format!(
                "/cog/tiles/WebMercatorQuad/0/0/0.{ext}?url={}&bidx=1&algorithm=contours&increment=25",
                tmp_cog.display()
            );
            let misses_before = engine.tile_cache.misses.load(Ordering::Relaxed);
            let hits_before = engine.tile_cache.hits.load(Ordering::Relaxed);

            // 1. Initial GET emits application/vnd.mapbox-vector-tile + stable weak ETag.
            let (st1, hdrs1, body1) = get_req(&engine, &uri).await;
            assert_eq!(
                st1,
                StatusCode::OK,
                "{label} .{ext}: body={}",
                String::from_utf8_lossy(&body1)
            );
            assert_eq!(
                hdrs1.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()),
                Some("application/vnd.mapbox-vector-tile"),
                "{label} .{ext}: content-type"
            );
            assert!(
                !body1.is_empty(),
                "{label} .{ext}: expected non-empty MVT payload"
            );
            let etag1 = hdrs1
                .get(hyper::header::ETAG)
                .unwrap_or_else(|| panic!("{label} .{ext}: must emit ETag"))
                .to_str()
                .unwrap()
                .to_string();
            assert!(
                etag1.starts_with("W/\"cgz-"),
                "{label} .{ext}: unexpected etag {etag1}"
            );
            assert!(
                hdrs1.contains_key(CACHE_CONTROL),
                "{label} .{ext}: must emit Cache-Control"
            );
            assert_eq!(
                engine.tile_cache.misses.load(Ordering::Relaxed),
                misses_before + 1
            );

            // 2. Repeated unconditional GET yields the exact same ETag (and hits cache when enabled).
            let (st2, hdrs2, body2) = get_req(&engine, &uri).await;
            assert_eq!(st2, StatusCode::OK);
            assert_eq!(body2, body1);
            assert_eq!(
                hdrs2.get(hyper::header::ETAG).unwrap().to_str().unwrap(),
                etag1
            );
            if cache_bytes > 0 {
                assert_eq!(
                    engine.tile_cache.hits.load(Ordering::Relaxed),
                    hits_before + 1
                );
            }

            // 3. Matching If-None-Match (exact weak ETag) returns 304 with empty body.
            let (st_match, hdrs_match, body_match) = send_req(
                &engine,
                Method::GET,
                &uri,
                &[("if-none-match", etag1.as_str())],
                Bytes::new(),
            )
            .await;
            assert_eq!(
                st_match,
                StatusCode::NOT_MODIFIED,
                "{label} .{ext}: exact ETag must 304"
            );
            assert!(
                body_match.is_empty(),
                "{label} .{ext}: 304 body must be empty"
            );
            assert_eq!(
                hdrs_match
                    .get(hyper::header::ETAG)
                    .unwrap()
                    .to_str()
                    .unwrap(),
                etag1
            );

            // 4. Wildcard If-None-Match: * returns 304 with empty body.
            let (st_star, hdrs_star, body_star) = send_req(
                &engine,
                Method::GET,
                &uri,
                &[("if-none-match", "*")],
                Bytes::new(),
            )
            .await;
            assert_eq!(
                st_star,
                StatusCode::NOT_MODIFIED,
                "{label} .{ext}: wildcard * must 304"
            );
            assert!(
                body_star.is_empty(),
                "{label} .{ext}: 304 body must be empty"
            );
            assert_eq!(
                hdrs_star
                    .get(hyper::header::ETAG)
                    .unwrap()
                    .to_str()
                    .unwrap(),
                etag1
            );

            // 5. Non-matching If-None-Match returns 200 with full body.
            let (st_miss, _, body_miss) = send_req(
                &engine,
                Method::GET,
                &uri,
                &[("if-none-match", "\"stale-etag\"")],
                Bytes::new(),
            )
            .await;
            assert_eq!(
                st_miss,
                StatusCode::OK,
                "{label} .{ext}: mismatched ETag must 200"
            );
            assert_eq!(body_miss, body1);

            if cache_bytes > 0 {
                assert_eq!(
                    engine.tile_cache.hits.load(Ordering::Relaxed),
                    hits_before + 4,
                    "{label} .{ext}: subsequent requests must be served from tile cache"
                );
            }
        }
    }

    // Also verify /cog/contours?f=mvt (uncached to_http_response path) emits ETag and honours If-None-Match.
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let contours_uri = format!(
        "/cog/contours?url={}&bidx=1&f=mvt&increment=25",
        tmp_cog.display()
    );
    let (st_c, hdrs_c, body_c) = get_req(&engine, &contours_uri).await;
    assert_eq!(
        st_c,
        StatusCode::OK,
        "body={}",
        String::from_utf8_lossy(&body_c)
    );
    assert_eq!(
        hdrs_c.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("application/vnd.mapbox-vector-tile")
    );
    let etag_c = hdrs_c
        .get(hyper::header::ETAG)
        .expect("/cog/contours?f=mvt must emit ETag")
        .to_str()
        .unwrap()
        .to_string();
    let (st_c_304, _, body_c_304) = send_req(
        &engine,
        Method::GET,
        &contours_uri,
        &[("if-none-match", etag_c.as_str())],
        Bytes::new(),
    )
    .await;
    assert_eq!(st_c_304, StatusCode::NOT_MODIFIED);
    assert!(body_c_304.is_empty());

    let (st_c_star, _, body_c_star) = send_req(
        &engine,
        Method::GET,
        &contours_uri,
        &[("if-none-match", "*")],
        Bytes::new(),
    )
    .await;
    assert_eq!(st_c_star, StatusCode::NOT_MODIFIED);
    assert!(body_c_star.is_empty());

    let _ = std::fs::remove_file(&tmp_cog);
}

#[tokio::test]
async fn forwarded_host_trust_public_url_and_vary_prevent_cache_poisoning() {
    let world = 20_037_508.342_789_244_f64;
    let raw: Vec<u8> = (0..64 * 64).flat_map(|_| 42.0f32.to_le_bytes()).collect();
    let tmp_cog =
        std::env::temp_dir().join(format!("cogzilla_1216_vary_{}.tif", std::process::id()));
    std::fs::write(
        &tmp_cog,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            64,
            64,
            &raw,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();
    let cog_url = tmp_cog.display().to_string();

    let vary_tokens = |hdrs: &hyper::HeaderMap| -> Vec<String> {
        hdrs.get(hyper::header::VARY)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    };

    let forged_hdrs = [
        ("host", "good.example"),
        ("x-forwarded-host", "evil.example"),
        ("x-forwarded-proto", "https"),
        ("x-forwarded-prefix", "/forged"),
    ];

    // 1. Default config (trust_proxy_headers = false): ignore forged X-Forwarded-* headers,
    //    use Host, and emit Vary: Host (without X-Forwarded-*).
    let default_engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    assert!(!default_engine.trust_proxy_headers());
    assert_eq!(default_engine.public_url(), None);

    let tj_uri = format!("/cog/WebMercatorQuad/tilejson.json?url={cog_url}");
    let (st, hdrs, body) = send_req(
        &default_engine,
        Method::GET,
        &tj_uri,
        &forged_hdrs,
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let tj: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let tile_url = tj["tiles"][0].as_str().unwrap();
    assert!(
        tile_url.starts_with("http://good.example/cog/tiles/WebMercatorQuad/"),
        "got {tile_url}"
    );
    assert!(
        !tile_url.contains("evil.example") && !tile_url.contains("/forged"),
        "got {tile_url}"
    );
    let v = vary_tokens(&hdrs);
    assert!(
        v.iter().any(|t| t == "host"),
        "expected Vary to include Host: {v:?}"
    );
    assert!(
        !v.iter().any(|t| t == "x-forwarded-host"),
        "default Vary must not include X-Forwarded-Host: {v:?}"
    );

    let wmts_uri = format!("/cog/WebMercatorQuad/WMTSCapabilities.xml?url={cog_url}");
    let (st, hdrs, body) = send_req(
        &default_engine,
        Method::GET,
        &wmts_uri,
        &forged_hdrs,
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let xml = std::str::from_utf8(&body).unwrap();
    assert!(
        xml.contains("http://good.example/cog/"),
        "WMTS missing good.example: {xml}"
    );
    assert!(
        !xml.contains("evil.example") && !xml.contains("/forged"),
        "WMTS leaked forged header: {xml}"
    );
    let v = vary_tokens(&hdrs);
    assert!(
        v.iter().any(|t| t == "host"),
        "WMTS expected Vary to include Host: {v:?}"
    );

    // OGC tilesets + map HTML also ignore forged headers and send Vary: Host.
    let (st, hdrs, body) = send_req(
        &default_engine,
        Method::GET,
        &format!("/cog/tiles?url={cog_url}"),
        &forged_hdrs,
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let tiles_body = std::str::from_utf8(&body).unwrap();
    assert!(
        tiles_body.contains("http://good.example/cog/tiles/")
            && !tiles_body.contains("evil.example")
    );
    assert!(vary_tokens(&hdrs).iter().any(|t| t == "host"));

    let (st, hdrs, body) = send_req(
        &default_engine,
        Method::GET,
        &format!("/cog/WebMercatorQuad/map.html?url={cog_url}"),
        &forged_hdrs,
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let map_html = std::str::from_utf8(&body).unwrap();
    assert!(!map_html.contains("/forged/"));
    assert!(vary_tokens(&hdrs).iter().any(|t| t == "host"));

    // 2. trust_proxy_headers = true: honors X-Forwarded-* and emits all proxy headers in Vary
    //    without duplicating existing tokens (Accept, Accept-Encoding).
    let trusted_engine = Arc::new(TileEngine::new(8 * 1024 * 1024).with_trust_proxy_headers(true));
    let proxy_hdrs = [
        ("host", "internal.local:8080"),
        ("x-forwarded-host", "proxy.example"),
        ("x-forwarded-proto", "https"),
        ("x-forwarded-prefix", "/tiles"),
    ];
    let (st, hdrs, body) = send_req(
        &trusted_engine,
        Method::GET,
        &tj_uri,
        &proxy_hdrs,
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let tj: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let tile_url = tj["tiles"][0].as_str().unwrap();
    assert!(
        tile_url.starts_with("https://proxy.example/tiles/cog/tiles/WebMercatorQuad/"),
        "got {tile_url}"
    );
    let v = vary_tokens(&hdrs);
    for expected in [
        "host",
        "x-forwarded-host",
        "x-forwarded-proto",
        "x-forwarded-prefix",
    ] {
        assert_eq!(
            v.iter().filter(|t| t.as_str() == expected).count(),
            1,
            "expected exactly one '{expected}' in Vary: {v:?}"
        );
    }

    let (st, hdrs, body) = send_req(
        &trusted_engine,
        Method::GET,
        &wmts_uri,
        &proxy_hdrs,
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let xml = std::str::from_utf8(&body).unwrap();
    assert!(
        xml.contains("https://proxy.example/tiles/cog/"),
        "WMTS missing proxy URL: {xml}"
    );
    let v = vary_tokens(&hdrs);
    for expected in [
        "host",
        "x-forwarded-host",
        "x-forwarded-proto",
        "x-forwarded-prefix",
    ] {
        assert!(
            v.iter().any(|t| t == expected),
            "WMTS missing '{expected}' in Vary: {v:?}"
        );
    }

    // 3. public_url = Some("https://cdn.example.com/tiles"): overrides Host and X-Forwarded-*
    //    and omits Host / X-Forwarded-* from Vary.
    let fixed_engine = Arc::new(
        TileEngine::new(8 * 1024 * 1024)
            .with_trust_proxy_headers(true)
            .with_public_url(Some("https://cdn.example.com/tiles".into())),
    );
    let (st, hdrs, body) = send_req(
        &fixed_engine,
        Method::GET,
        &tj_uri,
        &forged_hdrs,
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let tj: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let tile_url = tj["tiles"][0].as_str().unwrap();
    assert!(
        tile_url.starts_with("https://cdn.example.com/tiles/cog/tiles/WebMercatorQuad/"),
        "got {tile_url}"
    );
    let v = vary_tokens(&hdrs);
    for forbidden in [
        "host",
        "x-forwarded-host",
        "x-forwarded-proto",
        "x-forwarded-prefix",
    ] {
        assert!(
            !v.iter().any(|t| t == forbidden),
            "fixed public_url should not vary on '{forbidden}': {v:?}"
        );
    }

    let (st, hdrs, body) = send_req(
        &fixed_engine,
        Method::GET,
        &wmts_uri,
        &forged_hdrs,
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let xml = std::str::from_utf8(&body).unwrap();
    assert!(
        xml.contains("https://cdn.example.com/tiles/cog/"),
        "WMTS missing fixed public_url: {xml}"
    );
    let v = vary_tokens(&hdrs);
    assert!(
        !v.iter().any(|t| t == "host" || t == "x-forwarded-host"),
        "fixed public_url WMTS vary: {v:?}"
    );

    let _ = std::fs::remove_file(&tmp_cog);
}

#[tokio::test]
async fn gdal_nodata_parsing_and_unsupported_photometric_1288() {
    // Helper to build a minimal georeferenced EPSG:4326 tiled 8-bit GeoTIFF with custom
    // PhotometricInterpretation and optional GDAL_NODATA ASCII tag.
    let build_geotiff = |photometric: u16, gdal_nodata: Option<&str>, pixels: &[u8]| -> Vec<u8> {
        let spp: u16 = if matches!(photometric, 2 | 6 | 8..=10) {
            3
        } else {
            1
        };
        let mut b = cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 4).raw_photometric(photometric);
        if let Some(nd) = gdal_nodata {
            b = b.nodata_str(nd);
        }
        b.build_raw_ifd(spp, 8, 1, pixels)
    };

    let pid = std::process::id();
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));

    // 1. GDAL_NODATA leading numeric prefixes: "7,0" -> 7.0, "0x07" -> 0.0, "7e0" / "  7" / "+7" -> 7.0
    // Pixels contain 4 values of 7, 4 values of 0, and 8 values of 42 so statistics verify nodata masking.
    let pixels_1b: Vec<u8> = vec![7, 7, 7, 7, 0, 0, 0, 0, 42, 42, 42, 42, 42, 42, 42, 42];
    for (tag_idx, (raw_tag, expected_nd, expected_valid_count)) in [
        ("7,0", serde_json::json!(7.0), 12u64),
        ("0x07", serde_json::json!(0.0), 12u64),
        ("7 ", serde_json::json!(7.0), 12u64),
        ("  7", serde_json::json!(7.0), 12u64),
        ("7e0", serde_json::json!(7.0), 12u64),
        ("+7", serde_json::json!(7.0), 12u64),
    ]
    .into_iter()
    .enumerate()
    {
        let p = std::env::temp_dir().join(format!("cogzilla_1288_nd_{tag_idx}_{pid}.tif"));
        std::fs::write(&p, build_geotiff(1, Some(raw_tag), &pixels_1b)).unwrap();
        let url = p.display().to_string();

        let (st, _, b) = get_req(&engine, &format!("/cog/info?url={url}")).await;
        assert_eq!(st, StatusCode::OK, "raw_tag={raw_tag:?}");
        let info: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(info["nodata_type"], "Nodata", "raw_tag={raw_tag:?}");
        assert_eq!(info["nodata_value"], expected_nd, "raw_tag={raw_tag:?}");
        assert!(info.get("nodata_raw").is_none(), "raw_tag={raw_tag:?}");

        let (st, _, b) = get_req(&engine, &format!("/cog/statistics?url={url}")).await;
        assert_eq!(st, StatusCode::OK, "stats raw_tag={raw_tag:?}");
        let stats: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(
            stats["b1"]["valid_pixels"], expected_valid_count,
            "stats raw_tag={raw_tag:?}"
        );
        let _ = std::fs::remove_file(&p);
    }

    // 2. GDAL_NODATA = "nan" and "-inf"
    for (name, raw_tag, expected_val) in [
        ("nan", "nan", serde_json::Value::Null),
        ("neginf", "-inf", serde_json::json!("-inf")),
    ] {
        let p = std::env::temp_dir().join(format!("cogzilla_1288_{name}_{pid}.tif"));
        std::fs::write(&p, build_geotiff(1, Some(raw_tag), &pixels_1b)).unwrap();
        let url = p.display().to_string();
        let (st, _, b) = get_req(&engine, &format!("/cog/info?url={url}")).await;
        assert_eq!(st, StatusCode::OK);
        let info: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(info["nodata_type"], "Nodata");
        assert_eq!(info["nodata_value"], expected_val);
        let _ = std::fs::remove_file(&p);
    }

    // 3. GDAL_NODATA with no numeric prefix ("none") is reported in /cog/info instead of dropped.
    let p_none = std::env::temp_dir().join(format!("cogzilla_1288_none_{pid}.tif"));
    std::fs::write(&p_none, build_geotiff(1, Some("none"), &pixels_1b)).unwrap();
    let url_none = p_none.display().to_string();
    let (st, _, b) = get_req(&engine, &format!("/cog/info?url={url_none}")).await;
    assert_eq!(st, StatusCode::OK);
    let info: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(info["nodata_type"], "None");
    assert_eq!(info["nodata_raw"], "none");
    let warnings = info["warnings"]
        .as_array()
        .expect("warnings array present for unparseable GDAL_NODATA");
    assert!(
        warnings
            .iter()
            .any(|w| w.as_str().is_some_and(|s| s.contains("none")))
    );
    let _ = std::fs::remove_file(&p_none);

    // 4. Unsupported photometric interpretations are refused with HTTP 501 naming the color space.
    for (code, expected_name) in [
        (8u16, "CIELab"),
        (9, "ICCLab"),
        (10, "ITULab"),
        (32803, "CFA"),
        (32844, "LogL"),
        (32845, "LogLuv"),
        (5, "CMYK"),
    ] {
        let spp: usize = if matches!(code, 8..=10) { 3 } else { 1 };
        let px = vec![128u8; 4 * 4 * spp];
        let p = std::env::temp_dir().join(format!("cogzilla_1288_photo_{code}_{pid}.tif"));
        std::fs::write(&p, build_geotiff(code, None, &px)).unwrap();
        let url = p.display().to_string();

        for ep in [
            format!("/cog/info?url={url}"),
            format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}"),
        ] {
            let (st, _, b) = get_req(&engine, &ep).await;
            assert_eq!(
                st,
                StatusCode::NOT_IMPLEMENTED,
                "expected 501 for {expected_name} on {ep}"
            );
            let body_str = std::str::from_utf8(&b).unwrap();
            assert!(
                body_str.contains(expected_name),
                "expected 501 body to name {expected_name}, got: {body_str}"
            );
        }
        let _ = std::fs::remove_file(&p);
    }
}

#[tokio::test]
async fn cog_native_profile_dedupes_collinear_vertex_inside_cell_1242() {
    // 4 x 1 EPSG:4326 raster covering [0, 0, 4, 1] with pixel values [10, 20, 30, 40].
    let tiff =
        cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 1).build_raw_ifd(1, 8, 1, &[10, 20, 30, 40]);

    let pid = std::process::id();
    let p = std::env::temp_dir().join(format!("cogzilla_1242_native_profile_{pid}.tif"));
    std::fs::write(&p, tiff).unwrap();
    let url = p.display().to_string();

    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let uri = format!("/cog/profile?url={url}&mode=native&resampling=nearest");
    let hdrs = &[("content-type", "application/json")];

    let body_base = r#"{"type":"LineString","coordinates":[[0.2,0.5],[2.8,0.5]]}"#;
    let body_collinear = r#"{"type":"LineString","coordinates":[[0.2,0.5],[0.6,0.5],[2.8,0.5]]}"#;
    let body_uturn = r#"{"type":"LineString","coordinates":[[0.2,0.5],[1.5,0.5],[0.2,0.5]]}"#;
    let body_multi =
        r#"{"type":"MultiLineString","coordinates":[[[0.2,0.5],[0.8,0.5]],[[0.3,0.5],[1.6,0.5]]]}"#;

    let (st1, _, b1) = send_req(&engine, Method::POST, &uri, hdrs, Bytes::from(body_base)).await;
    assert_eq!(
        st1,
        StatusCode::OK,
        "base body={}",
        String::from_utf8_lossy(&b1)
    );
    let j1: serde_json::Value = serde_json::from_slice(&b1).unwrap();

    let (st2, _, b2) = send_req(
        &engine,
        Method::POST,
        &uri,
        hdrs,
        Bytes::from(body_collinear),
    )
    .await;
    assert_eq!(
        st2,
        StatusCode::OK,
        "collinear body={}",
        String::from_utf8_lossy(&b2)
    );
    let j2: serde_json::Value = serde_json::from_slice(&b2).unwrap();

    assert_eq!(j1["values"], serde_json::json!([[10.0], [20.0], [30.0]]));
    assert_eq!(j2["values"], serde_json::json!([[10.0], [20.0], [30.0]]));
    let c1 = j1["coordinates"].as_array().unwrap();
    let c2 = j2["coordinates"].as_array().unwrap();
    assert_eq!(c1.len(), 3);
    assert_eq!(c2.len(), 3);
    for i in 0..3 {
        let lon1 = c1[i][0].as_f64().unwrap();
        let lon2 = c2[i][0].as_f64().unwrap();
        assert!((lon1 - lon2).abs() < 1e-6, "coord {i}: {lon1} vs {lon2}");
    }

    let (st3, _, b3) = send_req(&engine, Method::POST, &uri, hdrs, Bytes::from(body_uturn)).await;
    assert_eq!(
        st3,
        StatusCode::OK,
        "uturn body={}",
        String::from_utf8_lossy(&b3)
    );
    let j3: serde_json::Value = serde_json::from_slice(&b3).unwrap();
    assert_eq!(j3["values"], serde_json::json!([[10.0], [20.0], [10.0]]));

    let (st4, _, b4) = send_req(&engine, Method::POST, &uri, hdrs, Bytes::from(body_multi)).await;
    assert_eq!(
        st4,
        StatusCode::OK,
        "multi body={}",
        String::from_utf8_lossy(&b4)
    );
    let j4: serde_json::Value = serde_json::from_slice(&b4).unwrap();
    assert_eq!(j4["values"], serde_json::json!([[10.0], [10.0], [20.0]]));

    let _ = std::fs::remove_file(&p);
}

#[test]
fn wms_layers_validation_and_service_exception() {
    assert!(validate_wms_layers(Some("cog")).is_ok());
    assert!(validate_wms_layers(Some(" cog ")).is_ok());
    assert!(validate_wms_layers(Some("cog,cog")).is_ok());
    for bad in [
        None,
        Some(""),
        Some("   "),
        Some("nosuch"),
        Some("COG"),
        Some("cog,nosuch"),
        Some("nosuch,cog"),
        Some("cog,"),
        Some(",cog"),
    ] {
        assert!(
            validate_wms_layers(bad).is_err(),
            "expected err for {bad:?}"
        );
    }

    let (xml130, ct130) = build_wms_service_exception(
        Some("LayerNotDefined"),
        "unknown WMS layer '<bad>&'",
        WmsVersion::V1_3_0,
    );
    assert_eq!(ct130, "text/xml");
    assert!(xml130.contains(
        r#"<ServiceExceptionReport version="1.3.0" xmlns="http://www.opengis.net/ogc" "#
    ));
    assert!(
        xml130.contains(r#"<ServiceException code="LayerNotDefined">unknown WMS layer &apos;&lt;bad&gt;&amp;&apos;</ServiceException>"#),
        "{xml130}"
    );

    let (xml111, ct111) = build_wms_service_exception(
        Some("LayerNotDefined"),
        "unknown WMS layer 'nosuch'",
        WmsVersion::V1_1_1,
    );
    assert_eq!(ct111, "application/vnd.ogc.se_xml");
    assert!(xml111.contains(r#"<ServiceExceptionReport version="1.1.1">"#));
    assert!(
        xml111.contains(r#"<ServiceException code="LayerNotDefined">unknown WMS layer &apos;nosuch&apos;</ServiceException>"#),
        "{xml111}"
    );
}

#[tokio::test]
async fn wms_getmap_rejects_unknown_layers_with_layer_not_defined() {
    // 4 x 1 EPSG:4326 raster covering [0, 0, 4, 1] with pixel values [10, 20, 30, 40].
    let tiff =
        cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 1).build_raw_ifd(1, 8, 1, &[10, 20, 30, 40]);

    let pid = std::process::id();
    let p = std::env::temp_dir().join(format!("cogzilla_1243_wms_layers_{pid}.tif"));
    std::fs::write(&p, tiff).unwrap();
    let url = p.display().to_string();

    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let base = format!(
        "/cog/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&CRS=CRS:84&BBOX=0,0,4,1&WIDTH=4&HEIGHT=1&FORMAT=image/png&STYLES=&bidx=1&rescale=0,255&url={url}"
    );

    // Valid raster control: advertised layer `cog` renders PNG.
    let (st_ok, hdrs_ok, body_ok) = send_req(
        &engine,
        Method::GET,
        &format!("{base}&LAYERS=cog"),
        &[],
        Bytes::new(),
    )
    .await;
    assert_eq!(
        st_ok,
        StatusCode::OK,
        "body={}",
        String::from_utf8_lossy(&body_ok)
    );
    assert_eq!(
        hdrs_ok
            .get(hyper::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("image/png")
    );
    assert!(
        body_ok.starts_with(b"\x89PNG\r\n\x1a\n"),
        "expected PNG signature"
    );

    // Unknown, mixed, empty, and missing LAYERS all return HTTP 400 LayerNotDefined XML.
    for (label, suffix) in [
        ("unknown", "&LAYERS=unlisted-layer"),
        ("mixed-valid-invalid", "&LAYERS=cog,unlisted-layer"),
        ("mixed-invalid-valid", "&LAYERS=unlisted-layer,cog"),
        ("empty", "&LAYERS="),
        ("missing", ""),
    ] {
        let (st, hdrs, body) = send_req(
            &engine,
            Method::GET,
            &format!("{base}{suffix}"),
            &[],
            Bytes::new(),
        )
        .await;
        let xml = String::from_utf8_lossy(&body);
        assert_eq!(st, StatusCode::BAD_REQUEST, "{label}: {xml}");
        assert_eq!(
            hdrs.get(hyper::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/xml"),
            "{label}: {xml}"
        );
        assert!(xml.contains("<ServiceExceptionReport"), "{label}: {xml}");
        assert!(xml.contains(r#"code="LayerNotDefined""#), "{label}: {xml}");
    }

    // WMS 1.1.1 returns ServiceExceptionReport with application/vnd.ogc.se_xml.
    let uri_111 = format!(
        "/cog/wms?SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap&SRS=EPSG:4326&BBOX=0,0,4,1&WIDTH=4&HEIGHT=1&FORMAT=image/png&LAYERS=unlisted-layer&STYLES=&url={url}"
    );
    let (st111, hdrs111, body111) =
        send_req(&engine, Method::GET, &uri_111, &[], Bytes::new()).await;
    let xml111 = String::from_utf8_lossy(&body111);
    assert_eq!(st111, StatusCode::BAD_REQUEST, "{xml111}");
    assert_eq!(
        hdrs111
            .get(hyper::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/vnd.ogc.se_xml"),
        "{xml111}"
    );
    assert!(
        xml111.contains(r#"<ServiceExceptionReport version="1.1.1">"#),
        "{xml111}"
    );
    assert!(xml111.contains(r#"code="LayerNotDefined""#), "{xml111}");

    let _ = std::fs::remove_file(&p);
}

#[tokio::test]
async fn html_sri_csp_and_disable_html_ui_1218() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

    let assert_html_headers = |hdrs: &hyper::HeaderMap, label: &str| {
        assert_eq!(
            hdrs.get("x-content-type-options")
                .and_then(|v| v.to_str().ok()),
            Some("nosniff"),
            "{label}: missing X-Content-Type-Options: nosniff"
        );
        assert_eq!(
            hdrs.get("x-frame-options").and_then(|v| v.to_str().ok()),
            Some("SAMEORIGIN"),
            "{label}: missing X-Frame-Options: SAMEORIGIN"
        );
        let csp = hdrs
            .get("content-security-policy")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_else(|| panic!("{label}: missing Content-Security-Policy"));
        assert!(csp.contains("default-src 'self'"), "{label}: bad CSP {csp}");
        assert!(
            !csp.contains("script-src *"),
            "{label}: wildcard script-src in CSP {csp}"
        );
        assert!(
            csp.contains("frame-ancestors 'self'"),
            "{label}: missing frame-ancestors in CSP {csp}"
        );
    };

    // 1. /docs and /api.html: pinned swagger-ui-dist@5.36.0 with SHA-384 SRI + crossorigin + CSP.
    for path in ["/docs", "/api.html"] {
        let (st, hdrs, body) = send_req(
            &engine,
            Method::GET,
            path,
            &[("host", "example.com")],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{path}");
        assert_html_headers(&hdrs, path);
        let html = std::str::from_utf8(&body).unwrap();
        assert!(
            !html.contains("swagger-ui-dist@5/"),
            "{path}: floating @5 tag must not appear"
        );
        assert!(
            html.contains("swagger-ui-dist@5.36.0/swagger-ui.css"),
            "{path}"
        );
        assert!(
            html.contains("swagger-ui-dist@5.36.0/swagger-ui-bundle.js"),
            "{path}"
        );
        assert_eq!(
            html.matches("integrity=\"sha384-").count(),
            2,
            "{path}: expected 2 SRI hashes"
        );
        assert_eq!(
            html.matches("crossorigin=\"anonymous\"").count(),
            2,
            "{path}: expected 2 crossorigin attrs"
        );
    }

    // 2. /, /cog/viewer, and /cog/WebMercatorQuad/map.html: pinned maplibre-gl@4.7.1 with SRI + CSP.
    for path in [
        "/",
        "/cog/viewer?url=https://example.com/a.tif",
        "/cog/WebMercatorQuad/map.html?url=https://example.com/a.tif",
    ] {
        let (st, hdrs, body) = send_req(
            &engine,
            Method::GET,
            path,
            &[("host", "example.com"), ("accept", "text/html,*/*;q=0.8")],
            Bytes::new(),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{path}");
        assert_html_headers(&hdrs, path);
        let html = std::str::from_utf8(&body).unwrap();
        assert!(
            html.contains("maplibre-gl@4.7.1/dist/maplibre-gl.css"),
            "{path}"
        );
        assert!(
            html.contains("maplibre-gl@4.7.1/dist/maplibre-gl.js"),
            "{path}"
        );
        assert_eq!(
            html.matches("integrity=\"sha384-").count(),
            2,
            "{path}: expected 2 SRI hashes"
        );
        assert_eq!(
            html.matches("crossorigin=\"anonymous\"").count(),
            2,
            "{path}: expected 2 crossorigin attrs"
        );
    }

    // 3. OGC HTML page (/conformance?f=html): SRI on bootstrap + CSP + nosniff.
    let (st, hdrs, body) = send_req(
        &engine,
        Method::GET,
        "/conformance?f=html",
        &[("host", "example.com")],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_html_headers(&hdrs, "/conformance?f=html");
    let html = std::str::from_utf8(&body).unwrap();
    assert!(
        html.contains("integrity=\"sha384-"),
        "/conformance?f=html missing SRI"
    );
    assert!(
        html.contains("crossorigin=\"anonymous\""),
        "/conformance?f=html missing crossorigin"
    );

    // 4. disable_html_ui = true: HTML UI routes return 404 while API routes remain 200.
    let api_only = Arc::new(TileEngine::new(4 * 1024 * 1024).with_disable_html_ui(true));
    for disabled in [
        "/",
        "/index.html",
        "/docs",
        "/api.html",
        "/cog/viewer?url=https://example.com/a.tif",
        "/cog/WebMercatorQuad/map.html?url=https://example.com/a.tif",
        "/cog/map.html?url=https://example.com/a.tif",
        "/stac/viewer?url=https://example.com/item.json",
        "/zarr/WebMercatorQuad/map.html?url=https://example.com/z.zarr",
        "/conformance?f=html",
    ] {
        let (st, _, _) = send_req(
            &api_only,
            Method::GET,
            disabled,
            &[("host", "example.com"), ("accept", "text/html,*/*;q=0.8")],
            Bytes::new(),
        )
        .await;
        assert_eq!(
            st,
            StatusCode::NOT_FOUND,
            "expected 404 for {disabled} when disable_html_ui=true"
        );
    }

    // JSON/API/health routes stay 200.
    for kept in ["/healthz", "/openapi.json", "/?f=json", "/conformance"] {
        let (st, hdrs, _) = send_req(
            &api_only,
            Method::GET,
            kept,
            &[
                ("host", "example.com"),
                ("accept", "text/html,application/json;q=0.9"),
            ],
            Bytes::new(),
        )
        .await;
        assert_eq!(
            st,
            StatusCode::OK,
            "expected 200 for {kept} when disable_html_ui=true"
        );
        if kept == "/conformance" {
            let ct = hdrs
                .get(hyper::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            assert!(
                ct.starts_with("application/json"),
                "expected JSON for {kept}, got {ct}"
            );
        }
    }
}

#[tokio::test]
async fn warm_tile_revalidates_after_uri_slot_lru_eviction_1626() {
    use cogzilla_io::{CogStore, OriginLimiterPool, UriFreshness};
    use std::sync::atomic::Ordering;

    let world = 20_037_508.342_789_244_f64;
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let cog_a = std::env::temp_dir().join(format!("cogzilla_1626_a_{pid}_{nanos}.tif"));
    let cog_a_tmp = std::env::temp_dir().join(format!("cogzilla_1626_a_{pid}_{nanos}.tmp.tif"));
    let cog_b = std::env::temp_dir().join(format!("cogzilla_1626_b_{pid}_{nanos}.tif"));

    let make_cog = |val: f32| {
        let raw: Vec<u8> = (0..16 * 16).flat_map(|_| val.to_le_bytes()).collect();
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            16,
            16,
            &raw,
            [-world, -world, world, world],
            3857,
            false,
        )
    };
    std::fs::write(&cog_a, make_cog(10.0)).unwrap();
    std::fs::write(&cog_b, make_cog(20.0)).unwrap();

    // Limit open URI slots to 1 so opening cog_b LRU-evicts cog_a from datasets_by_uri
    // while leaving cog_a's encoded tile warm in TileCache.
    let store = Arc::new(CogStore::with_limits(
        16 * 1024 * 1024,
        1,
        Arc::new(OriginLimiterPool::from_env()),
    ));
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        store,
        4 * 1024 * 1024,
    ));
    let cog_a_str = cog_a.to_str().unwrap().to_string();
    let cog_b_str = cog_b.to_str().unwrap().to_string();
    let tile_uri = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={cog_a_str}&rescale=0,100");

    // 1. Warm the tile in TileCache and confirm the second request is a warm hit.
    let (st1, _, body_v1) = get_req(&engine, &tile_uri).await;
    assert_eq!(
        st1,
        StatusCode::OK,
        "body={}",
        String::from_utf8_lossy(&body_v1)
    );
    let hits_before = engine.tile_cache.hits.load(Ordering::Relaxed);
    let (st1_warm, _, body_v1_warm) = get_req(&engine, &tile_uri).await;
    assert_eq!(st1_warm, StatusCode::OK);
    assert_eq!(body_v1_warm, body_v1);
    assert_eq!(
        engine.tile_cache.hits.load(Ordering::Relaxed),
        hits_before + 1,
        "second request while URI slot is resident must be a warm TileCache hit"
    );

    // 2. Evict cog_a's URI slot via normal LRU pressure (opening cog_b with max_open_uris=1).
    let _ = engine.store.open_uri(&cog_b_str).await.unwrap();
    assert_eq!(
        engine
            .store
            .ensure_uris_fresh(std::slice::from_ref(&cog_a_str))
            .await
            .unwrap(),
        UriFreshness::Unknown,
        "cog_a URI slot must be evicted from datasets_by_uri"
    );

    // 3. Replace cog_a on disk with distinct pixel values and request the tile again.
    std::fs::write(&cog_a_tmp, make_cog(90.0)).unwrap();
    std::fs::rename(&cog_a_tmp, &cog_a).unwrap();

    let (st2, _, body_v2) = get_req(&engine, &tile_uri).await;
    let _ = std::fs::remove_file(&cog_a);
    let _ = std::fs::remove_file(&cog_b);
    assert_eq!(
        st2,
        StatusCode::OK,
        "body={}",
        String::from_utf8_lossy(&body_v2)
    );
    assert_ne!(
        body_v2, body_v1,
        "warm tile must not be served stale after its source URI slot was evicted (#1626)"
    );
}

#[test]
fn custom_colormap_empty_returns_200_and_malformed_returns_400() {
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                let world = 20_037_508.342_789_244_f64;
                let pid = std::process::id();
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                let cog_path =
                    std::env::temp_dir().join(format!("cogzilla_1849_cmap_{pid}_{nanos}.tif"));
                let raw: Vec<u8> = (0..16 * 16).flat_map(|_| 42.0f32.to_le_bytes()).collect();
                let bytes = cogzilla_tiff::geotiff::encode_geotiff_f32(
                    16,
                    16,
                    &raw,
                    [-world, -world, world, world],
                    3857,
                    false,
                );
                std::fs::write(&cog_path, bytes).unwrap();
                let url = cog_path.to_str().unwrap();
                let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));

                let base = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}&rescale=0,100");
                let (st_none, _, body_none) = get_req(&engine, &base).await;
                let (st_obj, _, body_obj) =
                    get_req(&engine, &format!("{base}&colormap=%7B%7D")).await;
                let (st_arr, _, body_arr) =
                    get_req(&engine, &format!("{base}&colormap=%5B%5D")).await;
                let (st_bad, _, _) = get_req(
                    &engine,
                    &format!("{base}&colormap=%7B%22a%22%3A%22zz%22%7D"),
                )
                .await;
                let _ = std::fs::remove_file(&cog_path);

                assert_eq!(st_none, StatusCode::OK);
                assert_eq!(
                    st_obj,
                    StatusCode::OK,
                    "empty {{}} colormap must return 200 (TiTiler parity)"
                );
                assert_eq!(
                    st_arr,
                    StatusCode::OK,
                    "empty [] colormap must return 200 (TiTiler parity)"
                );
                assert_eq!(
                    body_obj, body_none,
                    "empty {{}} colormap must render identically to no colormap"
                );
                assert_eq!(
                    body_arr, body_none,
                    "empty [] colormap must render identically to no colormap"
                );
                assert_eq!(
                    st_bad,
                    StatusCode::BAD_REQUEST,
                    "malformed colormap must return 400"
                );
            });
        })
        .unwrap()
        .join()
        .unwrap();
}

#[cfg(feature = "avif-encode")]
#[tokio::test]
async fn avif_tile_and_opt_in_accept_negotiation_791() {
    let world = 20_037_508.342_789_244;
    let raw: Vec<u8> = (0..32 * 32)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let tmp = std::env::temp_dir().join(format!("cogzilla_avif_791_{}.tif", std::process::id()));
    std::fs::write(
        &tmp,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            32,
            32,
            &raw,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();
    let base = format!(
        "/cog/tiles/WebMercatorQuad/0/0/0?url={}&rescale=0,1024",
        tmp.display()
    );
    let is_avif = |b: &[u8]| b.len() > 12 && &b[4..8] == b"ftyp" && &b[8..12] == b"avif";
    let ct = |h: &hyper::HeaderMap| h.get(CONTENT_TYPE).unwrap().to_str().unwrap().to_string();
    let vary_accept = |h: &hyper::HeaderMap| {
        h.get_all(hyper::header::VARY)
            .iter()
            .any(|v| v.to_str().unwrap().contains("Accept"))
    };

    let cached = || {
        TileEngine::with_store_and_tile_cache(
            Arc::new(cogzilla_tiler::CogStore::new(16 << 20)),
            4 << 20,
        )
    };
    let off = Arc::new(cached());
    let (st, h, b) = get_req(&off, &base.replacen("/0/0/0?", "/0/0/0.avif?", 1)).await;
    assert_eq!((st, ct(&h).as_str()), (StatusCode::OK, "image/avif"));
    assert!(is_avif(&b));
    // Negotiation is off by default: `Accept` does not change the auto-selected format.
    let (_, h, default_body) = get_req(&off, &base).await;
    let default_ct = ct(&h);
    assert_ne!(default_ct, "image/avif");
    let (_, h, _) = send_req(
        &off,
        Method::GET,
        &base,
        &[("accept", "image/avif")],
        Bytes::new(),
    )
    .await;
    assert_eq!(ct(&h), default_ct);

    let on = Arc::new(cached().with_accept_negotiation(true));
    let avif_accept = [("accept", "image/avif, image/webp, image/png")];
    let (st, h, b) = send_req(&on, Method::GET, &base, &avif_accept, Bytes::new()).await;
    assert_eq!((st, ct(&h).as_str()), (StatusCode::OK, "image/avif"));
    assert!(is_avif(&b) && vary_accept(&h));
    let etag = h
        .get(hyper::header::ETAG)
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    // The cached AVIF must not be served to a `*/*` client, which keeps the default output.
    let (st, h, b) = send_req(&on, Method::GET, &base, &[("accept", "*/*")], Bytes::new()).await;
    assert_eq!((st, ct(&h)), (StatusCode::OK, default_ct));
    assert!(b == default_body && vary_accept(&h));
    let (st, h, _) = send_req(
        &on,
        Method::GET,
        &base,
        &[avif_accept[0], ("if-none-match", etag.as_str())],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_MODIFIED);
    assert!(vary_accept(&h));
    let _ = std::fs::remove_file(&tmp);
}

#[cfg(all(feature = "jxl-encode", not(target_arch = "wasm32")))]
#[tokio::test]
async fn jxl_visual_scientific_wide_and_accept_negotiation_791() {
    use cogzilla_codec::jxl::decode_jxl_tile;
    use cogzilla_codec::{BlockLayout, ByteOrder, Compression, PlanarConfig, Predictor};
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, encode_geotiff_rgba_with_options,
        write_geotiff_typed_f64_with_options,
    };

    let world = 20_037_508.342_789_244;
    let full = [-world, -world, world, world];
    let tmp = |name: &str| {
        std::env::temp_dir().join(format!(
            "cogzilla_jxl_{name}_791_{}.tif",
            std::process::id()
        ))
    };
    let typed_cog = |name: &str, vals: &[f64], bands: usize, st: SampleType, side: u32| {
        let path = tmp(name);
        let grid = GeoTiffGridSpec {
            width: side,
            height: side,
            bbox: full,
            epsg: 3857,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        };
        std::fs::write(
            &path,
            write_geotiff_typed_f64_with_options(vals, bands, st, grid),
        )
        .unwrap();
        path
    };
    let layout = |side: u32, bands: u16, st: SampleType| BlockLayout {
        tile_width: side,
        tile_height: side,
        sample_type: st,
        samples_per_pixel: bands,
        planar_config: PlanarConfig::Chunky,
        compression: Compression::Jxl,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: if bands >= 3 { 2 } else { 1 },
        extra_samples: Vec::new(),
        jpeg_tables: None,
        is_stripped: false,
        ycbcr: None,
    };
    let decode = |b: &[u8], side: u32, bands: u16, st: SampleType| {
        decode_jxl_tile(b, &layout(side, bands, st), side, bands as usize, None)
    };
    let ct = |h: &hyper::HeaderMap| h.get(CONTENT_TYPE).unwrap().to_str().unwrap().to_string();
    let vary_accept = |h: &hyper::HeaderMap| {
        h.get_all(hyper::header::VARY)
            .iter()
            .any(|v| v.to_str().unwrap().contains("Accept"))
    };
    let tile = |path: &std::path::Path, ext: &str, extra: &str| {
        format!(
            "/cog/tiles/WebMercatorQuad/0/0/0{ext}?url={}{extra}",
            path.display()
        )
    };
    let cached = || {
        TileEngine::with_store_and_tile_cache(
            Arc::new(cogzilla_tiler::CogStore::new(32 << 20)),
            8 << 20,
        )
    };
    let off = Arc::new(cached());
    let on = Arc::new(cached().with_accept_negotiation(true));

    // Visual RGBA8 over the NE quadrant: straight alpha with RGB cleared where A == 0.
    let rgba_src: Vec<u8> = (0..64 * 64u32)
        .flat_map(|i| [(i * 3) as u8, (i * 5) as u8, (i ^ 7) as u8, 255])
        .collect();
    let rgba_path = tmp("rgba");
    std::fs::write(
        &rgba_path,
        encode_geotiff_rgba_with_options(
            64,
            64,
            &rgba_src,
            [0.0, 0.0, world, world],
            3857,
            true,
            GeoTiffWriteOptions::default(),
        ),
    )
    .unwrap();
    let (st, h, body) = get_req(&off, &tile(&rgba_path, ".jxl", "")).await;
    assert_eq!((st, ct(&h).as_str()), (StatusCode::OK, "image/jxl"));
    let rgba = decode(&body, 256, 4, SampleType::Uint8).unwrap();
    let [r, g, b, a] = [0, 1, 2, 3].map(|i| rgba[i].data.as_u8_slice().unwrap());
    assert!(a.contains(&0) && a.contains(&255));
    assert!((0..a.len()).all(|i| a[i] != 0 || (r[i], g[i], b[i]) == (0, 0, 0)));

    // Scientific lossless: 2-band uint16 round-trips bit-exact.
    let u16_vals: Vec<f64> = (0..2 * 256 * 256u32)
        .map(|i| f64::from((i * 211) & 0xFFFF))
        .collect();
    let u16_path = typed_cog("u16", &u16_vals, 2, SampleType::Uint16, 256);
    let (st, _, body) = get_req(&off, &tile(&u16_path, ".jxl", "&resampling=nearest")).await;
    assert_eq!(st, StatusCode::OK);
    let got = decode(&body, 256, 2, SampleType::Uint16).unwrap();
    for (band, plane) in got.iter().enumerate() {
        let want: Vec<u16> = u16_vals[band * 65_536..][..65_536]
            .iter()
            .map(|&v| v as u16)
            .collect();
        assert_eq!(
            plane.data.as_u16_slice().unwrap(),
            want.as_slice(),
            "band {band}"
        );
    }

    // Scientific lossless float32 in a Level 10 container: NaN payloads, -0.0, and pixels whose
    // bytes spell `\x93NUMPY` or the JXL signature all survive bit-exact.
    let f32_vals: Vec<f32> = (0..256 * 256u32)
        .map(|i| match i {
            0 => f32::from_bits(0x4D55_4E93),
            1 => f32::from_bits(0x3F00_5950),
            2 => f32::from_bits(0x3F80_0AFF),
            3..=15 => f32::from_bits(0x7FC0_1234),
            16 => -0.0,
            _ => (i % 256) as f32 * 3.125 - (i / 256) as f32 * 1.75,
        })
        .collect();
    let f32_path = tmp("f32");
    let f32_block = cogzilla_codec::jxl_encode::encode_jxl_planes(
        cogzilla_codec::jxl_encode::JxlPlanes::F32(&[&f32_vals]),
        256,
        256,
        cogzilla_codec::jxl_encode::JxlBitDepth::Float32,
        cogzilla_codec::jxl_encode::JxlEncodeOptions::lossless(),
    )
    .unwrap();
    let f32_cog = cogzilla_tiff::fixture::RawTiffBuilder::new(256, 256)
        .bps(32)
        .sample_format(3)
        .compression(50002)
        .tiled(256, 256);
    std::fs::write(
        &f32_path,
        f32_cog
            .geo_projected(3857, -world, world, (2.0 * world) / 256.0)
            .pixels_bytes(f32_block)
            .build(),
    )
    .unwrap();
    let (st, _, body) = get_req(&off, &tile(&f32_path, ".jxl", "&resampling=nearest")).await;
    assert_eq!(st, StatusCode::OK);
    assert!(body.starts_with(b"\x00\x00\x00\x0CJXL \r\n\x87\n"));
    let got = decode(&body, 256, 1, SampleType::Float32).unwrap();
    let got = got[0].data.as_f32_slice().unwrap();
    assert!(
        got.iter()
            .zip(&f32_vals)
            .all(|(g, e)| g.to_bits() == e.to_bits())
    );

    // No `bidx` keeps every band of a 16-band uint16 source (not the first three).
    let wide16: Vec<f64> = (0..16 * 256u32)
        .map(|i| f64::from((i / 256) * 1000 + (i % 256) * 3 + 7))
        .collect();
    let b16_path = typed_cog("16band", &wide16, 16, SampleType::Uint16, 16);
    let (st, _, body) = get_req(&off, &format!("/cog/bbox/{},{},{},{}/16x16.jxl?url={}&coord_crs=EPSG:3857&dst_crs=EPSG:3857&resampling=nearest", full[0], full[1], full[2], full[3], b16_path.display())).await;
    assert_eq!(st, StatusCode::OK);
    let got = decode(&body, 16, 16, SampleType::Uint16).unwrap();
    assert_eq!(got[15].data.as_u16_slice().unwrap()[0], 15_007);

    // Types wider than float32: unstyled lossless `.jxl` is a 400; styled or negotiated is visual.
    let wide_vals: Vec<f64> = (0..16 * 16)
        .map(|i| 100_000.0 + f64::from(i) * 17.25)
        .collect();
    for (name, st_wide) in [("u32", SampleType::Uint32), ("f64", SampleType::Float64)] {
        let path = typed_cog(
            name,
            &wide_vals.iter().map(|v| v.round()).collect::<Vec<_>>(),
            1,
            st_wide,
            16,
        );
        assert_eq!(
            get_req(&off, &tile(&path, ".jxl", "")).await.0,
            StatusCode::BAD_REQUEST,
            "{name}"
        );
        let (st, h, _) = get_req(&off, &tile(&path, ".jxl", "&rescale=100000,105000")).await;
        assert_eq!(
            (st, ct(&h).as_str()),
            (StatusCode::OK, "image/jxl"),
            "{name}"
        );
        let (st, h, body) = send_req(
            &on,
            Method::GET,
            &tile(&path, "", ""),
            &[("accept", "image/jxl")],
            Bytes::new(),
        )
        .await;
        assert_eq!(
            (st, ct(&h).as_str()),
            (StatusCode::OK, "image/jxl"),
            "{name}"
        );
        assert!(body.starts_with(&[0xFF, 0x0A]));
        let _ = std::fs::remove_file(&path);
    }

    // Negotiation off (TiTiler default): `Accept` leaves the extensionless default untouched.
    let extless = tile(&f32_path, "", "");
    let (_, h, default_body) = get_req(&off, &extless).await;
    let default_ct = ct(&h);
    assert_ne!(default_ct, "image/jxl");
    let (_, h, _) = send_req(
        &off,
        Method::GET,
        &extless,
        &[("accept", "image/jxl")],
        Bytes::new(),
    )
    .await;
    assert_eq!(ct(&h), default_ct);

    // Negotiation on: an unstyled float32 source gets visual 8-bit JXL with `Vary: Accept`, a 304
    // on its ETag, and a separate cache entry from WebP and wildcard clients.
    let (st, h, body) = send_req(
        &on,
        Method::GET,
        &extless,
        &[("accept", "image/jxl;q=0.9, image/webp;q=0.8")],
        Bytes::new(),
    )
    .await;
    assert_eq!((st, ct(&h).as_str()), (StatusCode::OK, "image/jxl"));
    assert!(vary_accept(&h));
    assert!(
        decode(&body, 256, 1, SampleType::Uint8).unwrap()[0]
            .data
            .as_u8_slice()
            .is_some()
    );
    let etag = h
        .get(hyper::header::ETAG)
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let (st, h, _) = send_req(
        &on,
        Method::GET,
        &extless,
        &[("accept", "image/jxl"), ("if-none-match", etag.as_str())],
        Bytes::new(),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_MODIFIED);
    assert!(vary_accept(&h));
    let (st, h, _) = send_req(
        &on,
        Method::GET,
        &extless,
        &[("accept", "image/webp"), ("if-none-match", etag.as_str())],
        Bytes::new(),
    )
    .await;
    assert_eq!((st, ct(&h).as_str()), (StatusCode::OK, "image/webp"));
    let (st, h, body) = send_req(
        &on,
        Method::GET,
        &extless,
        &[("accept", "image/jxl;q=0, image/*;q=0.8")],
        Bytes::new(),
    )
    .await;
    assert_eq!((st, ct(&h)), (StatusCode::OK, default_ct));
    assert_eq!(body, default_body);

    // OGC: WMTS and WMS capabilities advertise JXL, and WMS GetMap serves it.
    let (_, _, wmts) = get_req(
        &off,
        &format!(
            "/cog/WebMercatorQuad/WMTSCapabilities.xml?url={}&tile_format=jxl",
            rgba_path.display()
        ),
    )
    .await;
    assert!(
        std::str::from_utf8(&wmts)
            .unwrap()
            .contains("<Format>image/jxl</Format>")
    );
    let (_, _, caps) = get_req(
        &off,
        &format!(
            "/cog/wms?url={}&SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0",
            rgba_path.display()
        ),
    )
    .await;
    assert!(
        std::str::from_utf8(&caps)
            .unwrap()
            .contains("<Format>image/jxl</Format>")
    );
    let (st, h, body) = get_req(&off, &format!("/cog/wms?url={}&SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=cog&STYLES=&CRS=EPSG:3857&BBOX=0,0,{world},{world}&WIDTH=64&HEIGHT=64&FORMAT=image/jxl&TRANSPARENT=TRUE", rgba_path.display())).await;
    assert_eq!((st, ct(&h).as_str()), (StatusCode::OK, "image/jxl"));
    assert!(body.starts_with(&[0xFF, 0x0A]));

    for path in [rgba_path, u16_path, f32_path, b16_path] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
fn format_request_classifies_and_resolves_render_format() {
    use crate::http::accept::Negotiation;
    use crate::http::format::{FormatRequest, FormatSource, RenderFormat};
    use cogzilla_tiler::SampleType as T;
    let req = |ext: Option<&str>, q: &str, chosen: Option<&'static str>| {
        let mut pq = parse_query(Some(q));
        if let Some(fmt) = chosen {
            pq.negotiation = Negotiation::Chosen { fmt };
            pq.format_param = Some(fmt.into());
        }
        let parsed = crate::http::parsing::parse_pq_ext_format(
            ext.or(pq.format_param.as_deref()).unwrap_or("png"),
            &pq,
        )
        .unwrap();
        (FormatRequest::from_request(ext, &pq, parsed), pq)
    };
    let style = single((0.0, 255.0), ColormapName::Grayscale);
    let resolve = |(fr, pq): &(FormatRequest, crate::http::query::ParsedQuery), st| {
        fr.resolve(&FormatSource {
            pq,
            source_cog: None,
            style: &style,
            sample_type: st,
            allow_f64: true,
            will_retype: false,
        })
        .unwrap()
    };

    // Auto: nothing asked for. Renders RawRgba and is the only state without a content type.
    let auto = req(None, "", None);
    assert_eq!(auto.0, FormatRequest::Auto);
    assert_eq!(resolve(&auto, T::Uint8), RenderFormat::Auto);
    assert_eq!(RenderFormat::Auto.render_fmt(), OutputFormat::RawRgba);
    // An extension or `?format=` is explicit; a negotiated `Accept` winner is not.
    assert!(matches!(
        req(Some("png"), "", None).0,
        FormatRequest::Explicit {
            ct: "image/png",
            ..
        }
    ));
    assert!(matches!(
        req(None, "format=webp", None).0,
        FormatRequest::Explicit {
            ct: "image/webp",
            ..
        }
    ));
    let webp = req(None, "", Some("webp"));
    assert!(matches!(
        webp.0,
        FormatRequest::Negotiated {
            ct: "image/webp",
            ..
        }
    ));
    assert!(matches!(
        resolve(&webp, T::Uint8),
        RenderFormat::Image {
            ct: "image/webp",
            ..
        }
    ));
    assert!(matches!(
        req(Some("png"), "", Some("webp")).0,
        FormatRequest::Explicit {
            ct: "image/png",
            ..
        }
    ));

    // `.tif` / `.npy` are scientific; 16-bit sources upgrade `.png` to a 16-bit render.
    // Parsed (unstaged) `.tif` is `RawRgba`; resolve stages it exactly as the routes' pre-staged input.
    assert!(matches!(
        resolve(&req(Some("tif"), "", None), T::Float32),
        RenderFormat::Scientific {
            render_fmt: OutputFormat::RawF32,
            ct: GEOTIFF_CONTENT_TYPE,
            jxl_kind: None,
            ..
        }
    ));
    let pre_staged = (
        FormatRequest::Explicit {
            fmt: OutputFormat::RawF32,
            ct: GEOTIFF_CONTENT_TYPE,
        },
        parse_query(Some("")),
    );
    assert_eq!(
        resolve(&pre_staged, T::Float32),
        resolve(&req(Some("tif"), "", None), T::Float32)
    );
    assert!(matches!(
        resolve(&req(Some("npy"), "", None), T::Float32),
        RenderFormat::Scientific {
            render_fmt: OutputFormat::Npy,
            ..
        }
    ));
    assert_eq!(
        resolve(&req(Some("png"), "", None), T::Uint8),
        RenderFormat::Image {
            render_fmt: OutputFormat::Png,
            ct: "image/png"
        }
    );
    assert_eq!(
        resolve(&req(Some("png"), "", None), T::Uint16),
        RenderFormat::Image {
            render_fmt: OutputFormat::RawF32,
            ct: "image/png"
        }
    );

    // Unstyled `.jxl` is lossless scientific; negotiated or styled `.jxl` stays a visual image.
    if cogzilla_tiler::JXL_ENCODE_ENABLED {
        assert!(matches!(
            resolve(&req(Some("jxl"), "", None), T::Float32),
            RenderFormat::Scientific {
                render_fmt: OutputFormat::RawF32,
                jxl_kind: Some(_),
                ct: "image/jxl",
                ..
            }
        ));
        assert!(matches!(
            resolve(&req(Some("jxl"), "", None), T::Uint16),
            RenderFormat::Scientific {
                render_fmt: OutputFormat::Npy,
                jxl_kind: Some(_),
                ..
            }
        ));
        assert!(matches!(
            resolve(&req(Some("jxl"), "rescale=0,1", None), T::Float32),
            RenderFormat::Image {
                ct: "image/jxl",
                ..
            }
        ));
        assert!(matches!(
            resolve(&req(None, "", Some("jxl")), T::Float32),
            RenderFormat::Image {
                ct: "image/jxl",
                ..
            }
        ));
    }
}

#[tokio::test]
async fn dynamic_metatile_cog_route_matches_direct_tiles_across_formats() {
    let world = 20_037_508.342_789_244;
    let path = std::env::temp_dir().join(format!("cogzilla-metatile-{}.tif", std::process::id()));
    let samples: Vec<_> = (0..512_u32 * 512)
        .flat_map(|i| {
            let (x, y) = (i % 512, i / 512);
            (((x * x + y * x + y * y) % 251) as f32).to_le_bytes()
        })
        .collect();
    std::fs::write(
        &path,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            512,
            512,
            &samples,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();
    let mut engine = TileEngine::new(16 << 20);
    engine.metatiles = None;
    let direct = Arc::new(engine);
    let mut engine = TileEngine::new(16 << 20);
    engine.metatiles = Some(Arc::new(
        cogzilla_tiler::metatile::DynamicMetatileScheduler::new(std::time::Duration::from_millis(
            3,
        )),
    ));
    let grouped = Arc::new(engine);
    let urls = ["0/0.png","1/0.webp","0/1.jpg","1/1.png"].map(|tile|
        format!("/cog/tiles/WebMercatorQuad/1/{tile}?url={}&algorithm=roughness&rescale=0,255&resampling=nearest",path.display()));
    let results =
        futures_util::future::join_all(urls.iter().map(|url| get_req(&grouped, url))).await;
    for (url, (status, headers, body)) in urls.iter().zip(results) {
        let (expected_status, expected_headers, expected) = get_req(&direct, url).await;
        assert_eq!(expected_status, StatusCode::OK);
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert_eq!(
            headers[hyper::header::CONTENT_TYPE],
            expected_headers[hyper::header::CONTENT_TYPE]
        );
        if url.contains(".png") {
            let pixels = cogzilla_tiler::decode_png_rgba(&body).unwrap();
            let oracle = cogzilla_tiler::decode_png_rgba(&expected).unwrap();
            assert!(pixels == oracle, "pixel mismatch for {url}");
        } else {
            assert!(body == expected, "encoded tile mismatch for {url}");
        }
    }
    // A shared rectangular strip takes the bbox path instead of a separate XYZ render
    // for each requested coordinate. This also detects a disconnected scheduler hook.
    use std::sync::atomic::Ordering;
    assert!(
        grouped.tiler.stats.tiles_served.load(Ordering::Relaxed)
            < direct.tiler.stats.tiles_served.load(Ordering::Relaxed)
    );
    std::fs::remove_file(path).unwrap();
}

fn buffer_test_source() -> crate::http::test_support::TempTestFile {
    crate::http::test_support::TempTestFile::write_geotiff(
        "buffer",
        4326,
        [-180., -90., 180., 90.],
        1,
        cogzilla_tiler::SampleType::Uint8,
        &[42.; 256],
        16,
        16,
    )
}

const INVALID_TILE_BUFFERS: &[&str] = &[
    "-1",
    "0",
    "0.3",
    "300",
    "NaN",
    "inf",
    "256.000001",
    "0.50000001",
    "",
];

#[tokio::test]
async fn tile_buffer_http_dimensions_and_errors() {
    let source = buffer_test_source();
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let url = source.url();
    let tile = format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={url}");
    for (query, side) in [
        ("", 256u32),
        ("&buffer=0.5", 257),
        ("&buffer=1", 258),
        ("&buffer=1.5", 259),
        ("&buffer=255.5", 767),
        ("&buffer=256", 768),
    ] {
        let (status, _, body) = get_req(&engine, &format!("{tile}{query}")).await;
        assert_eq!(status, StatusCode::OK, "{query}");
        assert!(body.starts_with(b"\x89PNG\r\n\x1a\n"));
        for dim in [&body[16..20], &body[20..24]] {
            assert_eq!(dim, side.to_be_bytes(), "{query}");
        }
    }
    for value in INVALID_TILE_BUFFERS {
        let (status, _, body) = get_req(&engine, &format!("{tile}&buffer={value}")).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{value}");
        let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            err["detail"][0]["loc"],
            serde_json::json!(["query", "buffer"]),
            "{err}"
        );
    }
}

#[tokio::test]
async fn tile_buffer_zero_is_vector_only() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let source = buffer_test_source();
    for family in ["cog", "stac", "zarr", "mosaicjson"] {
        for ext in ["png", "mvt", "geojson", "pbf"] {
            let vector = ext != "png";
            if vector && family == "mosaicjson" {
                continue;
            }
            let tile = format!("/{family}/tiles/WebMercatorQuad/0/0/0.{ext}");
            for value in ["0", "-1", "0.3", "300", "NaN"] {
                let uri = format!("{tile}?url={}&buffer={value}", source.url());
                if vector && value == "0" {
                    continue;
                }
                let (status, _, body) = get_req(&engine, &uri).await;
                assert_eq!(
                    status,
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "{uri}: {}",
                    String::from_utf8_lossy(&body)
                );
                let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(
                    err["detail"][0]["loc"],
                    serde_json::json!(["query", "buffer"]),
                    "{uri}: {err}"
                );
            }
        }
    }
}

#[cfg(feature = "pgstac")]
#[tokio::test]
async fn tile_buffer_http_search_rejects_before_database_access() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let cfg =
        cogzilla_pgstac::PgStacConfig::from_connection_string("postgresql://127.0.0.1:1/dummy")
            .unwrap();
    engine.set_pgstac(Arc::new(cogzilla_pgstac::PgStac::new(cfg).unwrap()));
    for value in INVALID_TILE_BUFFERS {
        let uri =
            format!("/searches/abc/tiles/WebMercatorQuad/0/0/0.png?assets=red&buffer={value}");
        let (status, _, body) = get_req(&engine, &uri).await;
        let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{uri}: {err}");
        assert_eq!(
            err["detail"][0]["loc"],
            serde_json::json!(["query", "buffer"]),
            "{err}"
        );
    }
}

#[tokio::test]
async fn unknown_preview_extension_lists_numeric_formats() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let source = buffer_test_source();
    let (status, _, body) =
        get_req(&engine, &format!("/cog/preview.bogus?url={}", source.url())).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let err: serde_json::Value = serde_json::from_slice(&body).unwrap();
    for ext in [".bogus", ".npy", ".tif"] {
        assert!(err["detail"].to_string().contains(ext), "{err}");
    }
}

#[tokio::test]
async fn terrain_rgb_query_controls_png_codes() {
    let source = buffer_test_source(); // constant 42 m
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let tile = format!(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url={}&algorithm=terrainrgb",
        source.url()
    );
    for (params, expected) in [
        ("", [1, 136, 68, 255]), // (42 + 10000) / 0.1 = 100420
        (
            "&algorithm_params=%7B%22baseval%22%3A40%2C%22interval%22%3A0.5%7D",
            [0, 0, 4, 255],
        ),
    ] {
        let (status, _, body) = get_req(&engine, &format!("{tile}{params}")).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let (w, h, pixels) = cogzilla_tiler::decode_png_rgba(&body).unwrap();
        let center = ((h / 2 * w + w / 2) * 4) as usize;
        assert_eq!(pixels[center..center + 4], expected, "{params}");
    }
}

#[tokio::test]
async fn native_statistics_retains_samples_beyond_image_ceiling() {
    let source = crate::http::test_support::TempTestFile::write_geotiff(
        "native-stats",
        4326,
        [-180., -1., 180., 1.],
        1,
        cogzilla_tiler::SampleType::Uint8,
        &vec![42.; 8192 * 2],
        8192,
        2,
    );
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    for (size, count) in [(0, 16384.0), (1, 1.0), (1024, 1024.0)] {
        let uri = format!("/cog/statistics?url={}&max_size={size}", source.url());
        let (status, _, body) = get_req(&engine, &uri).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["b1"]["count"].as_f64(), Some(count), "{uri}");
    }
}

fn multi_url_fixture() -> (tempfile::TempDir, Arc<TileEngine>, [String; 3]) {
    let dir = tempfile::tempdir().unwrap();
    let make = |name: &str, x: f64, value: f32| {
        let path = dir.path().join(name);
        std::fs::write(
            &path,
            cogzilla_tiff::geotiff::encode_geotiff_f32(
                16,
                16,
                &value.to_le_bytes().repeat(256),
                [x, 0., x + 1., 1.],
                4326,
                false,
            ),
        )
        .unwrap();
        path.display().to_string()
    };
    let a = make("a.tif", 0., 10.);
    let b = make("b.tif", 0., 20.);
    let c = make("c.tif", 5., 30.);
    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(16 * 1024 * 1024)),
        4 * 1024 * 1024,
    ));
    (dir, engine, [a, b, c])
}

fn unit_square_feature() -> serde_json::Value {
    serde_json::json!({
        "type":"Feature","properties":{},
        "geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}
    })
}

#[tokio::test]
async fn multi_url_bbox_issue_3155() {
    let (_dir, engine, [a, _, c]) = multi_url_fixture();
    let uri = format!("/cog/bbox/0.1,0.1,0.9,0.9/8x8.npy?url={a}&url={c}");
    for (suffix, planes) in [("", 3), ("&return_mask=false", 2), ("&return_mask=true", 3)] {
        let (st, _, body) = get_req(&engine, &format!("{uri}{suffix}")).await;
        assert_eq!(st, StatusCode::OK, "{body:?}");
        let pixels = read_npy_f32(&body);
        assert_eq!(pixels.len(), planes * 64);
        assert!(pixels[..64].iter().all(|v| (v - 10.).abs() < 1e-5));
        assert!(pixels[64..128].iter().all(|p| p.is_nan()), "{pixels:?}");
        if planes == 3 {
            assert_eq!(&pixels[128..], &[f32::MAX; 64]);
        }
    }
    assert_eq!(
        get_req(
            &engine,
            &format!("/cog/bbox/2,0,3,1/8x8.npy?url={a}&url={c}")
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn multi_url_related_routes_issue_3155() {
    let (_dir, engine, [a, _, c]) = multi_url_fixture();
    for (method, path, body) in [
        (Method::GET, "preview/8x8.npy", Bytes::new()),
        (
            Method::GET,
            "map?bbox=0.1,0.1,0.9,0.9&width=8&height=8&format=npy",
            Bytes::new(),
        ),
        (
            Method::POST,
            "feature/8x8.npy",
            Bytes::from(unit_square_feature().to_string()),
        ),
    ] {
        let sep = if path.contains('?') { '&' } else { '?' };
        let uri = format!("/cog/{path}{sep}url={a}&url={c}&return_mask=false");
        let (st, _, data) = send_req(&engine, method, &uri, &[], body).await;
        assert_eq!(st, StatusCode::OK, "{uri} {data:?}");
        let pixels = read_npy_f32(&data);
        assert_eq!(pixels.len(), 128, "{uri}");
        assert!(pixels[..64].iter().all(|v| (v - 10.).abs() < 1e-5), "{uri}");
        assert!(pixels[64..].iter().all(|v| v.is_nan()), "{uri}");
    }
}

#[tokio::test]
async fn multi_url_statistics_issue_3155() {
    let (_dir, engine, [a, b, _]) = multi_url_fixture();
    let feature = unit_square_feature();
    let collection = serde_json::json!({"type":"FeatureCollection","features":[feature]});
    for (method, payload, pointer) in [
        (Method::GET, String::new(), ""),
        (Method::POST, feature.to_string(), "/properties/statistics"),
        (
            Method::POST,
            collection.to_string(),
            "/features/0/properties/statistics",
        ),
    ] {
        for (query, key, mean) in [
            ("", "b2", 20.),
            ("&bidx=2", "b2", 20.),
            ("&expression=b1%2Bb2", "b1", 30.),
            ("&bidx=2&dst_crs=EPSG:3857", "b2", 20.),
            ("&algorithm=max", "b1", 20.),
        ] {
            let uri = format!("/cog/statistics?url={a}&url={b}{query}");
            let (st, _, body) = send_req(
                &engine,
                method.clone(),
                &uri,
                &[],
                Bytes::from(payload.clone()),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "{uri} {body:?}");
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let stats = json.pointer(pointer).unwrap_or_else(|| panic!("{json}"));
            assert_eq!(stats[key]["mean"].as_f64(), Some(mean), "{uri} {json}");
            if query.is_empty() {
                assert_eq!(stats["b1"]["mean"].as_f64(), Some(10.));
                assert_eq!(stats["b1"]["description"], "b1", "{uri}");
                assert_eq!(stats["b2"]["description"], "b2", "{uri}");
            } else {
                assert_eq!(stats.as_object().unwrap().len(), 1);
            }
        }
    }
}

#[tokio::test]
async fn multi_url_zones_issue_3155() {
    let (dir, engine, [a, _, c]) = multi_url_fixture();
    let zones = dir.path().join("zones.fgb");
    let ring = vec![[5., 0.], [6., 0.], [6., 1.], [5., 1.], [5., 0.]];
    std::fs::write(
        &zones,
        cogzilla_catalog::zones::test_fgb_builder::build_polygon_fgb(
            &[([5., 0., 6., 1.], vec![ring], Default::default())],
            &[],
            Some(4326),
            None,
            16,
        ),
    )
    .unwrap();
    let uri = format!(
        "/cog/statistics?url={a}&url={c}&bidx=2&zones_url={}",
        zones.display()
    );
    let (st, _, body) = send_req(&engine, Method::POST, &uri, &[], Bytes::new()).await;
    assert_eq!(st, StatusCode::OK, "{body:?}");
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        json["features"][0]["properties"]["statistics"]["b2"]["mean"].as_f64(),
        Some(30.),
        "{json}"
    );
}

#[tokio::test]
async fn analytics_wide_integer_points_and_profile_3220() {
    use serde_json::json;
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let dir = tempfile::tempdir().unwrap();
    let signed = [
        i64::MIN,
        4611686018427387911,
        9007199254740994,
        -9007199254740993,
    ];
    let unsigned = [u64::MAX, 9007199254740993, 1 << 63, 4611686018427387911];
    for (format, bits, expected) in [
        (2, signed.map(|v| v as u64), json!(signed.map(|v| [v]))),
        (1, unsigned, json!(unsigned.map(|v| [v]))),
    ] {
        let path = dir.path().join(format!("{format}.tif"));
        let pixels: Vec<_> = bits.into_iter().flat_map(u64::to_le_bytes).collect();
        std::fs::write(
            &path,
            cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 1).build_raw_ifd(1, 64, format, &pixels),
        )
        .unwrap();
        for (route, geom) in [
            (
                "points",
                json!({"type":"MultiPoint","coordinates":[[0.5,0.5],[-1.5,0.5],[1.5,0.5],[2.5,0.5],[3.5,0.5]]}),
            ),
            (
                "profile",
                json!({"type":"LineString","coordinates":[[0.5,0.5],[3.5,0.5]]}),
            ),
        ] {
            let mode = if route == "profile" {
                "&mode=native"
            } else {
                ""
            };
            let uri = format!(
                "/cog/{route}?url={}&resampling=nearest{mode}",
                path.display()
            );
            let (status, _, body) = send_req(
                &engine,
                Method::POST,
                &uri,
                &[("content-type", "application/json")],
                Bytes::from(geom.to_string()),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body:?}");
            let doc: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let mut rows = expected.clone();
            if route == "points" {
                rows.as_array_mut().unwrap().insert(1, json!([null]));
            }
            assert_eq!(doc["values"], rows, "{uri}");
        }
    }
}
