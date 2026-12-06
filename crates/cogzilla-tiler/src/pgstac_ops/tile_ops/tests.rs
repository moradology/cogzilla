use super::*;

use cogzilla_io::MemoryByteStore;
use cogzilla_tiff::fixture::GeoTiffBuilder;

use crate::pgstac_ops::encoding::GEOTIFF_CONTENT_TYPE;

#[allow(clippy::too_many_arguments)]
fn make_cog(
    bands: usize,
    w: u32,
    h: u32,
    bbox: [f64; 4],
    epsg: u16,
    kind: SampleType,
    nodata: Option<f64>,
    pixel_fn: impl Fn(usize, u32, u32) -> f64,
) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .epsg(epsg)
        .nodata(nodata)
        .build_typed_f64_fn(kind, bands, pixel_fn)
}

fn base_params<'a>(
    scenes: &'a [Vec<String>],
    specs: &'a [AssetSpec],
    tile: TileCoord,
) -> WebMercatorTileParams<'a> {
    WebMercatorTileParams {
        output_dtype: None,
        scenes,
        specs,
        tile,
        dim: 256,
        explicit: "png",
        tiff: false,
        auto_format: false,
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        asset_as_band: false,
        selection: None,
        quality_expr: None,
        expression: None,
        has_algorithm: false,
        nodata: None,
        unscale: false,
        return_mask: true,
        jpeg_quality: 85,
        colormap: ColormapName::Grayscale,
        colormap_explicit: false,
        custom: None,
        color_formula: None,
        has_rescale: false,
        planes_wanted: false,
        planes_can: false,
        planes_preferred: false,
        index: false,
        geotiff_opts: GeoTiffWriteOptions::default(),
    }
}

fn parse_fmt(ext: &str) -> Result<(OutputFormat, &'static str), TilerError> {
    match ext {
        "png" => Ok((OutputFormat::Png, "image/png")),
        "jpg" | "jpeg" => Ok((OutputFormat::Jpeg { quality: 85 }, "image/jpeg")),
        "npy" => Ok((OutputFormat::Npy, "application/x-binary")),
        "f32" | "raw" | "bin" => Ok((OutputFormat::RawF32, "application/octet-stream")),
        other => Err(TilerError::BadRequest(format!("unknown format {other}"))),
    }
}

fn paint_grey(_req: &RenderStyle, sel: &Selected, pixels: usize) -> Option<Vec<u8>> {
    let mut rgba = vec![0u8; pixels * 4];
    if sel.bands >= 1 && sel.values.len() >= pixels {
        for i in 0..pixels {
            let v = sel.values[i];
            if v.is_finite() {
                let b = v.clamp(0.0, 255.0).round() as u8;
                rgba[i * 4] = b;
                rgba[i * 4 + 1] = b;
                rgba[i * 4 + 2] = b;
                rgba[i * 4 + 3] = 255;
            }
        }
    }
    Some(rgba)
}

#[allow(clippy::type_complexity)]
fn make_callbacks(
    tile: TileCoord,
    dim: u32,
    fmt: OutputFormat,
    ct: &'static str,
    allow_paint: bool,
) -> WebMercatorTileCallbacks<
    impl FnOnce(&str) -> Result<(OutputFormat, &'static str), TilerError>,
    impl FnOnce() -> Result<Vec<(f32, f32)>, TilerError>,
    impl FnOnce() -> Result<Option<(f32, f32)>, TilerError>,
    impl FnOnce(u16, SampleType, &Arc<OpenedCog>) -> Result<(TileRequest, &'static str), TilerError>,
    impl Fn(&OpenedCog, &RenderStyle) -> bool,
    impl Fn(&RenderStyle, SampleType) -> bool,
    impl Fn(&RenderStyle, &Selected, usize) -> Option<Vec<u8>>,
    impl FnOnce(Bytes, &'static str, OutputFormat, u32, [f64; 4]) -> Bytes,
    impl FnOnce(&[SampleType], bool) -> Option<SampleType>,
    impl Fn(&PlanesTile, SampleType, bool) -> SampleType,
> {
    WebMercatorTileCallbacks {
        parse_format: parse_fmt,
        numeric_rescales: || Ok(vec![]),
        first_numeric_rescale: || Ok(Some((0.0, 255.0))),
        build_tile_request: move |default_bands: u16, _st: SampleType, _cog: &Arc<OpenedCog>| {
            let bands = if default_bands >= 3 {
                RenderStyle::Rgb {
                    bands_1based: [1, 2, 3],
                    rescale_min: [0.0; 3],
                    rescale_max: [255.0; 3],
                }
            } else {
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 255.0),
                    colormap: ColormapName::Grayscale,
                }
            };
            Ok((
                TileRequest {
                    tile,
                    tile_size: dim,
                    bands,
                    resample: ResampleMode::Nearest,
                    format: fmt,
                    unscale: false,
                },
                ct,
            ))
        },
        has_embedded_palette: |_cog: &OpenedCog, _bands: &RenderStyle| false,
        reads_whole_numbers: |_bands: &RenderStyle, st: SampleType| {
            !matches!(st, SampleType::Float16 | SampleType::Float32 | SampleType::Float64)
        },
        paint_selected: move |req: &RenderStyle, sel: &Selected, px: usize| {
            if allow_paint {
                paint_grey(req, sel, px)
            } else {
                None
            }
        },
        wrap_geotiff: |bytes: Bytes, _ct: &'static str, _fmt: OutputFormat, _dim: u32, _bounds: [f64; 4]| bytes,
        resolve_array_kind: |reads: &[SampleType], is_math: bool| {
            if is_math {
                Some(SampleType::Float32)
            } else {
                reads.first().copied()
            }
        },
        resolve_planes_kind: |_job: &PlanesTile, widest: SampleType, _math: bool| widest,
    }
}

#[test]
fn callbacks_debug_impl_formats() {
    let cb = make_callbacks(TileCoord { z: 2, x: 1, y: 1 }, 256, OutputFormat::Png, "image/png", true);
    let dbg = format!("{cb:?}");
    assert!(dbg.contains("WebMercatorTileCallbacks"));
}

#[tokio::test]
async fn planes_branch_renders_png_npy_jpg_odd_size_and_rejects_unsupported() {
    let tile = TileCoord { z: 2, x: 1, y: 1 };
    let (w, s, e, n) = tile_bounds_3857(tile);
    let store = MemoryByteStore::new();
    let uri = "mem://tile_ops_planes_3857.tif";
    store.insert(
        uri,
        make_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 120.0),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![uri.to_string()]];
    let specs = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];

    // has_algorithm rejected in planes branch
    let mut p = base_params(&scenes, &specs, tile);
    p.planes_wanted = true;
    p.has_algorithm = true;
    let err = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
    )
    .await
    .expect_err("algorithm in planes branch must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // RawF32 rejected in planes branch
    let mut p = base_params(&scenes, &specs, tile);
    p.planes_wanted = true;
    p.explicit = "f32";
    let err = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 256, OutputFormat::RawF32, "application/octet-stream", true),
    )
    .await
    .expect_err("raw format in planes branch must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // PNG render via planes branch
    let mut p = base_params(&scenes, &specs, tile);
    p.planes_wanted = true;
    p.dim = 16;
    p.explicit = "png";
    let (png, ct) = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 16, OutputFormat::Png, "image/png", true),
    )
    .await
    .expect("planes PNG");
    assert_eq!(ct, "image/png");
    assert_eq!(&png[..4], b"\x89PNG");

    // NPY render via planes branch
    let mut p = base_params(&scenes, &specs, tile);
    p.planes_wanted = true;
    p.dim = 16;
    p.explicit = "npy";
    let (npy, ct_npy) = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 16, OutputFormat::Npy, "application/x-binary", true),
    )
    .await
    .expect("planes NPY");
    assert_eq!(ct_npy, "application/x-binary");
    assert_eq!(&npy[..6], b"\x93NUMPY");

    // Explicit "jpg" rewrites content-type to image/jpg
    let mut p = base_params(&scenes, &specs, tile);
    p.planes_wanted = true;
    p.dim = 16;
    p.explicit = "jpg";
    let (jpg, ct_jpg) = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 16, OutputFormat::Jpeg { quality: 85 }, "image/jpeg", true),
    )
    .await
    .expect("planes JPG");
    assert_eq!(ct_jpg, "image/jpg");
    assert_eq!(&jpg[..2], b"\xff\xd8");

    // odd_size (dim=64, planes_can=true) automatically routes into planes branch
    let mut p = base_params(&scenes, &specs, tile);
    p.planes_wanted = false;
    p.planes_can = true;
    p.dim = 64;
    p.explicit = "png";
    let (odd_png, odd_ct) = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 64, OutputFormat::Png, "image/png", true),
    )
    .await
    .expect("odd_size planes PNG");
    assert_eq!(odd_ct, "image/png");
    assert_eq!(&odd_png[..4], b"\x89PNG");
}

#[tokio::test]
async fn mosaic_branch_validation_errors() {
    let tile = TileCoord { z: 2, x: 1, y: 1 };
    let (w, s, e, n) = tile_bounds_3857(tile);
    let store = MemoryByteStore::new();
    let uri_3b = "mem://tile_ops_val_3b.tif";
    let uri_1b = "mem://tile_ops_val_1b.tif";
    store.insert(
        uri_3b,
        make_cog(3, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 100.0),
    );
    store.insert(
        uri_1b,
        make_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 100.0),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes_3b = vec![vec![uri_3b.to_string()]];
    let scenes_1b = vec![vec![uri_1b.to_string()]];
    let specs = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];

    // Invalid color_formula
    let mut p = base_params(&scenes_1b, &specs, tile);
    p.color_formula = Some("BogusFormula ???");
    let err = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
    )
    .await
    .expect_err("invalid color_formula must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // asset_as_band on multiband COG
    let mut p = base_params(&scenes_3b, &specs, tile);
    p.asset_as_band = true;
    let err = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
    )
    .await
    .expect_err("asset_as_band on 3-band COG must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Non-256/512 tile size when planes_can is false
    let mut p = base_params(&scenes_1b, &specs, tile);
    p.dim = 128;
    p.planes_can = false;
    let err = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 128, OutputFormat::Png, "image/png", true),
    )
    .await
    .expect_err("dim=128 without planes_can must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Terrain guard when selection is Some and paint_selected returns None
    let mut p = base_params(&scenes_1b, &specs, tile);
    p.selection = Some(Selection::Mean);
    let err = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 256, OutputFormat::Png, "image/png", false),
    )
    .await
    .expect_err("selection with non-paintable terrain must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // RawF32 with selection != None is rejected
    let mut p = base_params(&scenes_1b, &specs, tile);
    p.selection = Some(Selection::Mean);
    p.explicit = "f32";
    let err = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 256, OutputFormat::RawF32, "application/octet-stream", true),
    )
    .await
    .expect_err("raw f32 with selection must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Exact formula path with non-paintable bands returns BadRequest
    let mut p = base_params(&scenes_1b, &specs, tile);
    p.color_formula = Some("Gamma RGB 1.2");
    let err = render_web_mercator_mosaic_tile(
        &tiler,
        &p,
        make_callbacks(tile, 256, OutputFormat::Png, "image/png", false),
    )
    .await
    .expect_err("exact formula with non-paintable bands must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[tokio::test]
async fn mosaic_branch_renders_png_geotiff_and_npy_paths() {
    let tile = TileCoord { z: 2, x: 1, y: 1 };
    let (w, s, e, n) = tile_bounds_3857(tile);
    let store = MemoryByteStore::new();
    let uri_u16 = "mem://tile_ops_mosaic_u16.tif";
    store.insert(
        uri_u16,
        make_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint16, None, |_, _, _| 100.0),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![uri_u16.to_string()]];
    let specs = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];

    // Standard PNG
    let p_png = base_params(&scenes, &specs, tile);
    let (png, ct_png) = render_web_mercator_mosaic_tile(
        &tiler,
        &p_png,
        make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
    )
    .await
    .expect("mosaic PNG");
    assert_eq!(ct_png, "image/png");
    assert_eq!(&png[..4], b"\x89PNG");

    // GeoTIFF wrapper (tiff: true)
    let mut p_tif = base_params(&scenes, &specs, tile);
    p_tif.tiff = true;
    p_tif.explicit = "npy";
    let (tif, ct_tif) = render_web_mercator_mosaic_tile(
        &tiler,
        &p_tif,
        make_callbacks(tile, 256, OutputFormat::Npy, "application/x-binary", true),
    )
    .await
    .expect("mosaic GeoTIFF from NPY");
    assert_eq!(ct_tif, GEOTIFF_CONTENT_TYPE);
    assert!(tif.starts_with(b"II\x2a\x00") || tif.starts_with(b"MM\x00\x2a"));

    // NPY fast path without rescale preserves Uint16 (<u2)
    let mut p_npy = base_params(&scenes, &specs, tile);
    p_npy.explicit = "npy";
    let (npy, ct_npy) = render_web_mercator_mosaic_tile(
        &tiler,
        &p_npy,
        make_callbacks(tile, 256, OutputFormat::Npy, "application/x-binary", true),
    )
    .await
    .expect("mosaic NPY uint16");
    assert_eq!(ct_npy, "application/x-binary");
    assert_eq!(&npy[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
    let hdr = std::str::from_utf8(&npy[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("<u2"), "expected <u2 dtype in header: {hdr}");

    // NPY fast path with has_rescale outputs Uint8 (|u1)
    let mut p_npy_rs = base_params(&scenes, &specs, tile);
    p_npy_rs.explicit = "npy";
    p_npy_rs.has_rescale = true;
    let (npy_rs, ct_rs) = render_web_mercator_mosaic_tile(
        &tiler,
        &p_npy_rs,
        make_callbacks(tile, 256, OutputFormat::Npy, "application/x-binary", true),
    )
    .await
    .expect("mosaic NPY rescaled uint8");
    assert_eq!(ct_rs, "application/x-binary");
    let hdr_len = u16::from_le_bytes([npy_rs[8], npy_rs[9]]) as usize;
    let hdr = std::str::from_utf8(&npy_rs[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("|u1"), "expected |u1 dtype in header: {hdr}");
}

#[tokio::test]
async fn first_npy_tile_reads_only_until_it_is_covered() {
    use crate::mosaic::loader::gated_store::{GateMode, GatedStore};

    let tile = TileCoord { z: 2, x: 1, y: 1 };
    let dim = 256;
    let (w, s, e, n) = tile_bounds_3857(tile);
    let bbox = [w, s, e, n];
    let mem = MemoryByteStore::new();
    let full = "mem://first/full.tif";
    let hole = "mem://first/hole.tif";
    let wide = "mem://first/wide.tif";
    let rear = "mem://first/rear.tif";
    mem.insert(full, make_cog(1, 8, 8, bbox, 3857, SampleType::Uint8, None, |_, _, _| 7.0));
    mem.insert(hole, make_cog(1, 8, 8, bbox, 3857, SampleType::Uint8, Some(0.0), |_, x, _| {
        if x < 4 { 7.0 } else { 0.0 }
    }));
    mem.insert(wide, make_cog(1, 8, 8, bbox, 3857, SampleType::Int32, None, |_, _, _| 16_777_217.0));
    mem.insert(rear, make_cog(1, 8, 8, bbox, 3857, SampleType::Float64, None, |_, _, _| 1.25));
    let specs = [AssetSpec { name: "data".into(), indexes: Some(vec![1]), expression: None }];

    for planes_wanted in [false, true] {
        for (front, descr, filled_right, expected_opens) in [
            (full, "|u1", 7, vec![full]),
            (hole, "<i4", 16_777_217, vec![hole, wide]),
        ] {
            let scenes: Vec<_> = [front, wide, rear].map(|href| vec![href.to_owned()]).into();
            let store = GatedStore::new(mem.clone(), GateMode::Exact(front.into()), None);
            let tiler = TilerContext::new(store.clone(), 0);
            let mut p = base_params(&scenes, &specs, tile);
            p.explicit = "npy";
            p.planes_wanted = planes_wanted;
            p.return_mask = false;
            let render = render_web_mercator_mosaic_tile(
                &tiler, &p, make_callbacks(tile, dim, OutputFormat::Npy, "application/x-binary", true),
            );
            tokio::pin!(render);
            tokio::select! {
                biased;
                _ = &mut render => panic!("front scene must wait for release"),
                _ = std::future::ready(()) => {}
            }
            tokio::task::yield_now().await;
            assert_eq!(*store.opened.lock().unwrap(), [front]);
            store.release();

            let (npy, _) = render.await.unwrap();
            let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
            let header = std::str::from_utf8(&npy[10..start]).unwrap();
            assert!(header.contains(descr), "{header}");
            let sample = |i| {
                if descr == "|u1" {
                    i32::from(npy[start + i])
                } else {
                    let offset = start + i * 4;
                    i32::from_le_bytes(npy[offset..offset + 4].try_into().unwrap())
                }
            };
            assert_eq!((sample(0), sample(dim as usize / 2)), (7, filled_right));
            let mut opened = store.opened.lock().unwrap().clone();
            opened.dedup();
            assert_eq!(opened, expected_opens);
        }
    }
}

/// #2059: each resampled integer scene rounds as read before the pixel selection.
#[tokio::test]
async fn mosaic_branch_rounds_resampled_uint8_scenes_2059() {
    let tile = TileCoord { z: 2, x: 1, y: 1 };
    let (w, s, e, _) = tile_bounds_3857(tile);
    let res = (e - w) / 256.0;
    // 0.3 of a pixel off the tile's grid: columns of 18 and 20 read as 18.6 and 19.4.
    let bbox = [w - 4.3 * res, s - 4.0 * res, w + 259.7 * res, s + 260.0 * res];
    let store = MemoryByteStore::new();
    let uris = ["mem://tile_ops_2059_a.tif", "mem://tile_ops_2059_b.tif"];
    for (uri, low) in uris.into_iter().zip([18.0, 20.0]) {
        let column = |_, x: u32, _| low + 2.0 * f64::from(x % 2);
        store.insert(uri, make_cog(1, 264, 264, bbox, 3857, SampleType::Uint8, None, column));
    }
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes: Vec<Vec<String>> = uris.iter().map(|u| vec![u.to_string()]).collect();
    let specs = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];
    let mut p = base_params(&scenes, &specs, tile);
    p.selection = Some(Selection::Mean);
    p.resampling = ResampleMode::Bilinear;
    p.return_mask = false;
    for (explicit, fmt, ct) in [("png", OutputFormat::Png, "image/png"), ("npy", OutputFormat::Npy, "application/x-binary")] {
        p.explicit = explicit;
        let (out, _) = render_web_mercator_mosaic_tile(&tiler, &p, make_callbacks(tile, 256, fmt, ct, true))
            .await
            .unwrap();
        let got: Vec<u8> = if fmt == OutputFormat::Png {
            let (_, _, rgba) = cogzilla_codec::png::decode_png_rgba(&out).unwrap();
            rgba.iter().step_by(4).copied().collect()
        } else {
            let body = 10 + usize::from(u16::from_le_bytes([out[8], out[9]]));
            assert!(std::str::from_utf8(&out[10..body]).unwrap().contains("'|u1'"));
            out[body..].to_vec()
        };
        // Each scene rounds to 19 and 21: a mean of 20, not 19 from 19.6.
        let off = got.iter().filter(|&&v| v != 20).count();
        assert_eq!(off, 0, "{explicit}: {:?}", &got[..4]);
    }
}

#[tokio::test]
async fn mosaic_branch_selection_and_exact_formula() {
    let tile = TileCoord { z: 2, x: 1, y: 1 };
    let (w, s, e, n) = tile_bounds_3857(tile);
    let store = MemoryByteStore::new();
    let uri_a = "mem://tile_ops_sel_a.tif";
    let uri_b = "mem://tile_ops_sel_b.tif";
    store.insert(
        uri_a,
        make_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 40.0),
    );
    store.insert(
        uri_b,
        make_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 80.0),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![uri_a.to_string()], vec![uri_b.to_string()]];
    let specs = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];

    // Selection::Mean -> PNG
    let mut p_mean = base_params(&scenes, &specs, tile);
    p_mean.selection = Some(Selection::Mean);
    let (png, ct) = render_web_mercator_mosaic_tile(
        &tiler,
        &p_mean,
        make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
    )
    .await
    .expect("selection Mean PNG");
    assert_eq!(ct, "image/png");
    assert_eq!(&png[..4], b"\x89PNG");

    // Selection::Count -> NPY Uint8
    let mut p_cnt = base_params(&scenes, &specs, tile);
    p_cnt.selection = Some(Selection::Count);
    p_cnt.explicit = "npy";
    let (npy_cnt, ct_cnt) = render_web_mercator_mosaic_tile(
        &tiler,
        &p_cnt,
        make_callbacks(tile, 256, OutputFormat::Npy, "application/x-binary", true),
    )
    .await
    .expect("selection Count NPY");
    assert_eq!(ct_cnt, "application/x-binary");
    assert_eq!(&npy_cnt[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([npy_cnt[8], npy_cnt[9]]) as usize;
    let hdr = std::str::from_utf8(&npy_cnt[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("|u1"), "expected |u1 dtype for Count: {hdr}");

    // Selection::Mean + has_rescale -> NPY Uint8
    let mut p_rs = base_params(&scenes, &specs, tile);
    p_rs.selection = Some(Selection::Mean);
    p_rs.explicit = "npy";
    p_rs.has_rescale = true;
    let (npy_rs, _) = render_web_mercator_mosaic_tile(
        &tiler,
        &p_rs,
        make_callbacks(tile, 256, OutputFormat::Npy, "application/x-binary", true),
    )
    .await
    .expect("selection Mean rescaled NPY");
    assert_eq!(&npy_rs[..6], b"\x93NUMPY");

    // Exact formula path (selection: None, color_formula: Some(...), single greyscale band)
    let mut p_exact = base_params(&scenes, &specs, tile);
    p_exact.color_formula = Some("Gamma RGB 1.2");
    let (png_exact, ct_exact) = render_web_mercator_mosaic_tile(
        &tiler,
        &p_exact,
        make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
    )
    .await
    .expect("exact formula PNG");
    assert_eq!(ct_exact, "image/png");
    assert_eq!(&png_exact[..4], b"\x89PNG");
}
