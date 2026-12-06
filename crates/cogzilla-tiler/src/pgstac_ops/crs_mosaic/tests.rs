use super::*;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::ColormapName;
use cogzilla_tiff::fixture::GeoTiffBuilder;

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

fn base_params<'a>(scenes: &'a [Vec<String>], bbox: [f64; 4], dst_crs: &'a CrsModel) -> CrsMosaicParams<'a> {
    CrsMosaicParams {
        scenes,
        bbox,
        dst_crs,
        dst_epsg: 4326,
        fixed_dims: Some((8, 8)),
        size: PartSize::Query { max_size: None, width: Some(8), height: Some(8) },
        mask: None,
        asset_as_band: false,
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        selection: None,
        quality_expr: None,
        nodata: None,
        unscale: false,
        colormap_explicit: false,
        custom_lut: None,
        color_formula: None,
        has_rescale: false,
        want_array: false,
        tiff: false,
        has_expr: false,
        has_algorithm: false,
        format: None,
        explicit_jpg: false,
        jpeg_quality: 85,
        return_mask: true,
        geotiff_opts: GeoTiffWriteOptions::default(),
        tiff_raw_values: false,
    }
}

#[allow(clippy::type_complexity)]
fn default_single_band_callbacks() -> CrsMosaicCallbacks<
    impl FnMut(&OpenedCog, usize) -> Result<(RenderStyle, bool, bool), TilerError>,
    impl FnMut(&mut RenderStyle, &[Arc<OpenedCog>]),
    impl Fn(&RenderStyle, &Selected, usize) -> Option<Vec<u8>>,
    impl FnOnce(&[SampleType]) -> SampleType,
> {
    CrsMosaicCallbacks {
        build_bands: |cog: &OpenedCog, _n: usize| {
            let st = cog.index.full_res().sample_type;
            let whole = !matches!(st, SampleType::Float16 | SampleType::Float32 | SampleType::Float64);
            let req = if cog.index.full_res().samples_per_pixel >= 3 {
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
            Ok((req, false, whole))
        },
        apply_unscale: |_req: &mut RenderStyle, _cogs: &[Arc<OpenedCog>]| {},
        paint_selected: |_req: &RenderStyle, sel: &Selected, pixels: usize| {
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
        },
        resolve_raw_st: |reads: &[SampleType]| reads.first().copied().unwrap_or(SampleType::Float32),
    }
}

#[test]
fn callbacks_debug_impl_formats() {
    let cb = default_single_band_callbacks();
    let dbg = format!("{cb:?}");
    assert!(dbg.contains("CrsMosaicCallbacks"));
}

#[tokio::test]
async fn open_first_scene_cogs_detects_alpha_and_applies_nodata() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let uri_1b = "mem://crs_mosaic_open_1b.tif";
    let uri_2b = "mem://crs_mosaic_open_2b.tif";
    let uri_3b = "mem://crs_mosaic_open_3b.tif";
    let uri_4b = "mem://crs_mosaic_open_4b.tif";
    store.insert(uri_1b, make_cog(1, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 10.0));
    store.insert(uri_2b, make_cog(2, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 20.0));
    store.insert(uri_3b, make_cog(3, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 30.0));
    store.insert(uri_4b, make_cog(4, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 40.0));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    let (cogs1, alpha1) = open_first_scene_cogs(&tiler, &[uri_1b.into()], Some(0.0)).await.unwrap();
    assert_eq!(cogs1.len(), 1);
    assert!(!alpha1);
    assert_eq!(cogs1[0].index.nodata, Some(0.0));

    let (_, alpha2) = open_first_scene_cogs(&tiler, &[uri_2b.into()], None).await.unwrap();
    assert!(alpha2);

    let (_, alpha3) = open_first_scene_cogs(&tiler, &[uri_3b.into()], None).await.unwrap();
    assert!(!alpha3);

    let (_, alpha4) = open_first_scene_cogs(&tiler, &[uri_4b.into()], None).await.unwrap();
    assert!(alpha4);

    // Multi-asset scene with 1-band COGs -> alpha == false
    let (multi, alpha_multi) =
        open_first_scene_cogs(&tiler, &[uri_1b.into(), uri_1b.into()], None).await.unwrap();
    assert_eq!(multi.len(), 2);
    assert!(!alpha_multi);

    // Missing URI fails
    assert!(open_first_scene_cogs(&tiler, &["mem://crs_mosaic_missing.tif".into()], None).await.is_err());
}

#[tokio::test]
async fn compute_part_planes_dims_picks_finest_resolution_and_enforces_limit() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let uri_coarse = "mem://crs_mosaic_dims_coarse.tif";
    let uri_fine = "mem://crs_mosaic_dims_fine.tif";
    store.insert(uri_coarse, make_cog(1, 8, 8, bbox, 4326, SampleType::Uint8, None, |_, _, _| 1.0));
    store.insert(uri_fine, make_cog(1, 32, 32, bbox, 4326, SampleType::Uint8, None, |_, _, _| 2.0));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    let c_coarse = tiler.open_cog(uri_coarse).await.unwrap();
    let c_fine = tiler.open_cog(uri_fine).await.unwrap();

    let (wc, hc) = compute_part_planes_dims(
        &tiler,
        std::slice::from_ref(&c_coarse),
        false,
        PartSize::Query { max_size: None, width: None, height: None },
        bbox,
    )
    .unwrap();
    let (wf, hf) = compute_part_planes_dims(
        &tiler,
        &[c_coarse.clone(), c_fine.clone()],
        false,
        PartSize::Query { max_size: None, width: None, height: None },
        bbox,
    )
    .unwrap();
    assert_eq!((wc, hc), (8, 8));
    assert_eq!((wf, hf), (32, 32));

    // Exceeding MAX_PART_SIDE returns BadRequest
    let err = compute_part_planes_dims(
        &tiler,
        &[c_fine],
        false,
        PartSize::Query { max_size: None, width: Some(MAX_PART_SIDE + 1), height: Some(16) },
        bbox,
    )
    .expect_err("oversized part dims must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[tokio::test]
async fn render_crs_bbox_mosaic_validation_errors() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let uri_3b = "mem://crs_mosaic_val_3b.tif";
    store.insert(uri_3b, make_cog(3, 8, 8, bbox, 4326, SampleType::Uint8, None, |_, _, _| 100.0));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec![uri_3b.to_string()]];

    // Invalid color_formula
    let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
    p.color_formula = Some("NotARealFormula ???");
    let err = render_crs_bbox_mosaic(&tiler, &p, default_single_band_callbacks())
        .await
        .expect_err("invalid color_formula must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // asset_as_band with multiband COG
    let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
    p.asset_as_band = true;
    let err = render_crs_bbox_mosaic(&tiler, &p, default_single_band_callbacks())
        .await
        .expect_err("asset_as_band on multiband must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Dynamic sizing exceeding MAX_PART_SIDE
    let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
    p.fixed_dims = None;
    p.size = PartSize::Query { max_size: None, width: Some(MAX_PART_SIDE + 1), height: Some(16) };
    let err = render_crs_bbox_mosaic(&tiler, &p, default_single_band_callbacks())
        .await
        .expect_err("dynamic dims exceeding MAX_PART_SIDE must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Terrain guard: selection != None when paint_selected returns None
    let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
    p.selection = Some(Selection::Mean);
    let cb = default_single_band_callbacks();
    let cb_none_paint = CrsMosaicCallbacks {
        build_bands: cb.build_bands,
        apply_unscale: cb.apply_unscale,
        paint_selected: |_req: &RenderStyle, _sel: &Selected, _px: usize| None,
        resolve_raw_st: cb.resolve_raw_st,
    };
    let err = render_crs_bbox_mosaic(&tiler, &p, cb_none_paint)
        .await
        .expect_err("selection with non-paintable terrain must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[tokio::test]
async fn render_crs_bbox_mosaic_rgba_compositing_formats_and_dynamic_dims() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let uri_left = "mem://crs_mosaic_rgba_left.tif";
    let uri_right = "mem://crs_mosaic_rgba_right.tif";
    // Left scene covers left half (x < 4), right half is nodata (0)
    store.insert(
        uri_left,
        make_cog(3, 8, 8, bbox, 4326, SampleType::Uint8, Some(0.0), |b, x, _| {
            if x < 4 { [200.0, 50.0, 50.0][b] } else { 0.0 }
        }),
    );
    // Right scene covers right half (x >= 4), left half is nodata (0)
    store.insert(
        uri_right,
        make_cog(3, 8, 8, bbox, 4326, SampleType::Uint8, Some(0.0), |b, x, _| {
            if x >= 4 { [50.0, 200.0, 50.0][b] } else { 0.0 }
        }),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    // Single partial scene with auto format -> transparent pixels -> PNG
    let scenes_partial = vec![vec![uri_left.to_string()]];
    let p_partial = base_params(&scenes_partial, bbox, &CrsModel::Geographic);
    let (png_bytes, png_ct) = render_crs_bbox_mosaic(&tiler, &p_partial, default_single_band_callbacks())
        .await
        .expect("partial RGBA auto PNG");
    assert_eq!(png_ct, "image/png");
    assert_eq!(&png_bytes[..4], b"\x89PNG");

    // Two complementary scenes fill canvas completely -> auto format picks JPEG
    let scenes_both = vec![vec![uri_left.to_string()], vec![uri_right.to_string()]];
    let p_both = base_params(&scenes_both, bbox, &CrsModel::Geographic);
    let (jpg_bytes, jpg_ct) = render_crs_bbox_mosaic(&tiler, &p_both, default_single_band_callbacks())
        .await
        .expect("opaque RGBA auto JPEG");
    assert_eq!(jpg_ct, "image/jpeg");
    assert_eq!(&jpg_bytes[..2], b"\xff\xd8");

    // explicit_jpg rewrites content-type to image/jpg
    let mut p_jpg = base_params(&scenes_both, bbox, &CrsModel::Geographic);
    p_jpg.format = Some((OutputFormat::Jpeg { quality: 80 }, "image/jpeg"));
    p_jpg.explicit_jpg = true;
    let (_, ct_jpg) = render_crs_bbox_mosaic(&tiler, &p_jpg, default_single_band_callbacks())
        .await
        .expect("explicit jpg");
    assert_eq!(ct_jpg, "image/jpg");

    // Visual array (want_array + has_rescale) outputs .npy uint8
    let mut p_vis_npy = base_params(&scenes_both, bbox, &CrsModel::Geographic);
    p_vis_npy.want_array = true;
    p_vis_npy.has_rescale = true;
    let (npy_bytes, npy_ct) = render_crs_bbox_mosaic(&tiler, &p_vis_npy, default_single_band_callbacks())
        .await
        .expect("visual npy");
    assert_eq!(npy_ct, "application/x-binary");
    assert_eq!(&npy_bytes[..6], b"\x93NUMPY");

    // Dynamic sizing (fixed_dims: None) + GeoTIFF RGBA output
    let mut p_tif = base_params(&scenes_both, bbox, &CrsModel::Geographic);
    p_tif.fixed_dims = None;
    p_tif.size = PartSize::Query { max_size: None, width: Some(8), height: Some(8) };
    p_tif.format = Some((OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE));
    p_tif.tiff = true;
    let (tif_bytes, tif_ct) = render_crs_bbox_mosaic(&tiler, &p_tif, default_single_band_callbacks())
        .await
        .expect("geotiff rgba");
    assert_eq!(tif_ct, GEOTIFF_CONTENT_TYPE);
    assert!(tif_bytes.starts_with(b"II\x2a\x00") || tif_bytes.starts_with(b"MM\x00\x2a"));
}

#[tokio::test]
async fn render_crs_bbox_mosaic_selection_raw_npy_f64_and_geotiff() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let uri_a = "mem://crs_mosaic_sel_a.tif";
    let uri_b = "mem://crs_mosaic_sel_b.tif";
    let uri_f64 = "mem://crs_mosaic_sel_f64.tif";
    store.insert(uri_a, make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 20.0));
    store.insert(uri_b, make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 60.0));
    // Value that requires f64 precision (> 2^24)
    let exact_f64 = 1_000_000_000.25_f64;
    store.insert(
        uri_f64,
        make_cog(1, 4, 4, bbox, 4326, SampleType::Float64, None, |_, _, _| exact_f64),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    // Selection::Mean painted to PNG
    let scenes = vec![vec![uri_a.to_string()], vec![uri_b.to_string()]];
    let mut p_png = base_params(&scenes, bbox, &CrsModel::Geographic);
    p_png.selection = Some(Selection::Mean);
    p_png.format = Some((OutputFormat::Png, "image/png"));
    let (png, ct) = render_crs_bbox_mosaic(&tiler, &p_png, default_single_band_callbacks())
        .await
        .expect("mean selection PNG");
    assert_eq!(ct, "image/png");
    assert_eq!(&png[..4], b"\x89PNG");

    // Selection::Mean raw .npy output
    let mut p_npy = base_params(&scenes, bbox, &CrsModel::Geographic);
    p_npy.selection = Some(Selection::Mean);
    p_npy.want_array = true;
    let (npy, ct_npy) = render_crs_bbox_mosaic(&tiler, &p_npy, default_single_band_callbacks())
        .await
        .expect("mean selection NPY");
    assert_eq!(ct_npy, "application/x-binary");
    assert_eq!(&npy[..6], b"\x93NUMPY");

    // Raw GeoTIFF output via tiff_raw_values
    let mut p_raw_tif = base_params(&scenes, bbox, &CrsModel::Geographic);
    p_raw_tif.selection = Some(Selection::Highest);
    p_raw_tif.tiff = true;
    p_raw_tif.tiff_raw_values = true;
    let (tif, ct_tif) = render_crs_bbox_mosaic(&tiler, &p_raw_tif, default_single_band_callbacks())
        .await
        .expect("highest selection raw GeoTIFF");
    assert_eq!(ct_tif, GEOTIFF_CONTENT_TYPE);
    assert!(tif.starts_with(b"II\x2a\x00") || tif.starts_with(b"MM\x00\x2a"));

    // Float64 preservation path (use_f64 = true)
    let scenes_f64 = vec![vec![uri_f64.to_string()]];
    let mut p_f64 = base_params(&scenes_f64, bbox, &CrsModel::Geographic);
    p_f64.fixed_dims = Some((4, 4));
    p_f64.want_array = true;
    p_f64.return_mask = false;
    let (npy_f64, ct_f64) = render_crs_bbox_mosaic(&tiler, &p_f64, default_single_band_callbacks())
        .await
        .expect("f64 raw NPY");
    assert_eq!(ct_f64, "application/x-binary");
    assert_eq!(&npy_f64[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([npy_f64[8], npy_f64[9]]) as usize;
    let hdr = std::str::from_utf8(&npy_f64[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("<f8"), "expected <f8 dtype in header: {hdr}");
    let payload = &npy_f64[10 + hdr_len..];
    let first_val = f64::from_le_bytes(payload[..8].try_into().unwrap());
    assert_eq!(first_val, exact_f64);
}

/// #2059: each resampled integer scene rounds as read before the pixel selection.
#[tokio::test]
async fn crs_mosaic_rounds_resampled_uint8_scenes_2059() {
    // 0.3 of a pixel off the 8x8 grid on [0, 1]: columns of 18 and 20 read as 18.6 and 19.4.
    let bbox = [-4.3 / 8.0, -0.5, 11.7 / 8.0, 1.5];
    let store = MemoryByteStore::new();
    for (uri, low) in [("mem://crs_2059_a.tif", 18.0), ("mem://crs_2059_b.tif", 20.0)] {
        let cog = make_cog(1, 16, 16, bbox, 4326, SampleType::Uint8, None, |_, x, _| low + 2.0 * f64::from(x % 2));
        store.insert(uri, cog);
    }
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![vec!["mem://crs_2059_a.tif".to_string()], vec!["mem://crs_2059_b.tif".to_string()]];
    let mut p = base_params(&scenes, [0.0, 0.0, 1.0, 1.0], &CrsModel::Geographic);
    p.selection = Some(Selection::Mean);
    p.resampling = ResampleMode::Bilinear;
    p.want_array = true;
    p.return_mask = false;
    let (npy, _) = render_crs_bbox_mosaic(&tiler, &p, default_single_band_callbacks()).await.unwrap();
    let body = 10 + usize::from(u16::from_le_bytes([npy[8], npy[9]]));
    let header = std::str::from_utf8(&npy[10..body]).unwrap();
    assert!(header.contains("'|u1'"), "{header}");
    // Each scene rounds to 19 and 21: a mean of 20, not 19 from 19.6.
    assert_eq!(&npy[body..], &[20u8; 64][..]);
}

#[tokio::test]
async fn crs_mosaic_quality_expr_raw_bands_mixed_mean_and_last_band_negative_nodata() {
    use cogzilla_kernel::ExprProgram;

    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    // 1. quality_expr + expression parity (20/80)
    store.insert(
        "mem://crs_qe_a.tif",
        make_cog(2, 4, 4, bbox, 4326, SampleType::Float32, None, |b, _, _| {
            if b == 0 { 20.0 } else { 90.0 }
        }),
    );
    store.insert(
        "mem://crs_qe_b.tif",
        make_cog(2, 4, 4, bbox, 4326, SampleType::Float32, None, |b, _, _| {
            if b == 0 { 80.0 } else { 10.0 }
        }),
    );
    // 2. Mixed Uint16/Float32 Mean -> 1.75 in both orders
    store.insert(
        "mem://crs_mean_u16.tif",
        make_cog(1, 4, 4, bbox, 4326, SampleType::Uint16, None, |_, _, _| 2.0),
    );
    store.insert(
        "mem://crs_mean_f32.tif",
        make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 1.5),
    );
    // 3. Negative-sentinel LastBandHigh absent_as (both f32 and f64 branches)
    store.insert(
        "mem://crs_lb_f32_s1.tif",
        make_cog(2, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |b, _, _| {
            if b == 0 { 10.0 } else { -9999.0 }
        }),
    );
    store.insert(
        "mem://crs_lb_f32_s2.tif",
        make_cog(2, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |b, _, _| {
            if b == 0 { 20.0 } else { -5.0 }
        }),
    );
    store.insert(
        "mem://crs_lb_f64_s1.tif",
        make_cog(2, 4, 4, bbox, 4326, SampleType::Float64, Some(-9999.0), |b, _, _| {
            if b == 0 { 10.0 } else { -9999.0 }
        }),
    );
    store.insert(
        "mem://crs_lb_f64_s2.tif",
        make_cog(2, 4, 4, bbox, 4326, SampleType::Float64, Some(-9999.0), |b, _, _| {
            if b == 0 { 20.0 } else { -5.0 }
        }),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    let parse_npy_f32 = |npy: &[u8]| -> Vec<f32> {
        let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        let payload = &npy[10 + hdr_len..];
        payload
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    };
    let parse_npy_f64 = |npy: &[u8]| -> Vec<f64> {
        let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        let payload = &npy[10 + hdr_len..];
        payload
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect()
    };

    // Test 1: quality_expr="b2" with CustomExpr("b1")
    let qe_scenes = vec![
        vec!["mem://crs_qe_a.tif".to_string()],
        vec!["mem://crs_qe_b.tif".to_string()],
    ];
    let prog = ExprProgram::compile("b1").unwrap();
    for (sel, expected) in [
        (Selection::QualityHigh, 20.0f32),
        (Selection::QualityLow, 80.0f32),
    ] {
        let mut p = base_params(&qe_scenes, bbox, &CrsModel::Geographic);
        p.fixed_dims = Some((4, 4));
        p.selection = Some(sel);
        p.quality_expr = Some("b2");
        p.has_expr = true;
        p.want_array = true;
        p.return_mask = false;
        let prog_c = prog.clone();
        let cb = CrsMosaicCallbacks {
            build_bands: move |_: &OpenedCog, _: usize| {
                Ok((
                    RenderStyle::ExprVm {
                        prog: prog_c.clone(),
                        rescale: (0.0, 100.0),
                        colormap: ColormapName::Grayscale,
                    },
                    false,
                    false,
                ))
            },
            apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
            paint_selected: |_: &RenderStyle, _: &Selected, _: usize| None,
            resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
        };
        let (npy, _) = render_crs_bbox_mosaic(&tiler, &p, cb).await.unwrap();
        let vals = parse_npy_f32(&npy);
        assert!(
            vals.iter().all(|&v| (v - expected).abs() < 1e-4),
            "selection={sel:?}: expected {expected}, got {:?}",
            &vals[..4]
        );
    }

    // Test 2: Order-independent mixed-type Mean -> 1.75
    for scenes in [
        vec![vec!["mem://crs_mean_u16.tif".to_string()], vec!["mem://crs_mean_f32.tif".to_string()]],
        vec![vec!["mem://crs_mean_f32.tif".to_string()], vec!["mem://crs_mean_u16.tif".to_string()]],
    ] {
        let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
        p.fixed_dims = Some((4, 4));
        p.selection = Some(Selection::Mean);
        p.want_array = true;
        p.return_mask = false;
        let cb = CrsMosaicCallbacks {
            build_bands: default_single_band_callbacks().build_bands,
            apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
            paint_selected: |_: &RenderStyle, _: &Selected, _: usize| None,
            resolve_raw_st: |reads: &[SampleType]| {
                reads
                    .iter()
                    .copied()
                    .collect::<DtypeRule>()
                    .resolve()
                    .unwrap_or(SampleType::Float32)
            },
        };
        let (npy, _) = render_crs_bbox_mosaic(&tiler, &p, cb).await.unwrap();
        let vals = parse_npy_f32(&npy);
        assert!(
            vals.iter().all(|&v| (v - 1.75).abs() < 1e-4),
            "scenes={scenes:?}: expected 1.75, got {:?}",
            &vals[..4]
        );
    }

    // Test 3a: LastBandHigh negative-sentinel absent_as on f32 branch
    let lb_f32 = vec![
        vec!["mem://crs_lb_f32_s1.tif".to_string()],
        vec!["mem://crs_lb_f32_s2.tif".to_string()],
    ];
    let mut p_lb32 = base_params(&lb_f32, bbox, &CrsModel::Geographic);
    p_lb32.fixed_dims = Some((4, 4));
    p_lb32.selection = Some(Selection::LastBandHigh);
    p_lb32.want_array = true;
    p_lb32.return_mask = false;
    let cb_lb = CrsMosaicCallbacks {
        build_bands: |_: &OpenedCog, _: usize| {
            Ok((RenderStyle::MultiBand { bands_1based: vec![1, 2] }, false, false))
        },
        apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
        paint_selected: |_: &RenderStyle, _: &Selected, _: usize| None,
        resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
    };
    let (npy32, _) = render_crs_bbox_mosaic(&tiler, &p_lb32, cb_lb).await.unwrap();
    let vals32 = parse_npy_f32(&npy32);
    assert!(
        vals32.iter().all(|&v| (v - 20.0).abs() < 1e-4),
        "f32 LastBandHigh negative sentinel: expected 20.0, got {:?}",
        &vals32[..4]
    );

    // Test 3b: LastBandHigh negative-sentinel absent_as on f64 branch
    let lb_f64 = vec![
        vec!["mem://crs_lb_f64_s1.tif".to_string()],
        vec!["mem://crs_lb_f64_s2.tif".to_string()],
    ];
    let mut p_lb64 = base_params(&lb_f64, bbox, &CrsModel::Geographic);
    p_lb64.fixed_dims = Some((4, 4));
    p_lb64.selection = Some(Selection::LastBandHigh);
    p_lb64.want_array = true;
    p_lb64.return_mask = false;
    let cb_lb64 = CrsMosaicCallbacks {
        build_bands: |_: &OpenedCog, _: usize| {
            Ok((RenderStyle::MultiBand { bands_1based: vec![1, 2] }, false, false))
        },
        apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
        paint_selected: |_: &RenderStyle, _: &Selected, _: usize| None,
        resolve_raw_st: |_: &[SampleType]| SampleType::Float64,
    };
    let (npy64, _) = render_crs_bbox_mosaic(&tiler, &p_lb64, cb_lb64).await.unwrap();
    let vals64 = parse_npy_f64(&npy64);
    assert!(
        vals64.iter().all(|&v| (v - 20.0).abs() < 1e-4),
        "f64 LastBandHigh negative sentinel: expected 20.0, got {:?}",
        &vals64[..4]
    );

    // Test 4: Lowered SingleBand (`band_1based: 1`, `quality_expr: "b2"`) on 2-band scenes
    let mut p_sb = base_params(&qe_scenes, bbox, &CrsModel::Geographic);
    p_sb.fixed_dims = Some((4, 4));
    p_sb.selection = Some(Selection::QualityHigh);
    p_sb.quality_expr = Some("b2");
    p_sb.has_expr = true;
    p_sb.want_array = true;
    p_sb.return_mask = false;
    let cb_sb = CrsMosaicCallbacks {
        build_bands: |_: &OpenedCog, _: usize| {
            Ok((
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 100.0),
                    colormap: ColormapName::Grayscale,
                },
                false,
                false,
            ))
        },
        apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
        paint_selected: |_: &RenderStyle, _: &Selected, _: usize| None,
        resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
    };
    let (npy_sb, _) = render_crs_bbox_mosaic(&tiler, &p_sb, cb_sb).await.unwrap();
    let vals_sb = parse_npy_f32(&npy_sb);
    assert!(
        vals_sb.iter().all(|&v| (v - 20.0).abs() < 1e-4),
        "SingleBand(1) + quality_expr=b2: expected 20.0, got {:?}",
        &vals_sb[..4]
    );

    // Test 5: Multi-asset [Uint16, Float32] scene gates `reads_whole` via full DtypeRule (no int truncation)
    let store2 = MemoryByteStore::new();
    store2.insert(
        "mem://crs_ma_u16_a.tif",
        make_cog(1, 4, 4, bbox, 4326, SampleType::Uint16, None, |_, _, _| 2.0),
    );
    store2.insert(
        "mem://crs_ma_f32_a.tif",
        make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 1.5),
    );
    store2.insert(
        "mem://crs_ma_u16_b.tif",
        make_cog(1, 4, 4, bbox, 4326, SampleType::Uint16, None, |_, _, _| 1.0),
    );
    store2.insert(
        "mem://crs_ma_f32_b.tif",
        make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 2.0),
    );
    // Multi-asset LastBandHigh where asset 0 has no nodata and last asset has nodata=-9999.0
    store2.insert(
        "mem://crs_ma_lb_v1.tif",
        make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 10.0),
    );
    store2.insert(
        "mem://crs_ma_lb_s1.tif",
        make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |_, _, _| -9999.0),
    );
    store2.insert(
        "mem://crs_ma_lb_v2.tif",
        make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 20.0),
    );
    store2.insert(
        "mem://crs_ma_lb_s2.tif",
        make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |_, _, _| -5.0),
    );
    let tiler2 = TilerContext::new(store2, 4 * 1024 * 1024);

    let ma_mean_scenes = vec![
        vec!["mem://crs_ma_u16_a.tif".to_string(), "mem://crs_ma_f32_a.tif".to_string()],
        vec!["mem://crs_ma_u16_b.tif".to_string(), "mem://crs_ma_f32_b.tif".to_string()],
    ];
    let mut p_ma = base_params(&ma_mean_scenes, bbox, &CrsModel::Geographic);
    p_ma.fixed_dims = Some((4, 4));
    p_ma.selection = Some(Selection::Mean);
    p_ma.want_array = true;
    p_ma.return_mask = false;
    let cb_ma = CrsMosaicCallbacks {
        build_bands: |cog: &OpenedCog, _: usize| {
            // Intentionally compute `whole` from `cogs[0]` (Uint16 -> true) to prove
            // `render_crs_bbox_mosaic` gates it with the full scene `DtypeRule`!
            let whole = cog.index.full_res().sample_type.storable_range().is_some();
            Ok((RenderStyle::MultiBand { bands_1based: vec![1, 2] }, false, whole))
        },
        apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
        paint_selected: |_: &RenderStyle, _: &Selected, _: usize| None,
        resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
    };
    let (npy_ma, _) = render_crs_bbox_mosaic(&tiler2, &p_ma, cb_ma).await.unwrap();
    let vals_ma = parse_npy_f32(&npy_ma);
    assert_eq!(vals_ma.len(), 2 * 16);
    assert!(
        vals_ma[..16].iter().all(|&v| (v - 1.5).abs() < 1e-4),
        "multi-asset band 1 mean: expected 1.5, got {:?}",
        &vals_ma[..4]
    );
    assert!(
        vals_ma[16..].iter().all(|&v| (v - 1.75).abs() < 1e-4),
        "multi-asset band 2 mean: expected 1.75, got {:?}",
        &vals_ma[16..20]
    );

    let ma_lb_scenes = vec![
        vec!["mem://crs_ma_lb_v1.tif".to_string(), "mem://crs_ma_lb_s1.tif".to_string()],
        vec!["mem://crs_ma_lb_v2.tif".to_string(), "mem://crs_ma_lb_s2.tif".to_string()],
    ];
    let mut p_malb = base_params(&ma_lb_scenes, bbox, &CrsModel::Geographic);
    p_malb.fixed_dims = Some((4, 4));
    p_malb.selection = Some(Selection::LastBandHigh);
    p_malb.want_array = true;
    p_malb.return_mask = false;
    let cb_malb = CrsMosaicCallbacks {
        build_bands: |_: &OpenedCog, _: usize| {
            Ok((RenderStyle::MultiBand { bands_1based: vec![1, 2] }, false, false))
        },
        apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
        paint_selected: |_: &RenderStyle, _: &Selected, _: usize| None,
        resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
    };
    let (npy_malb, _) = render_crs_bbox_mosaic(&tiler2, &p_malb, cb_malb).await.unwrap();
    let vals_malb = parse_npy_f32(&npy_malb);
    assert!(
        vals_malb.iter().all(|&v| (v - 20.0).abs() < 1e-4),
        "multi-asset LastBandHigh last-asset nodata: expected 20.0, got {:?}",
        &vals_malb[..4]
    );
}

#[tokio::test]
async fn crs_mosaic_bidx_without_expression_scores_selected_band() {
    // bidx=2&quality_expr=b1&pixel_selection=quality_high (no expression -> has_expr=false)
    // Scene 1: (10, 200, 50, 90), Scene 2: (20, 100, 150, 10)
    // Selected band is band 2 (200 vs 100), so `quality_expr=b1` must score 200 vs 100 -> scene 1 (200) wins.
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    store.insert(
        "mem://crs_bidx_s1.tif",
        make_cog(4, 4, 4, bbox, 4326, SampleType::Float32, None, |b, _, _| {
            [10.0, 200.0, 50.0, 90.0][b]
        }),
    );
    store.insert(
        "mem://crs_bidx_s2.tif",
        make_cog(4, 4, 4, bbox, 4326, SampleType::Float32, None, |b, _, _| {
            [20.0, 100.0, 150.0, 10.0][b]
        }),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![
        vec!["mem://crs_bidx_s1.tif".to_string()],
        vec!["mem://crs_bidx_s2.tif".to_string()],
    ];
    let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
    p.fixed_dims = Some((4, 4));
    p.selection = Some(Selection::QualityHigh);
    p.quality_expr = Some("b1");
    p.has_expr = false;
    p.want_array = true;
    p.return_mask = false;
    let cb = CrsMosaicCallbacks {
        build_bands: |_: &OpenedCog, _: usize| {
            Ok((
                RenderStyle::SingleBand {
                    band_1based: 2,
                    rescale: (0.0, 255.0),
                    colormap: ColormapName::Grayscale,
                },
                false,
                false,
            ))
        },
        apply_unscale: |_: &mut RenderStyle, _: &[Arc<OpenedCog>]| {},
        paint_selected: |_: &RenderStyle, _: &Selected, _: usize| None,
        resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
    };
    let (npy, _) = render_crs_bbox_mosaic(&tiler, &p, cb).await.unwrap();
    let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
    let vals: Vec<f32> = npy[10 + hdr_len..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert!(
        vals.iter().all(|&v| (v - 200.0).abs() < 1e-4),
        "bidx=2&quality_expr=b1 without expression: expected scene 1 (200.0), got {:?}",
        &vals[..4]
    );
}

#[tokio::test]
async fn numeric_mosaic_keeps_a_wide_sample_after_scene_64() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let narrow = "mem://1804_narrow.tif";
    let wide = "mem://1804_wide.tif";
    store.insert(
        narrow,
        make_cog(1, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 1.0),
    );
    store.insert(
        wide,
        make_cog(1, 4, 4, bbox, 4326, SampleType::Int32, None, |_, _, _| 16_777_217.0),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    for position in [64, 65] {
        let mut scenes = vec![vec![narrow.to_string()]; 65];
        scenes[position - 1] = vec![wide.to_string()];
        let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
        p.fixed_dims = Some((4, 4));
        p.selection = Some(Selection::Highest);
        p.want_array = true;
        p.return_mask = false;
        let default_cb = default_single_band_callbacks();
        let cb = CrsMosaicCallbacks {
            build_bands: default_cb.build_bands,
            apply_unscale: default_cb.apply_unscale,
            paint_selected: default_cb.paint_selected,
            resolve_raw_st: |reads: &[SampleType]| reads[0],
        };
        let (npy, _) = render_crs_bbox_mosaic(&tiler, &p, cb).await.unwrap();
        let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
        let header = std::str::from_utf8(&npy[10..start]).unwrap();
        assert!(header.contains("<i4"), "{header}");
        let sample = i32::from_le_bytes(npy[start..start + 4].try_into().unwrap());
        assert_eq!(sample, 16_777_217, "wide scene at position {position}");
    }
}

#[tokio::test]
async fn numeric_first_only_opens_scenes_needed_for_coverage() {
    use crate::mosaic::loader::gated_store::{GateMode, GatedStore};

    let bbox = [0.0, 0.0, 1.0, 1.0];
    let mem = MemoryByteStore::new();
    let full = "mem://first/full.tif";
    let hole = "mem://first/hole.tif";
    let wide = "mem://first/wide.tif";
    let rear = "mem://first/rear.tif";
    mem.insert(full, make_cog(1, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 7.0));
    mem.insert(hole, make_cog(1, 4, 4, bbox, 4326, SampleType::Uint8, Some(0.0), |_, x, _| {
        if x < 2 { 7.0 } else { 0.0 }
    }));
    mem.insert(wide, make_cog(1, 4, 4, bbox, 4326, SampleType::Int32, None, |_, _, _| 16_777_217.0));
    mem.insert(rear, make_cog(1, 4, 4, bbox, 4326, SampleType::Float64, None, |_, _, _| 1.25));

    for (front, descr, filled_right, expected_opens) in [
        (full, "|u1", 7, vec![full]),
        (hole, "<i4", 16_777_217, vec![hole, wide]),
    ] {
        let scenes: Vec<_> = [front, wide, rear].map(|href| vec![href.to_owned()]).into();
        let store = GatedStore::new(mem.clone(), GateMode::Exact(front.into()), None);
        let tiler = TilerContext::new(store.clone(), 0);
        let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
        p.fixed_dims = Some((4, 4));
        p.want_array = true;
        p.return_mask = false;
        let render = render_crs_bbox_mosaic(&tiler, &p, default_single_band_callbacks());
        tokio::pin!(render);
        tokio::select! {
            biased;
            _ = &mut render => panic!("front scene must wait for release"),
            _ = std::future::ready(()) => {}
        }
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
        assert_eq!((sample(0), sample(2)), (7, filled_right));
        let mut opened = store.opened.lock().unwrap().clone();
        opened.dedup();
        assert_eq!(opened, expected_opens);
    }
}
