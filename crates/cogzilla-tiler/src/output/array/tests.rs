use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, Default)]
struct MockQuery {
    algorithm: Option<String>,
    cast_dtype: Option<String>,
    has_expr_raw: bool,
    has_asset_exprs: bool,
    unscale: bool,
    bidx: Vec<u16>,
    is_resampled: bool,
    is_shown: bool,
    expr: Option<String>,
    nodata: Option<f64>,
}

impl ArrayRuleQuery for MockQuery {
    fn algorithm(&self) -> Option<&str> {
        self.algorithm.as_deref()
    }
    fn cast_dtype(&self) -> Option<&str> {
        self.cast_dtype.as_deref()
    }
    fn has_expr_raw(&self) -> bool {
        self.has_expr_raw
    }
    fn has_asset_exprs(&self) -> bool {
        self.has_asset_exprs
    }
    fn unscale(&self) -> bool {
        self.unscale
    }
    fn bidx(&self) -> &[u16] {
        &self.bidx
    }
    fn is_resampled(&self) -> bool {
        self.is_resampled
    }
    fn is_shown(&self) -> bool {
        self.is_shown
    }
}

#[derive(Clone)]
struct MockAsset {
    sample_type: SampleType,
    transforms: &'static [(f64, f64)],
    nodata: Option<f64>,
}

impl StacAssetLike for MockAsset {
    fn asset_band_count(&self) -> u16 {
        self.transforms.len() as u16
    }
    fn asset_sample_type(&self) -> SampleType {
        self.sample_type
    }
    fn asset_scale_offset(&self, band: usize) -> (f32, f32) {
        let (s, o) = self.transforms[band];
        (s as f32, o as f32)
    }
    fn asset_scale_offset_f64(&self, band: usize) -> (f64, f64) {
        self.transforms[band]
    }
    fn asset_nodata_f64(&self) -> Option<f64> {
        self.nodata
    }
    fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog> {
        None
    }
}

fn make_f32_npy(planes: &[Vec<f32>], h: usize, w: usize) -> Bytes {
    let hdr = encode_npy_header("<f4", &[planes.len(), h, w]);
    let mut out = Vec::with_capacity(hdr.len() + planes.len() * h * w * 4);
    out.extend_from_slice(&hdr);
    for p in planes {
        for &v in p {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Bytes::from(out)
}

#[test]
fn fold_asset_math_expr_folds_default_b1_and_explicit_expr() {
    let (folded, stages) = fold_asset_math_expr(vec![Some("b1*2".into()), None], None);
    assert_eq!(folded, "b1*2;b1");
    assert_eq!(stages.0, vec![Some("b1*2".into()), None]);
    assert_eq!(stages.1, "");

    let (folded2, stages2) = fold_asset_math_expr(
        vec![Some("b1+1".into()), Some("b2".into())],
        Some("b1-b2".into()),
    );
    assert_eq!(folded2, "b1-b2");
    assert_eq!(stages2.1, "b1-b2");
}

#[test]
fn build_array_asked_and_accessors_cover_typed_and_shown() {
    let q_data = MockQuery::default();
    let asked = build_array_asked(
        &q_data,
        Some(&"tile.npy"),
        vec![],
        None,
        true,
        None,
        Some(-9999.0),
        None,
    );
    assert!(matches!(
        asked,
        Some(ArrayAsked::Typed(
            ArrayRule::Data { .. },
            _,
            _,
            true,
            _,
            Some(-9999.0),
            _
        ))
    ));
    let asked = asked.unwrap();
    assert_eq!(asked.shown_nodata(|q| q.nodata), None);
    let (_, expr, nd) = asked.expr_and_nodata(|q| q.expr.clone(), |q| q.nodata);
    assert_eq!(expr, None);
    assert_eq!(nd, None);

    let q_shown = MockQuery {
        is_shown: true,
        expr: Some("b1+1".into()),
        nodata: Some(-1.0),
        ..MockQuery::default()
    };
    let shown = build_array_asked(
        &q_shown,
        Some(&"tile.npy"),
        vec![],
        None,
        false,
        None,
        None,
        None,
    );
    assert!(matches!(shown, Some(ArrayAsked::Shown(_))));
    let shown = shown.unwrap();
    assert_eq!(shown.shown_nodata(|q| q.nodata), Some(-1.0));
    let (_, expr, nd) = shown.expr_and_nodata(|q| q.expr.clone(), |q| q.nodata);
    assert_eq!(expr.as_deref(), Some("b1+1"));
    assert_eq!(nd, Some(-1.0));

    // Non-npy with is_shown returns None
    assert!(
        build_array_asked(
            &q_shown,
            Some(&"tile.png"),
            vec![],
            None,
            false,
            None,
            None,
            None
        )
        .is_none()
    );
    // format_param == Some("npy") also activates Shown
    assert!(matches!(
        build_array_asked(&q_shown, None, vec![], None, false, None, None, Some("npy")),
        Some(ArrayAsked::Shown(_))
    ));
}

#[test]
fn remap_staged_if_needed_reorders_duplicate_and_subset_entries() {
    let q = MockQuery {
        has_expr_raw: true,
        ..MockQuery::default()
    };
    let entries = vec!["a".into(), "b".into(), "a".into()];
    let own = vec![Some("b1+1".into()), Some("b2".into()), Some("b1+2".into())];
    let asked = build_array_asked(
        &q,
        Some(&"tile.npy"),
        entries,
        None,
        false,
        Some((own, "b1+b2".into())),
        None,
        None,
    )
    .unwrap();

    let remapped = asked.remap_staged_if_needed(&["a".into(), "a".into(), "a".into(), "c".into()]);
    match remapped {
        ArrayAsked::Typed(_, _, _, _, Some((mapped_own, req)), _, _) => {
            assert_eq!(req, "b1+b2");
            assert_eq!(
                mapped_own,
                vec![
                    Some("b1+1".into()),
                    Some("b1+2".into()),
                    Some("b1+2".into()),
                    None,
                ]
            );
        }
        other => panic!("expected Typed, got {other:?}"),
    }
}

#[tokio::test]
async fn tile_in_its_type_applies_async_retype_and_propagates_error() {
    let ok = tile_in_its_type(
        async {
            Ok::<_, &str>((
                Bytes::from_static(b"abc"),
                "application/x-binary",
                Some("e1".into()),
            ))
        },
        |b| async move { Ok(Bytes::from([&b[..], b"!"].concat())) },
    )
    .await
    .unwrap();
    assert_eq!(ok.0, Bytes::from_static(b"abc!"));
    assert_eq!(ok.1, "application/x-binary");
    assert_eq!(ok.2.as_deref(), Some("e1"));

    let err = tile_in_its_type(
        async { Err::<(Bytes, &'static str, Option<String>), _>("boom") },
        |b| async move { Ok(b) },
    )
    .await
    .unwrap_err();
    assert_eq!(err, "boom");
}

#[test]
fn shown_array_bytes_paints_gray_colormap_rgb_multiband_and_mask() {
    // 1-band grayscale with mask plane (pixel 3 masked out -> 0)
    let npy_gray_mask = make_f32_npy(
        &[vec![0.0, 50.0, 100.0, 75.0], vec![255.0, 255.0, 255.0, 0.0]],
        2,
        2,
    );
    let spec_gray = ShownPaintSpec {
        return_mask: true,
        colormap: ColormapName::Grayscale,
        has_expr: false,
        has_rescale: true,
        rescale_ranges: vec![(0.0, 100.0)],
        color_formula: None,
    };
    let out_gray = shown_array_bytes(&spec_gray, &npy_gray_mask, |_| Some(None)).unwrap();
    assert!(out_gray.windows(4).any(|w| w == b"|u1'"));
    let tail = &out_gray[out_gray.len() - 8..];
    assert_eq!(&tail[4..], &[255, 255, 255, 0]);
    assert_eq!(tail[0], 0);
    assert_eq!(tail[2], 255);
    assert_eq!(tail[3], 0);

    // 1-band with Viridis colormap -> 3 RGB planes
    let npy_1b = make_f32_npy(&[vec![0.0, 50.0, 100.0, 25.0]], 2, 2);
    let spec_viridis = ShownPaintSpec {
        return_mask: false,
        colormap: ColormapName::Viridis,
        has_expr: false,
        has_rescale: true,
        rescale_ranges: vec![(0.0, 100.0)],
        color_formula: None,
    };
    let out_rgb = shown_array_bytes(&spec_viridis, &npy_1b, |_| Some(None)).unwrap();
    assert!(out_rgb.windows(9).any(|w| w == b"(3, 2, 2)"));

    // 2-band grayscale passthrough (preserves both bands + mask)
    let npy_2b = make_f32_npy(&[vec![0.0, 100.0], vec![50.0, 200.0], vec![1.0, 0.0]], 1, 2);
    let spec_2b = ShownPaintSpec {
        return_mask: true,
        colormap: ColormapName::Grayscale,
        has_expr: false,
        has_rescale: true,
        rescale_ranges: vec![(0.0, 100.0), (0.0, 200.0)],
        color_formula: None,
    };
    let out_2b = shown_array_bytes(&spec_2b, &npy_2b, |_| Some(None)).unwrap();
    assert!(out_2b.windows(9).any(|w| w == b"(3, 1, 2)"));
    assert_eq!(&out_2b[out_2b.len() - 6..], &[0, 0, 63, 0, 255, 0]);

    // 3-band RGB with color formula
    let npy_3b = make_f32_npy(
        &[vec![10.0, 20.0], vec![30.0, 40.0], vec![50.0, 60.0]],
        1,
        2,
    );
    let spec_3b = ShownPaintSpec {
        return_mask: false,
        colormap: ColormapName::Grayscale,
        has_expr: false,
        has_rescale: true,
        rescale_ranges: vec![(0.0, 100.0)],
        color_formula: Some("Gamma RGB 1.5"),
    };
    let out_3b = shown_array_bytes(&spec_3b, &npy_3b, |_| Some(None)).unwrap();
    assert!(out_3b.windows(9).any(|w| w == b"(3, 1, 2)"));
}

#[test]
fn shown_array_bytes_rejects_invalid_or_truncated_npy() {
    let spec = ShownPaintSpec {
        return_mask: false,
        colormap: ColormapName::Grayscale,
        has_expr: false,
        has_rescale: false,
        rescale_ranges: vec![],
        color_formula: None,
    };
    assert!(shown_array_bytes(&spec, b"not-an-npy", |_| Some(None)).is_none());

    // 1 plane with return_mask = true leaves 0 data bands -> None
    let one_plane = make_f32_npy(&[vec![1.0, 2.0]], 1, 2);
    let spec_mask = ShownPaintSpec {
        return_mask: true,
        colormap: ColormapName::Grayscale,
        has_expr: false,
        has_rescale: false,
        rescale_ranges: vec![],
        color_formula: None,
    };
    assert!(shown_array_bytes(&spec_mask, &one_plane, |_| Some(None)).is_none());

    // Truncated payload -> None
    assert!(shown_array_bytes(&spec, &one_plane[..one_plane.len() - 2], |_| Some(None)).is_none());
}

#[test]
fn apply_array_asked_handles_typed_shown_empty_and_non_f32() {
    let npy = make_f32_npy(&[vec![10.0, 20.0, f32::NAN, 40.0]], 2, 2);
    let assets = [MockAsset {
        transforms: &[(1., 0.)],
        sample_type: SampleType::Uint8,
        nodata: Some(0.0),
    }];

    // Non-f32 data passes through untouched
    let png = Bytes::from_static(b"\x89PNG\r\n\x1a\n");
    let q = MockQuery::default();
    let asked_typed = build_array_asked(&q, Some(&"a.npy"), vec![], None, false, None, None, None);
    assert_eq!(
        apply_array_product(
            asked_typed.clone(),
            None,
            &assets,
            None,
            None,
            ArrayProduct::Complete(png.clone()),
            |_| GeoTiffWriteOptions::default(),
            |_, _, _| Ok(None)
        )
        .unwrap(),
        png
    );

    // Empty assets passes through untouched
    let empty_assets: [MockAsset; 0] = [];
    assert_eq!(
        apply_array_product(
            asked_typed.clone(),
            None,
            &empty_assets,
            None,
            None,
            ArrayProduct::StagedF32Npy(npy.clone()),
            |_| GeoTiffWriteOptions::default(),
            |_, _, _| Ok(None)
        )
        .unwrap(),
        npy
    );

    // Typed retypes float32 NPY -> uint8 with asset nodata fill
    let typed = apply_array_product(
        asked_typed,
        None,
        &assets,
        None,
        None,
        ArrayProduct::StagedF32Npy(npy.clone()),
        |_| GeoTiffWriteOptions::default(),
        |_, _, _| Ok(None),
    )
    .unwrap();
    assert!(typed.windows(4).any(|w| w == b"|u1'"));
    assert_eq!(&typed[typed.len() - 4..], &[10, 20, 0, 40]);

    // Shown delegates to paint_shown
    let q_shown = MockQuery {
        is_shown: true,
        ..MockQuery::default()
    };
    let asked_shown = build_array_asked(
        &q_shown,
        Some(&"a.npy"),
        vec![],
        None,
        false,
        None,
        None,
        None,
    );
    let painted = apply_array_product(
        asked_shown,
        None,
        &assets,
        None,
        None,
        ArrayProduct::StagedF32Npy(npy),
        |_| GeoTiffWriteOptions::default(),
        |_, _, _| Ok(Some(Bytes::from_static(b"painted"))),
    )
    .unwrap();
    assert_eq!(painted, Bytes::from_static(b"painted"));
}

#[test]
fn unscale_retypes_missing_samples_in_selected_band_order() {
    let asset = MockAsset {
        sample_type: SampleType::Int16,
        transforms: &[(1., 0.), (0.01, 0.), (2., -3.)],
        nodata: Some(-9999.),
    };
    assert_eq!(
        unscaled_nodata(&asset, &[], None),
        [-9999., -9999. * 0.01, -20001.]
    );
    let q = MockQuery {
        unscale: true,
        bidx: vec![3, 1, 2, 3],
        ..Default::default()
    };
    // The query sentinel replaces the file sentinel. The first pixel is
    // partially valid, the second is fully masked.
    let nan = f32::NAN;
    let npy = make_f32_npy(
        &[
            vec![nan, nan],
            vec![0., nan],
            vec![nan, nan],
            vec![nan, nan],
            vec![255., 0.],
        ],
        1,
        2,
    );
    let asked = build_array_asked(
        &q,
        Some(&"a.npy"),
        vec![],
        None,
        true,
        None,
        Some(-100.),
        None,
    );
    let out = apply_array_product(
        asked,
        None,
        &[asset],
        None,
        None,
        ArrayProduct::StagedF32Npy(npy),
        |_| Default::default(),
        |_, _, _| Ok(None),
    )
    .unwrap();
    let (_, start) = f32_npy_shape(&out).unwrap();
    let values: Vec<_> = out[start..]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    for (plane, expected) in [-203., 0., -1., -203., f32::MAX].into_iter().enumerate() {
        assert_eq!(values[plane * 2], expected);
    }
    assert!((0..4).all(|plane| values[plane * 2 + 1].is_nan()));
    assert_eq!(values[9], f32::MIN);
}

#[test]
fn apply_array_asked_unscale_return_mask_false_preserves_nan_nodata() {
    // When unscale=true and return_mask=false, invalid pixels must remain NaN instead of
    // being filled with the raw pre-unscale integer nodata sentinel.
    let npy = make_f32_npy(&[vec![1.5, f32::NAN, 3.25, 4.0]], 2, 2);
    let assets = [MockAsset {
        transforms: &[(1., 0.)],
        sample_type: SampleType::Int16,
        nodata: Some(-9999.0),
    }];

    let q_unscale = MockQuery {
        unscale: true,
        ..MockQuery::default()
    };
    let asked = build_array_asked(
        &q_unscale,
        Some(&"a.npy"),
        vec![],
        None,
        false,
        None,
        Some(-9999.0),
        None,
    );
    let out = apply_array_product(
        asked,
        None,
        &assets,
        None,
        None,
        ArrayProduct::StagedF32Npy(npy),
        |_| GeoTiffWriteOptions::default(),
        |_, _, _| Ok(None),
    )
    .unwrap();
    assert!(
        out.windows(4).any(|w| w == b"<f4'"),
        "unscaled Int16 promotes to float32"
    );
    let tail = &out[out.len() - 16..];
    let vals: Vec<f32> = tail
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(vals[0], 1.5);
    assert!(
        vals[1].is_nan(),
        "expected NaN for invalid pixel under unscale=true, got {}",
        vals[1]
    );
    assert_eq!(vals[2], 3.25);
    assert_eq!(vals[3], 4.0);
}

#[tokio::test]
async fn apply_mosaic_array_asked_short_circuits_on_count_stdev_iqr() {
    let npy = make_f32_npy(&[vec![1.0, 2.0, 3.0, 4.0]], 2, 2);
    let urls = vec!["mem://a.tif".to_string(), "mem://b.tif".to_string()];
    let q = MockQuery::default();

    // Selection::Count short-circuits to Uint8 without calling open_cogs
    let opened = AtomicBool::new(false);
    let asked = build_array_asked(&q, Some(&"t.npy"), vec![], None, false, None, None, None);
    let out = apply_mosaic_array_asked(
        asked,
        &urls,
        Selection::Count,
        npy.clone(),
        |_| async {
            opened.store(true, Ordering::SeqCst);
            Vec::<MockAsset>::new()
        },
        |_| GeoTiffWriteOptions::default(),
        |_, _, _| Ok(None),
    )
    .await
    .unwrap();
    assert!(
        !opened.load(Ordering::SeqCst),
        "Count must short-circuit before opening COGs"
    );
    assert!(out.windows(4).any(|w| w == b"|u1'"));

    // Selection::Stdev -> Float64, Selection::Iqr -> Float32 for NPY / Float64 for TIFF
    assert_eq!(
        mosaic_selection_dtype(Selection::Stdev, false),
        Some(SampleType::Float64)
    );
    assert_eq!(
        mosaic_selection_dtype(Selection::Iqr, false),
        Some(SampleType::Float32)
    );
    assert_eq!(
        mosaic_selection_dtype(Selection::Iqr, true),
        Some(SampleType::Float64)
    );
    assert_eq!(mosaic_selection_dtype(Selection::First, false), None);
}

#[test]
fn semicolon_rescale_zeros_partial_nodata_npy_with_and_without_mask() {
    for bands in [vec![2], vec![4, 2], vec![1, 2, 3], vec![1, 2, 3, 4]] {
        let planes: Vec<_> = bands
            .iter()
            .map(|&b| vec![if b == 2 { f32::NAN } else { 800. }, 4000.])
            .collect();
        let spec = ShownPaintSpec {
            return_mask: false,
            colormap: ColormapName::Grayscale,
            has_expr: true,
            has_rescale: true,
            rescale_ranges: vec![(0., 4000.)],
            color_formula: None,
        };
        let out = shown_array_bytes(&spec, &make_f32_npy(&planes, 1, 2), |_| Some(None)).unwrap();
        assert_eq!(
            &out[out.len() - 2 * bands.len()..],
            [0, 255].repeat(bands.len()),
            "{bands:?}"
        );
        let mut masked = planes;
        masked.push(vec![0., 255.]);
        let spec = ShownPaintSpec {
            return_mask: true,
            ..spec
        };
        let out = shown_array_bytes(&spec, &make_f32_npy(&masked, 1, 2), |_| Some(None)).unwrap();
        assert_eq!(
            &out[out.len() - 2 * masked.len()..],
            [0, 255].repeat(masked.len())
        );
    }
}

#[cfg(feature = "writer")]
#[test]
fn semicolon_rescale_without_mask_zeros_partial_nodata_tiff() {
    for n in [1, 2, 4, 5] {
        let raw: Vec<_> = (0..n)
            .flat_map(|b| [if b == 1 || n == 1 { f32::NAN } else { 800. }, 4000.])
            .flat_map(f32::to_le_bytes)
            .collect();
        let tif =
            cogzilla_tiff::geotiff::encode_geotiff_f32(2, 1, &raw, [0., 0., 2., 1.], 4326, false);
        let out =
            rescale_expression_geotiff(&tif, &[(0., 4000.)], false, Default::default()).unwrap();
        let index = cogzilla_tiff::parse_cog(&out).unwrap();
        let ifd = index.full_res();
        assert_eq!(ifd.samples_per_pixel as usize, n);
        let start = ifd.tile_offsets[0] as usize;
        assert_eq!(&out[start..start + n], vec![0; n]);
        assert_eq!(&out[start + n..start + 2 * n], vec![255; n]);
    }
}

#[cfg(feature = "writer")]
#[test]
fn semicolon_rescale_preserves_explicit_tiff_mask() {
    let raw: Vec<_> = [f32::NAN, 800., f32::NAN, 4000.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let tif = cogzilla_tiff::geotiff::encode_geotiff_f32(2, 1, &raw, [0., 0., 2., 1.], 4326, true);
    let out = rescale_expression_geotiff(&tif, &[(0., 4000.)], true, Default::default()).unwrap();
    let ramp = cogzilla_raster::RescaleSpec::new(0., 4000.);
    let prior = cogzilla_tiff::geotiff::retype_f32_geotiff_by_band(
        &tif,
        SampleType::Uint8,
        true,
        None,
        |_, v| f64::from(ramp.apply_u8(v as f32)),
        Default::default(),
    )
    .unwrap();
    assert_eq!(out, prior);
    assert!(
        cogzilla_tiff::parse_cog(&out)
            .unwrap()
            .full_res()
            .mask_ifd
            .is_some()
    );
}

#[test]
fn unmasked_stac_npy_follows_reordered_repeated_slots_and_query_override() {
    let assets = [Some(-2.), None, Some(-9999.)].map(|nodata| MockAsset {
        transforms: &[(1., 0.)],
        sample_type: SampleType::Float32,
        nodata,
    });
    let q = MockQuery {
        bidx: vec![3, 2, 1, 3],
        ..Default::default()
    };
    for nd in [None, Some(-7.)] {
        let asked = build_array_asked(
            &q,
            Some(&"a.npy"),
            vec!["a".into(), "b".into(), "c".into()],
            None,
            false,
            None,
            nd,
            None,
        );
        let data = make_f32_npy(&vec![vec![f32::NAN, 42.]; 4], 1, 2);
        let out = apply_array_product(
            asked,
            None,
            &assets,
            None,
            None,
            ArrayProduct::StagedF32Npy(data),
            |_| GeoTiffWriteOptions::default(),
            |_, _, _| Ok(None),
        )
        .unwrap();
        let (_, start) = f32_npy_shape(&out).unwrap();
        let values: Vec<_> = out[start..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        for (plane, fill) in values.chunks_exact(2).zip([-9999., f32::NAN, -2., -9999.]) {
            let expected = nd.map_or(fill, |v| v as f32);
            assert!(plane[0] == expected || (plane[0].is_nan() && expected.is_nan()));
            assert_eq!(plane[1], 42.);
        }
    }
}

#[test]
fn staged_typing_input_preserves_duplicate_asset_bare_and_expr_occurrences_3402() {
    // Occurrence 0 is `red` (Uint32) with own expression `b1 / 2.0` (-> Float64),
    // occurrence 1 is bare `red` (Uint8, None -> Uint8). `StagedTypingInput` keeps both
    // occurrences distinct instead of collapsing or broadcasting by asset name.
    let assets = [
        MockAsset {
            transforms: &[(1., 0.)],
            sample_type: SampleType::Uint32,
            nodata: None,
        },
        MockAsset {
            transforms: &[(1., 0.)],
            sample_type: SampleType::Uint8,
            nodata: None,
        },
    ];
    let q = MockQuery {
        has_expr_raw: true,
        ..MockQuery::default()
    };
    let own = vec![Some("b1 / 2.0".to_string()), None];
    let asked = build_array_asked(
        &q,
        Some(&"tile.npy"),
        vec!["red".into(), "red".into()],
        Some("b1 / 2.0;b1".into()),
        false,
        Some((own.clone(), String::new())),
        None,
        None,
    );
    let data = make_f32_npy(&[vec![1.5, 2.5], vec![10.0, 20.0]], 1, 2);
    let out = apply_array_product(
        asked,
        None,
        &assets,
        Some(StagedTypingInput {
            sample_types: &[SampleType::Uint32, SampleType::Uint8],
            own_exprs: &own,
        }),
        None,
        ArrayProduct::StagedF32Npy(data),
        |_| GeoTiffWriteOptions::default(),
        |_, _, _| Ok(None),
    )
    .unwrap();
    // Float64 (from `b1 / 2.0` on Uint32) promoted with Uint8 (from bare occurrence) -> `<f8`.
    assert!(
        out.windows(4).any(|w| w == b"<f8'"),
        "expected Float64 promotion across bare + expr duplicate asset"
    );
}
