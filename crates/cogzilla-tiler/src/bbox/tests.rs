use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;

use crate::context::TilerContext;
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;
use crate::test_support::{band_style, rgb_style};

use super::{
    BboxRenderRequest, ResolveCogGridRequest, render_bbox_with_request, resolve_cog_grid_for_bbox,
    select_ifd_for_bbox,
};

fn make_f32_ramp_cog(w: u32, h: u32, bbox: [f64; 4]) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .build_f32_fn(1, |_, x, y| (y * 100 + x) as f32)
}

async fn setup_ramp_cog(
    w: u32,
    h: u32,
    bbox: [f64; 4],
) -> (TilerContext<MemoryByteStore>, Arc<cogzilla_io::OpenedCog>) {
    crate::test_support::open_mem_cog("mem://bbox_ramp.tif", make_f32_ramp_cog(w, h, bbox)).await
}

fn single_band_req() -> RenderStyle {
    band_style(1, (0.0, 255.0), ColormapName::Grayscale)
}

#[tokio::test]
async fn bbox_rejects_empty_and_over_limit_assets_and_invalid_bboxes() {
    let (ctx, cog) = setup_ramp_cog(8, 8, [0.0, 0.0, 8.0, 8.0]).await;
    let bands = single_band_req();
    let ortho = OrthoOptions::default();

    // 0 assets -> BadRequest
    let err = render_bbox_with_request(
        &ctx,
        &[],
        &BboxRenderRequest::new([0.0, 0.0, 8.0, 8.0], 4, 4, &bands, OutputFormat::RawF32)
            .resample(ResampleMode::Nearest)
            .ortho(&ortho),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

    // > 16 assets -> BadRequest
    let too_many: Vec<_> = (0..17).map(|_| cog.clone()).collect();
    let err = render_bbox_with_request(
        &ctx,
        &too_many,
        &BboxRenderRequest::new([0.0, 0.0, 8.0, 8.0], 4, 4, &bands, OutputFormat::RawF32)
            .resample(ResampleMode::Nearest)
            .ortho(&ortho),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

    // Invalid bboxes: min_y >= max_y, min_x == max_x, NaN, Inf
    for bad_bbox in [
        [0.0, 8.0, 8.0, 0.0],
        [0.0, 4.0, 8.0, 4.0],
        [4.0, 0.0, 4.0, 8.0],
        [f64::NAN, 0.0, 8.0, 8.0],
        [0.0, 0.0, f64::INFINITY, 8.0],
    ] {
        let err = render_bbox_with_request(
            &ctx,
            std::slice::from_ref(&cog),
            &BboxRenderRequest::new(bad_bbox, 4, 4, &bands, OutputFormat::RawF32)
                .resample(ResampleMode::Nearest)
                .ortho(&ortho),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "expected BadRequest for {bad_bbox:?}, got {err:?}"
        );
    }

    // Unsupported MultiBand count (2 bands) for visual PNG output
    let two_bands = RenderStyle::MultiBand {
        bands_1based: vec![1, 1],
    };
    let err = render_bbox_with_request(
        &ctx,
        std::slice::from_ref(&cog),
        &BboxRenderRequest::new([0.0, 0.0, 8.0, 8.0], 4, 4, &two_bands, OutputFormat::Png)
            .resample(ResampleMode::Nearest)
            .ortho(&ortho),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
}

#[tokio::test]
async fn select_ifd_for_bbox_computes_aspect_and_resolution() {
    let (ctx, cog) = setup_ramp_cog(16, 8, [10.0, 20.0, 26.0, 28.0]).await;

    // Geographic bbox with 2:1 aspect rendered at 8x4 -> dlx = 2.0, dly = 2.0
    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = select_ifd_for_bbox(
        &ctx,
        &cog,
        [10.0, 20.0, 26.0, 28.0],
        &CrsModel::WGS84,
        false,
        8,
        4,
    )
    .unwrap();
    assert_eq!(crs, CrsModel::WGS84);
    assert_eq!(ifd_idx, 0);
    assert!((dlx - 2.0).abs() < 1e-9);
    assert!((dly - 2.0).abs() < 1e-9);
    assert!((target_rx - 2.0).abs() < 1e-6);
    assert!((target_ry - 2.0).abs() < 1e-6);

    // Native preview computes resolution from full IFD dimensions / requested (w, h)
    let (_, np_ifd, _, _, np_rx, np_ry) = select_ifd_for_bbox(
        &ctx,
        &cog,
        [10.0, 20.0, 26.0, 28.0],
        &CrsModel::WGS84,
        true,
        4,
        2,
    )
    .unwrap();
    assert_eq!(np_ifd, 0);
    // Native pixel size is 1.0 deg; 16/4 = 4.0 and 8/2 = 4.0
    assert!((np_rx - 4.0).abs() < 1e-6);
    assert!((np_ry - 4.0).abs() < 1e-6);
}

#[tokio::test]
async fn bbox_render_round_trip_clamping_and_out_of_bounds() {
    let (ctx, cog) = setup_ramp_cog(8, 8, [0.0, 0.0, 8.0, 8.0]).await;
    let bands = single_band_req();
    let ortho = OrthoOptions::default();

    // Exact 1:1 bbox read returns the exact synthetic ramp values
    let raw = render_bbox_with_request(
        &ctx,
        std::slice::from_ref(&cog),
        &BboxRenderRequest::new([0.0, 0.0, 8.0, 8.0], 8, 8, &bands, OutputFormat::RawF32)
            .resample(ResampleMode::Nearest)
            .ortho(&ortho),
    )
    .await
    .unwrap();
    assert_eq!(raw.len(), 8 * 8 * 4);
    let vals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for y in 0..8usize {
        for x in 0..8usize {
            let expected = (y * 100 + x) as f32;
            assert!(
                (vals[y * 8 + x] - expected).abs() < 1e-5,
                "mismatch at ({x}, {y}): got {}, expected {expected}",
                vals[y * 8 + x]
            );
        }
    }

    // Sub-window bbox [2, 2, 6, 6] at 4x4 reads rows 2..6 (top-down: y=2..6), cols 2..6
    let sub = render_bbox_with_request(
        &ctx,
        std::slice::from_ref(&cog),
        &BboxRenderRequest::new([2.0, 2.0, 6.0, 6.0], 4, 4, &bands, OutputFormat::RawF32)
            .resample(ResampleMode::Nearest)
            .ortho(&ortho),
    )
    .await
    .unwrap();
    assert_eq!(sub.len(), 4 * 4 * 4);
    let sub_vals: Vec<f32> = sub
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // Top-left of [2, 2, 6, 6] is lon=2..3, lat=5..6 => source col=2, row=2 => 202.0
    assert!((sub_vals[0] - 202.0).abs() < 1e-5, "got {}", sub_vals[0]);
    // Bottom-right of [2, 2, 6, 6] is lon=5..6, lat=2..3 => source col=5, row=5 => 505.0
    assert!((sub_vals[15] - 505.0).abs() < 1e-5, "got {}", sub_vals[15]);

    // Zero dimensions are clamped to 1x1
    let clamped = render_bbox_with_request(
        &ctx,
        std::slice::from_ref(&cog),
        &BboxRenderRequest::new([0.0, 0.0, 8.0, 8.0], 0, 0, &bands, OutputFormat::RawF32)
            .native_preview()
            .resample(ResampleMode::Nearest),
    )
    .await
    .unwrap();
    assert_eq!(clamped.len(), 4);

    // Completely out-of-bounds bbox returns NotFound
    let oob = render_bbox_with_request(
        &ctx,
        std::slice::from_ref(&cog),
        &BboxRenderRequest::new([50.0, 50.0, 60.0, 60.0], 4, 4, &bands, OutputFormat::RawF32)
            .resample(ResampleMode::Nearest)
            .ortho(&ortho),
    )
    .await;
    assert!(
        matches!(oob, Err(TilerError::OutOfBounds(_))),
        "got {oob:?}"
    );
}

#[tokio::test]
async fn resolve_cog_grid_for_bbox_fetches_tiles_and_rejects_bad_bands() {
    let (ctx, cog) = setup_ramp_cog(8, 8, [0.0, 0.0, 8.0, 8.0]).await;
    let req = ResolveCogGridRequest {
        bbox: [0.0, 0.0, 8.0, 8.0],
        dst_crs: &CrsModel::WGS84,
        w: 4,
        h: 4,
        poly_mask: None,
        resample: ResampleMode::Nearest,
        return_mask: false,
    };

    // Empty cogs -> Ok(None)
    assert!(
        resolve_cog_grid_for_bbox(&ctx, &[], &[1], &req)
            .await
            .unwrap()
            .is_none()
    );

    // Valid single COG resolution
    let resolved = resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[1], &req)
        .await
        .unwrap()
        .expect("grid resolved");
    assert_eq!(resolved.ifd_width, 8);
    assert_eq!(resolved.ifd_height, 8);
    assert!(resolved.bound_planes.single_cog);
    let (refs, scale, offset) = resolved.band_source_refs(0, None, false);
    assert!(!refs.is_empty());
    assert!(refs.iter().any(Option::is_some));
    assert_eq!((scale, offset), (1.0, 0.0));

    // Band 0 and band 2 out of range for 1-band COG
    for bad_band in [0u16, 2u16] {
        let err = resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[bad_band], &req)
            .await
            .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
    }
}

#[tokio::test]
async fn straight_alpha_weights_only_visual_rgb() {
    let bbox = [0.0, 0.0, 2.0, 1.0];
    let bands = rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]);
    for (kind, expected) in [(2, [40, 0, 200, 153]), (1, [120, 0, 120, 153])] {
        let store = MemoryByteStore::new();
        let data = cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 1)
            .bounds(bbox)
            .raw_photometric(2)
            .extra_samples(&[kind])
            .build_raw_ifd(4, 8, 1, &[240, 0, 0, 51, 0, 0, 240, 255]);
        store.insert("mem://alpha.tif", data);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cogs = [ctx.open_cog("mem://alpha.tif").await.unwrap()];
        for mode in [ResampleMode::Average, ResampleMode::Bilinear] {
            let rgba = render_bbox_with_request(
                &ctx,
                &cogs,
                &BboxRenderRequest::new(bbox, 1, 1, &bands, OutputFormat::RawRgba)
                    .return_mask(true)
                    .resample(mode),
            )
            .await
            .unwrap();
            assert_eq!(&rgba[..], &expected, "ExtraSamples={kind}, {mode}");
        }
        let npy = render_bbox_with_request(
            &ctx,
            &cogs,
            &BboxRenderRequest::new(bbox, 1, 1, &bands, OutputFormat::Npy)
                .return_mask(true)
                .resample(ResampleMode::Average),
        )
        .await
        .unwrap();
        let values: Vec<_> = npy[npy.len() - 16..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values, [120.0, 0.0, 120.0, 153.0]);
        let nearest = render_bbox_with_request(
            &ctx,
            &cogs,
            &BboxRenderRequest::new(bbox, 2, 1, &bands, OutputFormat::RawRgba)
                .return_mask(true)
                .resample(ResampleMode::Nearest),
        )
        .await
        .unwrap();
        assert_eq!(&nearest[..], &[240, 0, 0, 51, 0, 0, 240, 255]);
    }
}

#[tokio::test]
async fn straight_alpha_nodata_is_per_channel() {
    let bbox = [0.0, 0.0, 2.0, 1.0];
    let style = rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]);
    for (pixels, nodata, expected) in [
        (
            [0, 0, 0, 51, 100, 100, 100, 255],
            Some(0.0),
            [100, 100, 100, 153],
        ),
        (
            [0, 0, 0, 127, 100, 100, 100, 255],
            Some(0.0),
            [100, 100, 100, 191],
        ),
        (
            [0, 0, 0, 255, 100, 100, 100, 255],
            Some(0.0),
            [100, 100, 100, 255],
        ),
        (
            [0, 100, 100, 51, 100, 100, 100, 255],
            Some(0.0),
            [100, 100, 100, 153],
        ),
        // Only red excludes the first tap. Green and blue retain its 1/6 weight.
        (
            [0, 160, 40, 51, 100, 100, 100, 255],
            Some(0.0),
            [100, 110, 90, 153],
        ),
        (
            [240, 30, 50, 0, 100, 100, 100, 128],
            None,
            [100, 100, 100, 64],
        ),
    ] {
        let store = MemoryByteStore::new();
        let data = cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 1)
            .bounds(bbox)
            .raw_photometric(2)
            .extra_samples(&[2])
            .nodata(nodata)
            .build_raw_ifd(4, 8, 1, &pixels);
        store.insert("mem://alpha.tif", data);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cogs = [ctx.open_cog("mem://alpha.tif").await.unwrap()];
        for mode in [
            ResampleMode::Average,
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::Lanczos,
        ] {
            let rgba = render_bbox_with_request(
                &ctx,
                &cogs,
                &BboxRenderRequest::new(bbox, 1, 1, &style, OutputFormat::RawRgba)
                    .return_mask(true)
                    .resample(mode),
            )
            .await
            .unwrap();
            assert_eq!(&rgba[..], &expected, "{pixels:?}, {mode}");
        }
    }
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn rgb_luma_algorithm_renders_exact_geotiff_pixel() {
    use crate::style::resolve::{StyleInputs, build_render_style};
    use cogzilla_raster::SampleType;
    let bbox = [0., 0., 1., 1.];
    for (algorithm, dtype, rgb, expected) in [
        ("grayscale", SampleType::Uint16, [28595.; 3], 28595.),
        ("bitonal", SampleType::Uint8, [15., 179., 153.], 0.),
    ] {
        let store = MemoryByteStore::new();
        let data = cogzilla_tiff::fixture::GeoTiffBuilder::new(1, 1)
            .bounds(bbox)
            .build_typed_f64(dtype, 3, &rgb);
        store.insert("mem://rgb.tif", data);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cogs = [ctx.open_cog("mem://rgb.tif").await.unwrap()];
        let style = build_render_style(
            &StyleInputs {
                algorithm: Some(algorithm),
                ..Default::default()
            },
            3,
            dtype,
        )
        .unwrap();
        let npy = render_bbox_with_request(
            &ctx,
            &cogs,
            &BboxRenderRequest::new(bbox, 1, 1, &style, OutputFormat::Npy)
                .return_mask(true)
                .resample(ResampleMode::Nearest),
        )
        .await
        .unwrap();
        let pixel: Vec<_> = npy[npy.len() - 8..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(pixel, [expected, 255.], "{algorithm}");
    }
}

/// Reads of the left pixel, which has zero alpha, and the opaque right one.
/// `None` is a missing sample.
#[cfg(feature = "zonal")]
#[tokio::test]
async fn zero_alpha_keeps_ungoverned_samples_in_every_reader_3330() {
    use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample};
    type Pixel = &'static [Option<u8>];
    const N: Option<u8> = None;
    let v = Some;
    type Case = (&'static [u16], Option<f64>, [&'static [u8]; 2], [Pixel; 2]);
    let cases: &[Case] = &[
        (
            &[0, 1],
            None,
            [&[0, 0, 0, 79, 0], &[1, 2, 3, 80, 255]],
            [&[N, N, N, Some(79)], &[Some(1), Some(2), Some(3), Some(80)]],
        ),
        (
            &[0, 2],
            None,
            [&[0, 0, 0, 79, 0], &[1, 2, 3, 80, 255]],
            [&[N, N, N, Some(79)], &[Some(1), Some(2), Some(3), Some(80)]],
        ),
        (
            &[2],
            None,
            [&[0, 0, 0, 0], &[193, 10, 20, 255]],
            [&[N, N, N], &[Some(193), Some(10), Some(20)]],
        ),
        (
            &[1],
            Some(193.),
            [&[0, 0, 0, 0], &[193, 10, 20, 255]],
            [&[Some(0); 3], &[N, Some(10), Some(20)]],
        ),
        (
            &[2],
            Some(193.),
            [&[0, 0, 0, 0], &[193, 10, 20, 255]],
            [&[Some(0); 3], &[N, Some(10), Some(20)]],
        ),
    ];
    let mercator = CrsModel::WEB_MERCATOR;
    let tile = cogzilla_proj::TileCoord::new(1, 0, 0);
    let bbox = cogzilla_proj::tile_bounds_3857(tile).to_array();
    for planar in [false, true] {
        for &(extra_samples, nodata, pixels, expected) in cases {
            let context = format!("planar={planar} {extra_samples:?} nodata={nodata:?}");
            let layout = if planar {
                GeoTiffLayout::Planar
            } else {
                GeoTiffLayout::Chunky
            };
            let spp = pixels[0].len();
            let bytes = cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 1)
                .bounds(bbox)
                .epsg(3857)
                .photometric(GeoTiffPhotometric::Rgb)
                .extra_samples(extra_samples)
                .nodata(nodata)
                .build_raw(spp as u16, GeoTiffSample::U8, layout, |out| {
                    if planar {
                        for band in 0..spp {
                            out.extend_from_slice(&[pixels[0][band], pixels[1][band]]);
                        }
                    } else {
                        out.extend_from_slice(&pixels.concat());
                    }
                });
            let (ctx, cog) = crate::test_support::open_mem_cog("mem://3330.tif", bytes).await;
            let to_json = |pixel: Pixel| -> Vec<serde_json::Value> {
                pixel
                    .iter()
                    .map(|v| v.map_or(serde_json::Value::Null, |v| f64::from(v).into()))
                    .collect()
            };

            let points = crate::point_batch::sample_cog_points_at_ifd(
                &ctx,
                &cog,
                0,
                &[(-135., 40.), (-45., 40.)],
                None,
                ResampleMode::Nearest,
                false,
                None,
                0,
            )
            .await
            .unwrap();
            assert_eq!(
                serde_json::json!(points.values_as_json_rows()),
                serde_json::json!([to_json(expected[0]), to_json(expected[1])]),
                "point {context}"
            );

            let stats = crate::statistics::compute_statistics_with_options(
                &ctx,
                &cog,
                1024,
                None,
                false,
                None,
                &Default::default(),
            )
            .await
            .unwrap();
            for band in 0..expected[0].len() {
                let valid = expected.iter().filter(|p| p[band].is_some()).count();
                let found = &stats[format!("b{}", band + 1)]["valid_pixels"];
                assert_eq!(
                    found.as_f64(),
                    Some(valid as f64),
                    "statistics {context} {band}"
                );
            }

            for band in 0..expected[0].len() {
                let want = [expected[0][band], expected[1][band]];
                let style = band_style(band as u16 + 1, (0., 255.), ColormapName::Grayscale);
                let floats = |raw: &[u8]| -> Vec<Option<u8>> {
                    raw.chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .map(|x| (!x.is_nan()).then_some(x as u8))
                        .collect()
                };
                let request = |format| {
                    BboxRenderRequest::new(bbox, 2, 1, &style, format)
                        .dst_crs(&mercator)
                        .resample(ResampleMode::Nearest)
                        .return_mask(true)
                };
                let cogs = [cog.clone()];
                let raw = render_bbox_with_request(&ctx, &cogs, &request(OutputFormat::RawF32))
                    .await
                    .unwrap();
                assert_eq!(floats(&raw), want, "bbox {context} band {band}");

                // The mask plane says the same.
                let npy = render_bbox_with_request(&ctx, &cogs, &request(OutputFormat::Npy))
                    .await
                    .unwrap();
                let mask = &npy[npy.len() - 8..];
                let mask: Vec<_> = floats(mask).into_iter().map(|m| m != v(0)).collect();
                assert_eq!(mask, want.map(|v| v.is_some()), "npy {context} band {band}");

                let request = |format| crate::cog::TileRequest {
                    tile,
                    tile_size: 256,
                    bands: style.clone(),
                    resample: ResampleMode::Nearest,
                    format,
                    unscale: false,
                };
                let ortho = OrthoOptions::default();
                let raw = ctx
                    .render_tile_with_ortho(&cog, &request(OutputFormat::RawF32), &ortho)
                    .await
                    .unwrap();
                let raw = floats(&raw);
                assert_eq!([raw[0], raw[255]], want, "tile {context} band {band}");
                // Visual images draw the ExtraSamples opacity channel consistently regardless
                // of neighboring translucency (#3213, #3216), while numeric reads above follow
                // GDAL nodata precedence (#3330).
                let rgba = ctx
                    .render_tile_with_ortho(&cog, &request(OutputFormat::RawRgba), &ortho)
                    .await
                    .unwrap();
                assert_eq!(rgba[3], 0, "image {context} band {band}");
                assert_eq!(
                    rgba[255 * 4 + 3] > 0,
                    want[1].is_some(),
                    "image {context} band {band}"
                );
            }
            let style = rgb_style([1, 2, 3], [0.; 3], [255.; 3]);
            let request = BboxRenderRequest::new(bbox, 2, 1, &style, OutputFormat::RawRgba)
                .dst_crs(&mercator)
                .resample(ResampleMode::Nearest)
                .return_mask(true);
            let rgba = render_bbox_with_request(&ctx, std::slice::from_ref(&cog), &request)
                .await
                .unwrap();
            assert_eq!((rgba[3], rgba[7]), (0, 255), "image {context}");
        }
    }
}

/// Regression coverage for Astra review findings on #3330:
/// - Nodata-tagged RGBA renders opaque in PNG/WebP/RGB bilinear/mosaics (matches rio-tiler 9.6.1).
/// - Warm-cache direct bbox & statistics calls honor `nodata_override` precedence in both directions.
/// - Mixed color + independent extra band NPY masks stay valid even when another pixel has
///   intermediate alpha (128).
/// - Internal mask IFD supersedes source alpha in NPY and PNG/WebP (while an unusable 0x0 mask
///   IFD falls back to source alpha).
#[cfg(feature = "zonal")]
#[tokio::test]
async fn alpha_precedence_overrides_mixed_npy_and_internal_mask_3330() {
    use cogzilla_tiff::fixture::RawTiffBuilder;

    let mercator = CrsModel::WEB_MERCATOR;
    let tile = cogzilla_proj::TileCoord::new(1, 0, 0);
    let bbox = cogzilla_proj::tile_bounds_3857(tile).to_array();
    let rgb = rgb_style([1, 2, 3], [0.; 3], [255.; 3]);
    let ortho = OrthoOptions::default();

    // 1. Nodata-tagged RGBA renders pixel 0 (alpha=0) with the same visual opacity (0) whether
    // its neighbor pixel has alpha=255 or alpha=128 (block-independent visual opacity), while
    // numeric reads keep [10, 20, 30] valid under GDAL_NODATA=193.
    for neighbor_alpha in [255u8, 128] {
        let tif_nd = RawTiffBuilder::new(2, 1)
            .bands(4)
            .photometric(2)
            .extra_samples(2)
            .nodata("193")
            .geo_bbox(3857, bbox)
            .pixels_u8(&[10, 20, 30, 0, 40, 50, 60, neighbor_alpha])
            .build();
        let (ctx, cog_nd) = crate::test_support::open_mem_cog("mem://nd-rgba.tif", tif_nd).await;
        for fmt in [
            OutputFormat::RawRgba,
            OutputFormat::Png,
            OutputFormat::Webp { quality: None },
        ] {
            let req = BboxRenderRequest::new(bbox, 2, 1, &rgb, fmt)
                .dst_crs(&mercator)
                .resample(ResampleMode::Nearest)
                .return_mask(true);
            let got = render_bbox_with_request(&ctx, std::slice::from_ref(&cog_nd), &req)
                .await
                .unwrap();
            let want_raw = [10u8, 20, 30, 0, 40, 50, 60, neighbor_alpha];
            let want = crate::encode::encode_rgba_output(2, 1, &want_raw, fmt, true);
            assert_eq!(
                got, want,
                "nodata-tagged RGBA bbox neighbor={neighbor_alpha} {fmt:?}"
            );
        }
        let tile_rgba = ctx
            .render_tile_with_ortho(
                &cog_nd,
                &crate::cog::TileRequest {
                    tile,
                    tile_size: 256,
                    bands: rgb.clone(),
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawRgba,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .unwrap();
        assert_eq!(
            (tile_rgba[3], tile_rgba[255 * 4 + 3]),
            (0, neighbor_alpha),
            "nodata-tagged RGBA tile neighbor={neighbor_alpha}"
        );
    }

    // 2. Warm-cache direct bbox & statistics nodata overrides in both directions (chunky + planar).
    for planar in [1u16, 2] {
        let px = [7u8, 8, 9, 0];
        let tiles = if planar == 2 {
            px.iter().map(|&b| vec![b]).collect()
        } else {
            vec![px.to_vec()]
        };
        let tif_with_nd = RawTiffBuilder::new(1, 1)
            .bands(4)
            .photometric(2)
            .planar(planar)
            .extra_samples(2)
            .nodata("193")
            .geo_bbox(3857, bbox)
            .tiles_bytes(tiles.clone())
            .build();
        let tif_no_nd = RawTiffBuilder::new(1, 1)
            .bands(4)
            .photometric(2)
            .planar(planar)
            .extra_samples(2)
            .geo_bbox(3857, bbox)
            .tiles_bytes(tiles)
            .build();
        let (ctx1, c_with_nd) =
            crate::test_support::open_mem_cog("mem://warm-with-nd.tif", tif_with_nd).await;
        let b1 = band_style(1, (0., 255.), ColormapName::Grayscale);

        // Prime cache with on-disk nodata=193 (alpha suppressed -> pixel valid = 7).
        let base_req = BboxRenderRequest::new(bbox, 1, 1, &b1, OutputFormat::RawF32)
            .dst_crs(&mercator)
            .resample(ResampleMode::Nearest)
            .return_mask(true);
        let raw_base = render_bbox_with_request(&ctx1, std::slice::from_ref(&c_with_nd), &base_req)
            .await
            .unwrap();
        assert_eq!(f32::from_le_bytes(raw_base[..4].try_into().unwrap()), 7.0);

        // Override with out-of-range 999 or NaN -> alpha becomes authoritative -> NaN / 0 valid_pixels!
        for ov in [999.0, f64::NAN] {
            let raw_ov = render_bbox_with_request(
                &ctx1,
                std::slice::from_ref(&c_with_nd),
                &base_req.nodata(Some(ov)),
            )
            .await
            .unwrap();
            assert!(
                f32::from_le_bytes(raw_ov[..4].try_into().unwrap()).is_nan(),
                "planar={planar} override={ov:?} bbox should mask via alpha"
            );
            let stats_ov = crate::statistics::compute_statistics_with_options(
                &ctx1,
                &c_with_nd,
                256,
                None,
                false,
                Some(ov),
                &Default::default(),
            )
            .await
            .unwrap();
            assert_eq!(
                stats_ov["b1"]["valid_pixels"].as_f64(),
                Some(0.0),
                "planar={planar} override={ov:?} stats should mask via alpha"
            );
        }

        // Reverse direction: prime cache with no nodata (alpha hides [7,8,9]), then override with 193.
        let (ctx2, c_no_nd) =
            crate::test_support::open_mem_cog("mem://warm-no-nd.tif", tif_no_nd).await;
        let raw_masked = render_bbox_with_request(&ctx2, std::slice::from_ref(&c_no_nd), &base_req)
            .await
            .unwrap();
        assert!(f32::from_le_bytes(raw_masked[..4].try_into().unwrap()).is_nan());

        let raw_recovered = render_bbox_with_request(
            &ctx2,
            std::slice::from_ref(&c_no_nd),
            &base_req.nodata(Some(193.0)),
        )
        .await
        .unwrap();
        assert_eq!(
            f32::from_le_bytes(raw_recovered[..4].try_into().unwrap()),
            7.0,
            "planar={planar} override=193 bbox should recover sample"
        );
        let stats_recovered = crate::statistics::compute_statistics_with_options(
            &ctx2,
            &c_no_nd,
            256,
            None,
            false,
            Some(193.0),
            &Default::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            stats_recovered["b1"]["valid_pixels"].as_f64(),
            Some(1.0),
            "planar={planar} override=193 stats should recover sample"
        );
    }

    // 3. Mixed color + extra band NPY ([1, 4]) on 5-band RGB+Extra+Alpha keeps mask=255 even when
    // another pixel in the same block has intermediate alpha=128.
    let es_0_2: Vec<u8> = [0u16, 2].into_iter().flat_map(u16::to_le_bytes).collect();
    let tif_5b = RawTiffBuilder::new(2, 1)
        .bands(5)
        .photometric(2)
        .extra_tag(338, 3, 2, es_0_2)
        .geo_bbox(3857, bbox)
        .pixels_u8(&[10, 20, 30, 79, 0, 1, 2, 3, 80, 128])
        .build();
    let (ctx5, cog5) = crate::test_support::open_mem_cog("mem://five-band.tif", tif_5b).await;
    let mixed = RenderStyle::MultiBand {
        bands_1based: vec![1, 4],
    };
    let npy = render_bbox_with_request(
        &ctx5,
        std::slice::from_ref(&cog5),
        &BboxRenderRequest::new(bbox, 2, 1, &mixed, OutputFormat::Npy)
            .dst_crs(&mercator)
            .resample(ResampleMode::Nearest)
            .return_mask(true),
    )
    .await
    .unwrap();
    let mask_left = f32::from_le_bytes(npy[npy.len() - 8..npy.len() - 4].try_into().unwrap());
    let mask_right = f32::from_le_bytes(npy[npy.len() - 4..].try_into().unwrap());
    assert_eq!((mask_left, mask_right), (255.0, 255.0));

    // 4. All-valid internal mask IFD supersedes source alpha [0, 128] in both NPY and PNG/RawRgba.
    let mask_ifd = RawTiffBuilder::new(2, 1)
        .bands(1)
        .bps(1)
        .photometric(4)
        .new_subfile_type(4)
        .pixels_u8(&[0b1100_0000]);
    let tif_masked = RawTiffBuilder::new(2, 1)
        .bands(4)
        .photometric(2)
        .extra_samples(2)
        .geo_bbox(3857, bbox)
        .pixels_u8(&[10, 20, 30, 0, 40, 50, 60, 128])
        .page(mask_ifd)
        .build();
    let (ctx_m, cog_m) =
        crate::test_support::open_mem_cog("mem://masked-rgba.tif", tif_masked).await;
    let npy_m = render_bbox_with_request(
        &ctx_m,
        std::slice::from_ref(&cog_m),
        &BboxRenderRequest::new(bbox, 2, 1, &rgb, OutputFormat::Npy)
            .dst_crs(&mercator)
            .resample(ResampleMode::Nearest)
            .return_mask(true),
    )
    .await
    .unwrap();
    let m_left = f32::from_le_bytes(npy_m[npy_m.len() - 8..npy_m.len() - 4].try_into().unwrap());
    let m_right = f32::from_le_bytes(npy_m[npy_m.len() - 4..].try_into().unwrap());
    assert_eq!((m_left, m_right), (255.0, 255.0));
    let rgba_m = render_bbox_with_request(
        &ctx_m,
        std::slice::from_ref(&cog_m),
        &BboxRenderRequest::new(bbox, 2, 1, &rgb, OutputFormat::RawRgba)
            .dst_crs(&mercator)
            .resample(ResampleMode::Nearest)
            .return_mask(true),
    )
    .await
    .unwrap();
    assert_eq!((rgba_m[3], rgba_m[7]), (255, 255));

    // 5. Direct bbox and statistics preserve already-resolved exact 64-bit nodata views (> 2^53)
    // even when the caller also forwards the narrowed f64 nodata_override.
    let v_keep: u64 = 9_007_199_254_740_992; // 2^53
    let v_mask: u64 = 9_007_199_254_740_993; // 2^53 + 1 (rounds to 2^53 in f64)
    let u64_px: Vec<u8> = [v_keep, v_mask]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let tif_u64 = RawTiffBuilder::new(2, 1)
        .bands(1)
        .bps(64)
        .sample_format(1)
        .photometric(1)
        .geo_bbox(3857, bbox)
        .pixels_bytes(u64_px.clone())
        .build();
    let (ctx64, cog64) = crate::test_support::open_mem_cog("mem://u64-exact.tif", tif_u64).await;
    let exact_view = Arc::new(
        cog64
            .nodata_view(v_mask as f64, None, Some(v_mask))
            .expect("exact u64 view"),
    );
    let b1 = band_style(1, (0., 1.), ColormapName::Grayscale);
    let raw64 = render_bbox_with_request(
        &ctx64,
        std::slice::from_ref(&exact_view),
        &BboxRenderRequest::new(bbox, 2, 1, &b1, OutputFormat::RawF64)
            .dst_crs(&mercator)
            .resample(ResampleMode::Nearest)
            .nodata(Some(v_mask as f64))
            .return_mask(true),
    )
    .await
    .unwrap();
    let left64 = f64::from_le_bytes(raw64[..8].try_into().unwrap());
    let right64 = f64::from_le_bytes(raw64[8..16].try_into().unwrap());
    assert_eq!(left64, v_keep as f64);
    assert!(right64.is_nan(), "exact u64 nodata 2^53+1 must be masked");
    let stats64 = crate::statistics::compute_statistics_with_options(
        &ctx64,
        &exact_view,
        256,
        None,
        false,
        Some(v_mask as f64),
        &Default::default(),
    )
    .await
    .unwrap();
    assert_eq!(stats64["b1"]["valid_pixels"].as_f64(), Some(1.0));

    // Inverse case: on-disk nodata is 2^53+1, and caller explicitly requests nodata=2^53.
    // Because the opened COG is NOT an override view, the explicit override must replace the
    // on-disk sentinel (masking pixel 0 = 2^53 and keeping pixel 1 = 2^53+1 valid).
    let tif_u64_disk_nd = RawTiffBuilder::new(2, 1)
        .bands(1)
        .bps(64)
        .sample_format(1)
        .photometric(1)
        .nodata(v_mask.to_string())
        .geo_bbox(3857, bbox)
        .pixels_bytes(u64_px)
        .build();
    let (ctx64_inv, cog64_inv) =
        crate::test_support::open_mem_cog("mem://u64-disk-nd.tif", tif_u64_disk_nd).await;
    let raw64_inv = render_bbox_with_request(
        &ctx64_inv,
        std::slice::from_ref(&cog64_inv),
        &BboxRenderRequest::new(bbox, 2, 1, &b1, OutputFormat::RawF64)
            .dst_crs(&mercator)
            .resample(ResampleMode::Nearest)
            .nodata(Some(v_keep as f64))
            .return_mask(true),
    )
    .await
    .unwrap();
    let inv_left = f64::from_le_bytes(raw64_inv[..8].try_into().unwrap());
    let inv_right = f64::from_le_bytes(raw64_inv[8..16].try_into().unwrap());
    assert!(
        inv_left.is_nan(),
        "explicit 2^53 override must mask pixel 0"
    );
    assert_eq!(inv_right, v_mask as f64);
    let stats64_inv = crate::statistics::compute_statistics_with_options(
        &ctx64_inv,
        &cog64_inv,
        256,
        None,
        false,
        Some(v_keep as f64),
        &Default::default(),
    )
    .await
    .unwrap();
    assert_eq!(stats64_inv["b1"]["valid_pixels"].as_f64(), Some(1.0));

    // Third case: on-disk nodata is 2^53+1, and caller explicitly requests exact 2^53+1 via
    // `nodata_view` / `with_nodata_exact`. Provenance must survive so forwarding the narrowed f64
    // does not overwrite it with 2^53.
    let same_exact_view = Arc::new(
        cog64_inv
            .nodata_view(v_mask as f64, None, Some(v_mask))
            .expect("matching exact u64 override preserves provenance"),
    );
    assert_eq!(same_exact_view.id, cog64_inv.id);
    assert!(same_exact_view.has_nodata_override());
    let raw64_same = render_bbox_with_request(
        &ctx64_inv,
        std::slice::from_ref(&same_exact_view),
        &BboxRenderRequest::new(bbox, 2, 1, &b1, OutputFormat::RawF64)
            .dst_crs(&mercator)
            .resample(ResampleMode::Nearest)
            .nodata(Some(v_mask as f64))
            .return_mask(true),
    )
    .await
    .unwrap();
    let same_left = f64::from_le_bytes(raw64_same[..8].try_into().unwrap());
    let same_right = f64::from_le_bytes(raw64_same[8..16].try_into().unwrap());
    assert_eq!(same_left, v_keep as f64);
    assert!(same_right.is_nan());
    let stats64_same = crate::statistics::compute_statistics_with_options(
        &ctx64_inv,
        &same_exact_view,
        256,
        None,
        false,
        Some(v_mask as f64),
        &Default::default(),
    )
    .await
    .unwrap();
    assert_eq!(stats64_same["b1"]["valid_pixels"].as_f64(), Some(1.0));
}
