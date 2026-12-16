use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;

use crate::context::TilerContext;
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;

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
    let store = MemoryByteStore::new();
    store.insert("mem://bbox_ramp.tif", make_f32_ramp_cog(w, h, bbox));
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog("mem://bbox_ramp.tif").await.unwrap();
    (ctx, cog)
}

fn single_band_req() -> RenderStyle {
    RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    }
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
    let bands = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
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
    let style = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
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
