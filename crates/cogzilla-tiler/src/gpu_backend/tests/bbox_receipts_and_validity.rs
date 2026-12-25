//! End-to-end bbox renders on the GPU and on the CPU: receipts, pixel validity and flat or
//! zero-mean inputs, where a rounding error changes the result class (#3160).

use super::super::test_support::*;
use super::super::*;
use crate::ExprProgram;
use crate::bbox::{BboxRenderRequest, render_bbox_with_request_and_path};
use crate::plan::{RenderPath, RenderStyle};
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, PansharpenMethod, PansharpenParams, SpeckleAlgorithm};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiff::fixture::GeoTiffBuilder;

/// Render `tiffs` with `req` on the GPU, then on the CPU.
async fn render_both(
    gpu: &TestGpuBackend,
    tiffs: &[Vec<u8>],
    req: &BboxRenderRequest<'_>,
) -> [(Bytes, RenderPath); 2] {
    let mut out = Vec::new();
    for slot in [
        crate::gpu::GpuSlot::ready(Arc::clone(&gpu.gpu)),
        crate::gpu::GpuSlot::none(),
    ] {
        let store = MemoryByteStore::new();
        let uris: Vec<String> = (0..tiffs.len())
            .map(|i| format!("mem://bbox_3160_{i}.tif"))
            .collect();
        for (uri, tiff) in uris.iter().zip(tiffs) {
            store.insert(uri.as_str(), tiff.clone());
        }
        let ctx = crate::context::TilerContext::new_with_gpu(store, 4 * 1024 * 1024, slot);
        let mut cogs = Vec::new();
        for uri in &uris {
            cogs.push(ctx.open_cog(uri).await.unwrap());
        }
        out.push(
            render_bbox_with_request_and_path(&ctx, &cogs, req)
                .await
                .unwrap(),
        );
    }
    out.try_into().unwrap()
}

#[tokio::test]
async fn expr_rgb_partial_nan_pixel_is_transparent_3160() {
    let Some(gpu) = GpuBackend::try_init_always_exclusive_async(64 * 1024 * 1024).await else {
        return;
    };
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let tiff = GeoTiffBuilder::new(1, 1).bounds(bbox).build_typed_f64_fn(
        SampleType::Uint8,
        1,
        |_, _, _| 10.0,
    );
    for (exprs, want) in [
        (["sqrt(b1-11)", "b1", "b1"], [0; 4]),
        (["b1", "sqrt(b1-11)", "b1"], [0; 4]),
        (["b1", "b1", "sqrt(b1-11)"], [0; 4]),
        (["b1/(b1-10)", "b1", "b1"], [0; 4]),
        (["b1", "b1", "b1"], [10, 10, 10, 255]),
    ] {
        let style = RenderStyle::ExprRgb {
            progs: exprs.map(|e| ExprProgram::compile(e).unwrap()),
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let req = BboxRenderRequest {
            return_mask: true,
            ..BboxRenderRequest::new(bbox, 1, 1, &style, OutputFormat::RawRgba)
        };
        let [(g, g_path), (c, c_path)] = render_both(&gpu, std::slice::from_ref(&tiff), &req).await;
        assert_eq!((g_path, c_path), (RenderPath::Gpu, RenderPath::FusedCpu));
        assert_eq!(&g[..], want, "GPU {exprs:?}");
        assert_eq!(&c[..], want, "CPU {exprs:?}");

        // Masked numbers drop the same pixels.
        let raw = BboxRenderRequest {
            format: OutputFormat::RawF32,
            ..req
        };
        let [(g, g_path), (c, _)] = render_both(&gpu, std::slice::from_ref(&tiff), &raw).await;
        assert_eq!(g_path, RenderPath::Gpu);
        for (backend, raw) in [("GPU", &g), ("CPU", &c)] {
            let raw = decode_f32_le(raw);
            assert_eq!(raw.len(), 3);
            if want[3] == 0 {
                assert!(
                    raw.iter().all(|v| v.is_nan()),
                    "{backend} {exprs:?}: {raw:?}"
                );
            } else {
                assert_eq!(raw, [10.0; 3], "{backend} {exprs:?}");
            }
        }
    }
}

/// Plain RGB draws a pixel with any valid channel, unless the style needs all of them. The shader
/// has no strict mode, so the strict style renders on the CPU.
#[tokio::test]
async fn rgb_partial_nan_pixel_follows_require_all_valid_3160() {
    let Some(gpu) = GpuBackend::try_init_always_exclusive_async(64 * 1024 * 1024).await else {
        return;
    };
    let bbox = [0.0, 0.0, 2.0, 1.0];
    // The first pixel misses its red channel.
    let tiff = GeoTiffBuilder::new(2, 1)
        .bounds(bbox)
        .build_f32_fn(
            3,
            |band, x, _| {
                if band == 0 && x == 0 { f32::NAN } else { 10.0 }
            },
        );
    for (require_all_valid, path, first) in [
        (false, RenderPath::Gpu, [0, 10, 10, 255]),
        (true, RenderPath::FusedCpu, [0; 4]),
    ] {
        let style = RenderStyle::Rgb {
            require_all_valid,
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let req = BboxRenderRequest {
            return_mask: true,
            ..BboxRenderRequest::new(bbox, 2, 1, &style, OutputFormat::RawRgba)
        }
        .resample(ResampleMode::Nearest);
        let [(g, g_path), (c, _)] = render_both(&gpu, std::slice::from_ref(&tiff), &req).await;
        assert_eq!(g_path, path);
        for rgba in [&g, &c] {
            assert_eq!(rgba[..4], first, "require_all_valid={require_all_valid}");
            assert_eq!(rgba[4..], [10, 10, 10, 255]);
        }
    }
}

#[tokio::test]
async fn mixed_grid_pansharpen_receipt_names_its_backend_3160() {
    let Some(gpu) = GpuBackend::try_init_always_exclusive_async(64 * 1024 * 1024).await else {
        return;
    };
    let bbox = [0.0, 0.0, 8.0, 8.0];
    let band = |size: u32, base: f32| {
        GeoTiffBuilder::new(size, size)
            .bounds(bbox)
            .build_f32_fn(1, |_, x, y| base + (x + 2 * y) as f32)
    };
    let tiffs = [
        band(4, 40.0),
        band(4, 60.0),
        band(4, 80.0),
        band(8, 70.0), // The panchromatic band has its own, finer grid.
    ];
    for (method, format, gpu_path) in [
        (
            PansharpenMethod::Brovey,
            OutputFormat::RawF32,
            RenderPath::Gpu,
        ),
        (
            PansharpenMethod::Brovey,
            OutputFormat::RawRgba,
            RenderPath::Gpu,
        ),
        // The GPU has no HPM kernel, so the CPU renders this with a backend attached.
        (
            PansharpenMethod::Hpm,
            OutputFormat::RawF32,
            RenderPath::FusedCpu,
        ),
    ] {
        let style = RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 4, 0],
            band_count: 4,
            params: PansharpenParams {
                method,
                ..PansharpenParams::default()
            },
            ms_resample: ResampleMode::Nearest,
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let req =
            BboxRenderRequest::new(bbox, 8, 8, &style, format).resample(ResampleMode::Nearest);
        let [(g, g_path), (c, c_path)] = render_both(&gpu, &tiffs, &req).await;
        assert_eq!(
            (g_path, c_path),
            (gpu_path, RenderPath::FusedCpu),
            "{method:?} {format:?}"
        );
        if format == OutputFormat::RawF32 {
            assert_eq!((g.len(), c.len()), (3 * 8 * 8 * 4, 3 * 8 * 8 * 4));
            for (g, c) in decode_f32_le(&g).iter().zip(decode_f32_le(&c)) {
                assert!((g - c).abs() < 1e-3, "{method:?}: {g} vs {c}");
            }
        } else {
            assert_eq!((g.len(), c.len()), (8 * 8 * 4, 8 * 8 * 4));
            assert!(g.iter().zip(&c).all(|(g, c)| g.abs_diff(*c) <= 1));
        }
    }
}

#[tokio::test]
async fn flat_dem_has_no_aspect_under_bilinear_3160() {
    let Some(gpu) = GpuBackend::try_init_always_exclusive_async(64 * 1024 * 1024).await else {
        return;
    };
    let crs = CrsModel::from_epsg(3857).unwrap();
    let bbox = [0.0, 0.0, 30.0, 30.0];
    let elevation = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };
    let aspect = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Aspect,
        rescale: (0.0, 360.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };
    // The reported size, sizes that cover more tap weights, and two that widen the kernel.
    let sizes = [(3u32, 4u32), (3, 7), (3, 37), (10, 7), (17, 6)];
    // A hole leaves the pixels around it with a subset of equal taps.
    for hole in [false, true] {
        for (source, size) in sizes {
            let tiff = GeoTiffBuilder::new(source, source)
                .bounds(bbox)
                .epsg(3857)
                .nodata(hole.then_some(0.0))
                .build_typed_f64_fn(SampleType::Uint8, 1, |_, x, y| {
                    if hole && (x, y) == (source / 2, source / 2) {
                        0.0
                    } else {
                        127.0
                    }
                });
            for (style, want) in [(&elevation, Some(127.0f32)), (&aspect, None)] {
                let req = BboxRenderRequest {
                    dst_crs: &crs,
                    return_mask: true,
                    ..BboxRenderRequest::new(bbox, size, size, style, OutputFormat::RawF32)
                };
                let [(g, g_path), (c, _)] =
                    render_both(&gpu, std::slice::from_ref(&tiff), &req).await;
                // Widened bbox kernels stay on the CPU (see the direct GPU test below).
                let want_path = if source <= size {
                    RenderPath::Gpu
                } else {
                    RenderPath::FusedCpu
                };
                assert_eq!(g_path, want_path, "{source} to {size}");
                let (g, c) = (decode_f32_le(&g), decode_f32_le(&c));
                let npix = (size * size) as usize;
                assert_eq!((g.len(), c.len()), (npix, npix));
                for (i, (&g, &c)) in g.iter().zip(&c).enumerate() {
                    let label = format!("hole={hole} {source} to {size} want={want:?} at {i}");
                    assert_eq!(g.is_nan(), c.is_nan(), "{label}: {g} vs {c}");
                    assert!(g.is_nan() || Some(g) == want, "GPU {label}: {g}");
                    assert!(c.is_nan() || Some(c) == want, "CPU {label}: {c}");
                }
                assert!(want.is_none() || g.iter().any(|v| v.is_finite()));
                assert!(want.is_none() || hole || g.iter().all(|v| v.is_finite()));
            }
        }
    }
}

/// The widened shaders keep equal taps exact too. DEM algorithms never widen on the GPU, so this
/// checks the samples themselves.
#[test]
fn widened_gpu_bilinear_of_equal_taps_is_exact_3160() {
    let Some(gpu) = GpuBackend::try_init_test(64 * 1024 * 1024) else {
        return;
    };
    let params = cogzilla_kernel::LuptonParams {
        minimum: [0.0; 3],
        stretch: 200.0,
        q: 8.0,
    };
    let resample = ResampleMode::Bilinear;
    for (source, size) in [(10u32, 7usize), (17, 6)] {
        let scale = source as f32 / size as f32;
        let coords: Vec<f32> = (0..size).map(|i| (i as f32 + 0.5) * scale - 0.5).collect();
        for hole in [false, true] {
            let band = f32_band(source, source, !hole, 127.0, 127.0, |x, y| {
                if hole && (x, y) == (source / 2, source / 2) {
                    f32::NAN
                } else {
                    127.0
                }
            });
            let blocks = [Some(&band)];
            let src = || BandSource::new(source, source, source, source, 0, 0, 1, 1, &blocks);
            let (one, three) = (src(), [src(), src(), src()]);
            let render = |bands: &GpuBboxBands<'_>, output: &GpuBboxOutput<'_>, planes: usize| {
                let bytes = gpu
                    .render_bbox(separable(&coords, &coords), bands, output)
                    .expect("the GPU renders widened kernels");
                let values = decode_f32_le(&bytes);
                assert_eq!(values.len(), planes * size * size);
                values
            };
            let label = format!("hole={hole} {source} to {size}");

            let elevation = render(&single_band(None, &one), &f32_out(resample), 1);
            let valid = elevation.iter().filter(|v| !v.is_nan()).count();
            assert!(valid > 0 && (hole || valid == elevation.len()), "{label}");
            assert!(
                elevation.iter().all(|&v| v.is_nan() || v == 127.0),
                "{label}: {elevation:?}"
            );

            // Equal inputs stretch to equal outputs, bit for bit.
            let rgb = GpuBboxBands::Rgb {
                cache_key: None,
                srcs: &three,
            };
            let lupton = GpuBboxOutput::LuptonF32 {
                params: &params,
                resample,
            };
            let rgb = render(&rgb, &lupton, 3);
            let mut finite = rgb.iter().filter(|v| !v.is_nan());
            let first = finite.next().expect("some pixels are valid");
            assert!(finite.all(|v| v == first), "{label}: {rgb:?}");
        }
    }
}

#[tokio::test]
async fn lee_result_ignores_pixels_outside_its_window_3160() {
    let Some(gpu) = GpuBackend::try_init_always_exclusive_async(64 * 1024 * 1024).await else {
        return;
    };
    let bbox = [0.0, 0.0, 4.0, 3.0];
    let style = RenderStyle::Speckle {
        bands_1based: vec![1],
        algorithm: SpeckleAlgorithm::Lee {
            window: 3,
            looks: 2.0,
            to_db: false,
        },
        post: None,
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
        colormap: ColormapName::Grayscale,
    };
    let req = BboxRenderRequest::new(bbox, 4, 3, &style, OutputFormat::RawF32)
        .resample(ResampleMode::Nearest);
    // The reported zero-mean window, then a nearly constant one far from zero.
    let zero_mean = |outside| {
        [
            [1.0, 1.0, 1.0, outside],
            [1.0, -8.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
        ]
    };
    let far = |outside| {
        [
            [1e7, 1e7, 1e7, outside],
            [1e7, 1e7 + 1.0, 1e7, 1e7],
            [1e7; 4],
        ]
    };
    for (kind, rows, want) in [
        (SampleType::Int16, zero_mean(8.0), 0.0f32),
        (SampleType::Int16, zero_mean(0.0), 0.0),
        (SampleType::Float32, far(1e7), 1e7),
        (SampleType::Float32, far(0.0), 1e7),
    ] {
        let tiff = GeoTiffBuilder::new(4, 3)
            .bounds(bbox)
            .build_typed_f64_fn(kind, 1, |_, x, y| rows[y as usize][x as usize]);
        let [(g, g_path), (c, c_path)] = render_both(&gpu, std::slice::from_ref(&tiff), &req).await;
        assert_eq!((g_path, c_path), (RenderPath::Gpu, RenderPath::FusedCpu));
        assert_eq!((g.len(), c.len()), (4 * 3 * 4, 4 * 3 * 4));
        assert_eq!(decode_f32_le(&g)[5], want, "GPU {rows:?}");
        assert_eq!(decode_f32_le(&c)[5], want, "CPU {rows:?}");
    }
}
