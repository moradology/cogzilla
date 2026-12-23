//! Rotated and south-up grids checked against GDAL 3.13.4 (#3337).

use std::sync::Arc;

use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{Affine2D, SampleType};
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

use super::{BboxRenderRequest, render_bbox_style_with_ortho_and_affine};
use crate::cog::TilerContext;
use crate::plan::{RenderStyle, Target};
use crate::test_support::{bytes_to_f32s, bytes_to_f64s};
use crate::{CogReader, DatasetReader, GeoBox, ReadOpts};

const KERNELS: [ResampleMode; 4] = [
    ResampleMode::Bilinear,
    ResampleMode::Cubic,
    ResampleMode::CubicSpline,
    ResampleMode::Lanczos,
];
const INTEGERS: [SampleType; 4] = [
    SampleType::Uint8,
    SampleType::Uint16,
    SampleType::Int16,
    SampleType::Int32,
];

fn utm() -> CrsModel {
    CrsModel::from_epsg(32631).unwrap()
}

/// `kx` by `ky` unit pixels turned `deg` degrees counterclockwise from north-up.
fn rotated(deg: f64, kx: f64, ky: f64, (c, f): (f64, f64)) -> Affine2D {
    let (sin, cos) = deg.to_radians().sin_cos();
    Affine2D {
        a: cos * kx,
        b: sin * ky,
        c,
        d: sin * kx,
        e: -cos * ky,
        f,
    }
}

/// A `w` by `h` grid of `aff` pixels, moved so its middle lands on `center`.
fn centered(aff: Affine2D, (w, h): (u32, u32), center: (f64, f64)) -> GeoBox {
    let (x, y) = Affine2D {
        c: 0.,
        f: 0.,
        ..aff
    }
    .forward(f64::from(w) / 2., f64::from(h) / 2.);
    let affine = Affine2D {
        c: center.0 - x,
        f: center.1 - y,
        ..aff
    };
    GeoBox::new(utm(), affine, w, h).unwrap()
}

/// Pseudo-random pixels, so a wrong kernel width shows up in every output.
fn noise(x: u32, y: u32) -> f64 {
    f64::from((x * 37 + y * 61 + x * y * 7) % 251)
}

type Source = (Arc<TilerContext<MemoryByteStore>>, Arc<OpenedCog>);

async fn open(
    kind: SampleType,
    size: (u32, u32),
    aff: Affine2D,
    pixel: impl Fn(u32, u32) -> f64,
) -> Source {
    open_bands(kind, size, aff, 1, 16, |_, x, y| pixel(x, y)).await
}

async fn open_bands(
    kind: SampleType,
    (w, h): (u32, u32),
    aff: Affine2D,
    bands: usize,
    tile_size: u32,
    pixel: impl Fn(usize, u32, u32) -> f64,
) -> Source {
    let tiff = GeoTiffBuilder::new(w, h)
        .epsg(32631)
        .options(GeoTiffWriteOptions {
            tile_size: Some(tile_size),
            ..Default::default()
        })
        .build_typed_f64_fn(kind, bands, pixel);
    let (ctx, cog) = crate::test_support::open_mem_cog("mem://oriented.tif", tiff).await;
    let mut index = (*cog.index).clone();
    let ifd = &mut Arc::make_mut(&mut index.ifds)[0];
    ifd.pixel_to_crs = aff;
    ifd.crs_to_pixel = aff.invert().unwrap();
    let cog = OpenedCog::from_index(3337, cog.uri.clone(), index);
    (Arc::new(ctx), Arc::new(cog))
}

async fn read(src: &Source, grid: &GeoBox, resample: ResampleMode) -> Vec<f32> {
    let opts = ReadOpts {
        resample,
        ..ReadOpts::default()
    };
    let reader = CogReader::from_opened(Arc::clone(&src.0), Arc::clone(&src.1));
    let buf = reader.read(grid, &opts).await.unwrap();
    buf.band_f32_slice(0).unwrap().to_vec()
}

/// The same north-up read through the `f32` sampler and the exact `f64` sampler.
async fn read_f32_and_exact(
    src: &Source,
    bbox: [f64; 4],
    (w, h): (u32, u32),
    resample: ResampleMode,
) -> (Vec<f32>, Vec<f64>) {
    read_f32_and_exact_in(src, &utm(), bbox, (w, h), resample).await
}

async fn read_f32_and_exact_in(
    src: &Source,
    crs: &CrsModel,
    bbox: [f64; 4],
    (w, h): (u32, u32),
    resample: ResampleMode,
) -> (Vec<f32>, Vec<f64>) {
    let style = RenderStyle::MultiBand {
        bands_1based: vec![1],
    };
    let req = BboxRenderRequest {
        dst_crs: crs,
        ..BboxRenderRequest::new(bbox, w, h, &style, OutputFormat::RawF32)
    }
    .resample(resample);
    let cogs = std::slice::from_ref(&src.1);
    let (narrow, _) = render_bbox_style_with_ortho_and_affine(&src.0, cogs, &req, None)
        .await
        .unwrap();
    let exact = crate::exact_f64::render_exact_f64_array_with_ortho(
        &src.0,
        &src.1,
        &crate::exact_f64::ExactF64RenderRequest {
            bbox,
            dst_crs: crs,
            native_preview: false,
            width: w,
            height: h,
            poly_mask: None,
            bands_1based: &[1],
            resample,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Float64,
            return_mask: false,
            as_raw_f64: true,
            allow_empty: false,
            ortho: &crate::bbox::core::NO_ORTHO,
        },
    )
    .await
    .unwrap();
    (bytes_to_f32s(&narrow), bytes_to_f64s(&exact))
}

/// `style` averaged over `bbox`, as `format` bytes, by the shared renderer or slot by slot.
async fn average(
    src: &Source,
    bbox: [f64; 4],
    (w, h): (u32, u32),
    style: &RenderStyle,
    format: OutputFormat,
    unscale: bool,
    slots: bool,
) -> Vec<u8> {
    let crs = utm();
    let req = BboxRenderRequest::new(bbox, w, h, style, format)
        .dst_crs(&crs)
        .resample(ResampleMode::Average)
        .unscale(unscale);
    if slots {
        let cogs = vec![Arc::clone(&src.1); 3];
        super::mixed_grid::render_mixed_grid_bbox_with_ortho(&src.0, &cogs, &req, Some(&[1, 2, 3]))
            .await
            .unwrap()
            .to_vec()
    } else {
        let cogs = std::slice::from_ref(&src.1);
        let (bytes, _) = render_bbox_style_with_ortho_and_affine(&src.0, cogs, &req, None)
            .await
            .unwrap();
        bytes.to_vec()
    }
}

#[track_caller]
fn assert_close(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}");
    let near = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 2e-3);
    assert!(near, "{label}\n got {got:?}\nwant {want:?}");
}

#[tokio::test]
async fn rotated_3x3_preview_matches_gdal() {
    let src = open(
        SampleType::Float32,
        (3, 3),
        rotated(30., 1., 1., (1000., 5000.)),
        |x, y| {
            if (x, y) == (1, 1) { 49. } else { 0. }
        },
    )
    .await;
    let reader = CogReader::from_opened(Arc::clone(&src.0), Arc::clone(&src.1));
    let grid = Target::preview(1).geobox(|| Ok(reader.info())).unwrap();
    let mut got = Vec::new();
    for mode in KERNELS {
        got.extend(read(&src, &grid, mode).await);
    }
    assert_close(&got, &[9., 7.5028, 6.6122, 7.135], "3x3 -> 1x1");
}

#[tokio::test]
async fn rotated_multi_tile_preview_matches_gdal() {
    let src = open(
        SampleType::Float32,
        (24, 20),
        rotated(30., 1., 1., (1000., 5000.)),
        noise,
    )
    .await;
    let reader = CogReader::from_opened(Arc::clone(&src.0), Arc::clone(&src.1));
    let grid = Target::preview(6).geobox(|| Ok(reader.info())).unwrap();
    assert_eq!((grid.width, grid.height), (6, 5));
    for (mode, want) in KERNELS.into_iter().zip([
        [
            124.7793, 124.3114, 125.5759, 129.3616, 127.2645, 130.7985, 117.8783, 117.8574,
            123.2656, 130.3896, 127.9541, 130.9096, 126.9007, 135.4355, 127.5889, 126.6055,
            132.9756, 125.5078, 124.9978, 118.4521, 124.3135, 120.8604, 121.8193, 124.5882,
            127.8214, 125.1295, 122.6685, 116.5658, 121.9487, 123.1786,
        ],
        [
            125.2443, 125.1638, 124.5828, 130.4882, 126.8979, 130.7814, 117.3258, 114.308,
            123.5104, 131.0945, 127.131, 133.0977, 125.4393, 139.3217, 127.9619, 125.5204,
            135.9935, 123.466, 125.5524, 116.789, 125.4852, 120.0733, 120.0933, 124.7881, 128.908,
            125.1048, 121.5483, 115.2894, 123.3153, 124.3487,
        ],
        [
            122.5864, 123.131, 125.1207, 128.5649, 128.2158, 129.4452, 120.461, 120.2425, 125.0499,
            128.5324, 129.6033, 131.5031, 124.9836, 129.8683, 128.2444, 126.0899, 129.9483,
            125.3224, 125.7481, 123.0792, 123.9914, 121.5714, 122.9854, 124.5134, 127.4385,
            122.9564, 120.5038, 118.5257, 121.5254, 124.2726,
        ],
        [
            125.9858, 125.4714, 123.904, 130.4736, 126.8698, 131.1721, 117.7309, 111.8017,
            124.8587, 130.5658, 127.2903, 135.239, 122.1031, 141.5077, 130.1636, 123.0015,
            137.5539, 120.8605, 126.5261, 116.4885, 125.7605, 120.3098, 119.686, 125.7034, 130.487,
            123.6823, 120.0426, 116.1515, 123.1516, 125.9212,
        ],
    ]) {
        assert_close(&read(&src, &grid, mode).await, &want, &format!("{mode}"));
    }
}

#[tokio::test]
async fn rotated_warp_kernel_scale_matches_gdal() {
    let north_up = rotated(0., 1., 1., (1000., 5000.));
    let src = open(SampleType::Float32, (30, 30), north_up, noise).await;
    // Off-center by 0.3 and 0.2: GDAL 3.13.4 misweighs a Lanczos tap at distance zero.
    // GDAL measures each axis up to ~19 degrees, then widens both by the root of the pixel's area.
    for (deg, kx, ky, want) in [
        (
            30.,
            3.,
            3.,
            [
                [127.8779, 121.3749, 124.5494, 115.2343, 119.3942, 119.5393],
                [130.8113, 121.2473, 124.9889, 113.2371, 118.3164, 122.1003],
                [125.0547, 120.7703, 124.4967, 117.3043, 118.9871, 123.4654],
                [133.9325, 119.634, 122.4927, 112.8215, 116.3954, 123.7996],
            ],
        ),
        (
            30.,
            4.,
            2.,
            [
                [132.0752, 121.9058, 124.4475, 122.089, 117.4264, 122.2152],
                [135.7008, 121.2726, 122.1329, 122.6334, 116.5238, 118.2226],
                [126.5456, 119.9215, 124.5562, 121.4249, 118.3566, 122.0558],
                [139.5342, 118.2921, 120.6568, 122.6899, 114.8103, 118.4209],
            ],
        ),
        (
            10.,
            4.,
            2.,
            [
                [133.0676, 125.052, 116.7611, 120.4827, 113.9624, 126.1707],
                [136.1865, 126.0537, 112.5823, 119.2839, 111.8925, 128.2718],
                [125.3534, 121.6681, 117.9982, 120.5032, 119.3827, 126.2204],
                [139.3713, 124.8541, 109.0046, 117.9362, 110.2429, 130.0652],
            ],
        ),
        (
            90.,
            4.,
            2.,
            [
                [113.4793, 120.522, 125.9843, 113.676, 115.5164, 130.59],
                [112.8251, 119.1591, 125.988, 113.6183, 114.2542, 132.9077],
                [113.9281, 119.2573, 125.7035, 116.0753, 118.812, 129.0184],
                [110.8412, 116.4565, 127.1546, 115.9897, 113.6661, 133.8898],
            ],
        ),
    ] {
        let grid = centered(rotated(deg, kx, ky, (0., 0.)), (3, 2), (1015.3, 4985.2));
        for (mode, want) in KERNELS.into_iter().zip(want) {
            let label = format!("{deg} degrees, {kx}x{ky} {mode}");
            assert_close(&read(&src, &grid, mode).await, &want, &label);
        }
    }
}

#[tokio::test]
async fn rotated_source_kernel_scale_matches_gdal_in_f32_and_f64() {
    let aff = rotated(30., 1., 1., (1000., 5000.));
    let src = open(SampleType::Float32, (30, 30), aff, noise).await;
    let (cx, cy) = aff.forward(15., 15.);
    let (cx, cy) = (cx + 0.3, cy + 0.2);
    for (kx, ky, want) in [
        (
            3.,
            3.,
            [
                [120.3174, 117.5375, 127.5198, 128.149, 113.0671, 121.8497],
                [119.2179, 115.123, 128.2358, 130.6176, 110.8253, 123.0862],
                [122.4478, 119.7079, 125.2542, 124.9727, 116.9757, 121.0521],
                [121.975, 113.9534, 129.2748, 133.0554, 109.4821, 126.2197],
            ],
        ),
        (
            4.,
            2.,
            [
                [117.8164, 116.8651, 134.2822, 129.6544, 114.0618, 125.7226],
                [116.6596, 114.7867, 137.7592, 130.9867, 112.1639, 127.9812],
                [121.8474, 118.835, 129.0778, 125.7947, 117.0626, 124.4024],
                [117.981, 113.2737, 138.5377, 131.1241, 110.3415, 130.8981],
            ],
        ),
    ] {
        let bbox = [cx - 1.5 * kx, cy - ky, cx + 1.5 * kx, cy + ky];
        for (mode, want) in KERNELS.into_iter().zip(want) {
            let (narrow, exact) = read_f32_and_exact(&src, bbox, (3, 2), mode).await;
            let exact: Vec<_> = exact.iter().map(|&v| v as f32).collect();
            assert_close(&narrow, &want, &format!("f32 {kx}x{ky} {mode}"));
            assert_close(&exact, &want, &format!("f64 {kx}x{ky} {mode}"));
        }
    }
}

#[tokio::test]
async fn integer_average_rounds_on_every_orientation() {
    let cells = |x: u32, y: u32| f64::from(1 + u8::from((x, y) == (1, 1)));
    let north = rotated(0., 1., 1., (1000., 5000.));
    let south = Affine2D {
        e: 1.,
        f: 4998.,
        ..north
    };
    let bbox = [1000., 4998., 1002., 5000.];
    let south_grid = GeoBox::new(
        utm(),
        Affine2D {
            a: 2.,
            e: 2.,
            ..south
        },
        1,
        1,
    )
    .unwrap();
    for (kind, want) in INTEGERS
        .map(|kind| (kind, 1.))
        .into_iter()
        .chain([(SampleType::Float32, 1.25), (SampleType::Float64, 1.25)])
    {
        let up = open(kind, (2, 2), north, cells).await;
        let down = open(kind, (2, 2), south, |x, y| cells(x, 1 - y)).await;
        for (label, src) in [("north-up", &up), ("south-up", &down)] {
            let (narrow, exact) =
                read_f32_and_exact(src, bbox, (1, 1), ResampleMode::Average).await;
            assert_eq!(narrow, [want], "f32 {kind:?} {label}");
            // Integers land exactly on `want`. A float mean keeps its rounding noise.
            let tolerance = if want == 1. { 0. } else { 1e-9 };
            assert!(
                (exact[0] - f64::from(want)).abs() <= tolerance,
                "f64 {kind:?} {label} {exact:?}"
            );
            let flipped = read(src, &south_grid, ResampleMode::Average).await;
            assert_eq!(flipped, [want], "{kind:?} {label} onto south-up");
        }
    }
}

#[tokio::test]
async fn integer_average_of_fractional_footprints_matches_gdal() {
    let pixel = |x: u32, y: u32| noise(x, y) % 7.;
    let north = rotated(0., 1., 1., (1000., 5000.));
    let south = Affine2D {
        e: 1.,
        f: 4993.,
        ..north
    };
    for kind in INTEGERS {
        let up = open(kind, (5, 7), north, pixel).await;
        let down = open(kind, (5, 7), south, |x, y| pixel(x, 6 - y)).await;
        for (label, src) in [("north-up", &up), ("south-up", &down)] {
            for (bbox, size, want) in [
                (
                    [1000., 4993., 1005., 5000.],
                    (2, 3),
                    &[2_f32, 4., 3., 3., 3., 3.][..],
                ),
                // 4.5 and 3.75 inside the raster, not only on its full extent.
                ([1001., 4995., 1005., 4999.], (2, 2), &[2., 5., 4., 3.]),
            ] {
                let (narrow, exact) =
                    read_f32_and_exact(src, bbox, size, ResampleMode::Average).await;
                assert_eq!(narrow, want, "f32 {kind:?} {label}");
                let exact: Vec<_> = exact.iter().map(|&v| v as f32).collect();
                assert_eq!(exact, want, "f64 {kind:?} {label}");
            }
        }
    }
}

#[tokio::test]
async fn south_up_fractional_tie_rounds_like_north_up() {
    // Rows 2 and 3 weigh 1/3 and 1: (1/3 + 3) / (4/3) = 2.5, but thirds are inexact.
    let rows = [1., 1., 1., 3.];
    let south = Affine2D {
        e: 1.,
        f: 4996.,
        ..rotated(0., 1., 1., (1000., 0.))
    };
    let src = open(SampleType::Uint8, (1, 4), south, |_, y| {
        rows[3 - y as usize]
    })
    .await;
    let bbox = [1000., 4996., 1001., 5000.];
    let (narrow, exact) = read_f32_and_exact(&src, bbox, (1, 3), ResampleMode::Average).await;
    assert_eq!(narrow, [1., 1., 3.]);
    assert_eq!(exact, [1., 1., 3.]);
}

#[tokio::test]
async fn rotated_integer_average_is_the_rounded_float_average() {
    let aff = rotated(30., 1., 1., (1000., 5000.));
    let (cx, cy) = aff.forward(15., 15.);
    let bbox = [cx - 6., cy - 4., cx + 6., cy + 4.];
    let float = open(SampleType::Float32, (30, 30), aff, noise).await;
    let (mean, mean_exact) = read_f32_and_exact(&float, bbox, (4, 3), ResampleMode::Average).await;
    assert!(mean.iter().all(|v| v.fract() != 0.), "{mean:?}");
    for kind in INTEGERS {
        let src = open(kind, (30, 30), aff, noise).await;
        let (narrow, exact) = read_f32_and_exact(&src, bbox, (4, 3), ResampleMode::Average).await;
        assert_eq!(
            narrow,
            mean.iter().map(|v| v.round()).collect::<Vec<_>>(),
            "{kind:?}"
        );
        let rounded: Vec<_> = mean_exact.iter().map(|v| v.round()).collect();
        assert_eq!(exact, rounded, "{kind:?}");
    }
}

/// Every style that computes on its samples.
#[cfg(feature = "expr-vm")]
fn derived_styles() -> Vec<(&'static str, RenderStyle)> {
    use crate::ExprProgram;
    use cogzilla_kernel::{
        ColormapName, DemAlgorithm, LuptonParams, SpeckleAlgorithm, SpectralExpr,
    };
    let expr = |s: &str| ExprProgram::compile(s).unwrap();
    let rescale = (0., 255.);
    let colormap = ColormapName::Grayscale;
    let slope = DemAlgorithm::Slope { z_factor: 1. };
    let terrain = DemAlgorithm::Terrarium {
        nodata_height: None,
    };
    let dem = |math| RenderStyle::Dem {
        band_1based: 1,
        algorithm: slope,
        rescale,
        colormap,
        math,
    };
    let encoded = |math| RenderStyle::Terrain {
        band_1based: 1,
        algorithm: terrain,
        math,
    };
    vec![
        (
            "ExprVm",
            RenderStyle::ExprVm {
                prog: expr("b1"),
                rescale,
                colormap,
            },
        ),
        (
            "ExprRgb",
            RenderStyle::ExprRgb {
                progs: [expr("b1"), expr("b2"), expr("b3")],
                rescale_min: [0.; 3],
                rescale_max: [255.; 3],
            },
        ),
        (
            "ExprMulti",
            RenderStyle::ExprMulti {
                progs: vec![expr("b1+b2"), expr("b3")],
            },
        ),
        ("Dem", dem(None)),
        ("Dem math", dem(Some(expr("b1+b2")))),
        ("Terrain", encoded(None)),
        ("Terrain math", encoded(Some(expr("b1+b2")))),
        (
            "Spectral",
            RenderStyle::Spectral {
                expr: SpectralExpr::NormalizedDiff,
                bands_1based: [1, 2, 0, 0],
                rescale: (-1., 1.),
                colormap,
            },
        ),
        (
            "SarRgb",
            RenderStyle::SarRgb {
                bands_1based: [1, 2],
                rescale_min: [0.; 3],
                rescale_max: [30.; 3],
            },
        ),
        (
            "LuptonRgb",
            RenderStyle::LuptonRgb {
                bands_1based: [1, 2, 3],
                params: LuptonParams::default(),
            },
        ),
        (
            "Speckle",
            RenderStyle::Speckle {
                bands_1based: vec![1],
                algorithm: SpeckleAlgorithm::Lee {
                    window: 3,
                    looks: 1.,
                    to_db: false,
                },
                post: None,
                rescale_min: [0.; 3],
                rescale_max: [255.; 3],
                colormap,
            },
        ),
    ]
}

/// A float raster never rounds, so computing on an integer one must give the same values.
#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn computed_styles_keep_fractional_integer_averages() {
    let north = rotated(0., 1., 1., (1000., 5000.));
    let south = Affine2D {
        e: 1.,
        f: 4988.,
        ..north
    };
    let pixel = |b: usize, x: u32, y: u32| 1. + noise(x + 5 * b as u32, y);
    let bbox = [1000., 4988., 1012., 5000.];
    let raw = RenderStyle::MultiBand {
        bands_1based: vec![1, 2, 3],
    };
    for (label, aff) in [("north-up", north), ("south-up", south)] {
        for (integer, float, format) in [
            (
                SampleType::Uint16,
                SampleType::Float32,
                OutputFormat::RawF32,
            ),
            (SampleType::Int32, SampleType::Float64, OutputFormat::RawF64),
        ] {
            let integer = open_bands(integer, (12, 12), aff, 3, 16, pixel).await;
            let float = open_bands(float, (12, 12), aff, 3, 16, pixel).await;
            for slots in [false, true] {
                let got = average(&integer, bbox, (5, 5), &raw, format, false, slots).await;
                let mean = average(&float, bbox, (5, 5), &raw, format, false, slots).await;
                assert_ne!(got, mean, "raw bands round: {label} slots={slots}");
                for (name, style) in derived_styles() {
                    let got = average(&integer, bbox, (5, 5), &style, format, false, slots).await;
                    let want = average(&float, bbox, (5, 5), &style, format, false, slots).await;
                    let label = format!("{name} {label} {format:?} slots={slots}");
                    if format == OutputFormat::RawF32 {
                        assert_eq!(got, want, "{label}");
                    } else {
                        // Integer means use exact weights, float means carry rounding noise.
                        let (got, want) = (bytes_to_f64s(&got), bytes_to_f64s(&want));
                        let near =
                            |(g, w): (&f64, &f64)| (g - w).abs() < 1e-9 || g.is_nan() && w.is_nan();
                        assert_eq!(got.len(), want.len(), "{label}");
                        assert!(got.iter().zip(&want).all(near), "{label} {got:?} {want:?}");
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn unscaled_integer_average_keeps_its_fraction() {
    let north = rotated(0., 1., 1., (1000., 5000.));
    let south = Affine2D {
        e: 1.,
        f: 4998.,
        ..north
    };
    let bbox = [1000., 4998., 1002., 5000.];
    let style = RenderStyle::MultiBand {
        bands_1based: vec![1],
    };
    // No scale or offset is stored, so unscaling is the identity.
    for (kind, aff) in INTEGERS.into_iter().flat_map(|k| [(k, north), (k, south)]) {
        let src = open_bands(kind, (2, 2), aff, 3, 16, |_, x, y| {
            f64::from(1 + u8::from((x, y) == (1, 1)))
        })
        .await;
        for (unscale, want) in [(false, 1.), (true, 1.25)] {
            for slots in [false, true] {
                let label = format!("{kind:?} e={} unscale={unscale} slots={slots}", aff.e);
                let f32s = OutputFormat::RawF32;
                let got = average(&src, bbox, (1, 1), &style, f32s, unscale, slots).await;
                assert_eq!(bytes_to_f32s(&got), [want as f32], "f32 {label}");
                let f64s = OutputFormat::RawF64;
                let got = average(&src, bbox, (1, 1), &style, f64s, unscale, slots).await;
                let got = bytes_to_f64s(&got);
                assert!((got[0] - want).abs() < 1e-9, "f64 {label} {got:?}");
            }
        }
    }
}

#[tokio::test]
async fn near_tie_is_not_rounded_as_a_tie() {
    // 5100 of 10201 pixels are one larger in magnitude: a mean of 1000.499951.
    let north = rotated(0., 1., 1., (1000., 5000.));
    let south = Affine2D {
        e: 1.,
        f: 4899.,
        ..north
    };
    let turned = rotated(90., 1., 1., (1000., 4899.));
    let bbox = [1000., 4899., 1101., 5000.];
    for (kind, sign) in [
        (SampleType::Uint16, 1.),
        (SampleType::Int16, -1.),
        (SampleType::Int32, 1.),
        (SampleType::Int32, -1.),
    ] {
        for (label, aff) in [("north", north), ("south", south), ("turned", turned)] {
            let src = open(kind, (101, 101), aff, |x, y| {
                sign * (1000. + f64::from(u8::from(y * 101 + x < 5100)))
            })
            .await;
            let (narrow, exact) =
                read_f32_and_exact(&src, bbox, (1, 1), ResampleMode::Average).await;
            assert_eq!(narrow, [sign as f32 * 1000.], "f32 {kind:?} {label}");
            assert_eq!(exact, [sign * 1000.], "f64 {kind:?} {label}");
        }
    }
}

#[tokio::test]
async fn thirds_tie_survives_offsets_and_large_coordinates() {
    // (1/3 + 3) / (4/3) = 2.5 in rows 5 to 8, at a UTM origin and decimal pixel size.
    let rows = [9., 9., 9., 9., 9., 1., 1., 1., 3., 9., 9., 9.];
    let res = 0.1;
    let (left, top) = (499_980.3, 5_300_040.7);
    let north = rotated(0., res, res, (left, top));
    let south = Affine2D {
        e: res,
        f: top - 12. * res,
        ..north
    };
    let bbox = [
        left + 2. * res,
        top - 9. * res,
        left + 3. * res,
        top - 5. * res,
    ];
    for kind in INTEGERS {
        let up = open(kind, (5, 12), north, |_, y| rows[y as usize]).await;
        let down = open(kind, (5, 12), south, |_, y| rows[11 - y as usize]).await;
        for (label, src) in [("north-up", &up), ("south-up", &down)] {
            let (narrow, exact) =
                read_f32_and_exact(src, bbox, (1, 3), ResampleMode::Average).await;
            assert_eq!(narrow, [1., 1., 3.], "f32 {kind:?} {label}");
            assert_eq!(exact, [1., 1., 3.], "f64 {kind:?} {label}");
        }
    }
}

#[tokio::test]
async fn rotated_interior_window_reads_its_halo_across_tiles() {
    // Every output center lies in source tile (1, 1) of 16-pixel tiles, near its corner, so
    // only the widened kernels reach its neighbours. A single 64-pixel tile has no seams.
    let aff = rotated(30., 1., 1., (1000., 5000.));
    let tiled = open_bands(SampleType::Float32, (64, 64), aff, 1, 16, |_, x, y| {
        noise(x, y)
    })
    .await;
    let whole = open_bands(SampleType::Float32, (64, 64), aff, 1, 64, |_, x, y| {
        noise(x, y)
    })
    .await;
    let center = aff.forward(19.3, 19.2);
    let (w, h, k) = (2, 2, 4.);
    let turned = centered(rotated(10., k, k, (0., 0.)), (w, h), center);
    let bbox = [center.0 - k, center.1 - k, center.0 + k, center.1 + k];
    let inverse = aff.invert().unwrap();
    let mut crossings = 0;
    for (px, py) in [(0.5, 0.5), (1.5, 0.5), (0.5, 1.5), (1.5, 1.5)] {
        for (x, y) in [
            turned.affine.forward(px, py),
            (bbox[0] + px * k, bbox[3] - py * k),
        ] {
            let (u, v) = inverse.forward(x, y);
            assert!((16. ..32.).contains(&u) && (16. ..32.).contains(&v));
            // Bilinear, the narrowest kernel, reaches `k` pixels.
            crossings += u32::from(u - k < 16. || v - k < 16.);
        }
    }
    assert!(crossings >= 6, "{crossings}");
    for mode in KERNELS {
        let want = read(&whole, &turned, mode).await;
        assert!(want.iter().all(|v| v.is_finite()), "{mode} {want:?}");
        // Summing tile by tile may differ in the last bit.
        assert_close(
            &read(&tiled, &turned, mode).await,
            &want,
            &format!("{mode}"),
        );
        let want = read_f32_and_exact(&whole, bbox, (w, h), mode).await;
        assert!(want.0.iter().all(|v| v.is_finite()), "{mode} {want:?}");
        let got = read_f32_and_exact(&tiled, bbox, (w, h), mode).await;
        assert_close(&got.0, &want.0, &format!("f32 north-up window {mode}"));
        let near = got.1.iter().zip(&want.1).all(|(g, w)| (g - w).abs() < 1e-9);
        assert!(near, "f64 north-up window {mode} {got:?} {want:?}");
    }
}

#[tokio::test]
async fn average_window_far_larger_than_the_raster_visits_only_its_pixels() {
    let south = Affine2D {
        e: 1.,
        f: 4998.,
        ..rotated(0., 1., 1., (1000., 0.))
    };
    // A mean of 1.5, with the raster off-center in 4e12 source pixels.
    let src = open(SampleType::Uint8, (2, 2), south, |x, _| f64::from(1 + x)).await;
    let bbox = [-499_000., -995_002., 1_501_000., 1_004_998.];
    let (narrow, exact) = read_f32_and_exact(&src, bbox, (1, 1), ResampleMode::Average).await;
    assert_eq!(narrow, [2.]);
    assert_eq!(exact, [2.]);
    // Partly outside on two sides: the first output misses the raster.
    let bbox = [998., 4999., 1002., 5003.];
    let (narrow, exact) = read_f32_and_exact(&src, bbox, (2, 1), ResampleMode::Average).await;
    assert!(narrow[0].is_nan() && exact[0].is_nan());
    assert_eq!((narrow[1], exact[1]), (2., 2.));
}

/// One row of pixels averaged from column `lo` to `hi`, in both samplers and every orientation:
/// north-up, south-up, and stored as a column turned a quarter either way.
async fn average_row(
    kind: SampleType,
    row: &[f64],
    (left, top): (f64, f64),
    (lo, hi): (f64, f64),
    want: f64,
) {
    let n = row.len() as u32;
    let north = rotated(0., 1., 1., (left, top));
    let south = Affine2D {
        e: 1.,
        f: top - 1.,
        ..north
    };
    let turned = Affine2D {
        a: 0.,
        b: 1.,
        d: 1.,
        e: 0.,
        f: top - 1.,
        ..north
    };
    let reversed = Affine2D {
        b: -1.,
        c: left + f64::from(n),
        ..turned
    };
    let bbox = [left + lo, top - 1., left + hi, top];
    for (label, size, aff) in [
        ("north-up", (n, 1), north),
        ("south-up", (n, 1), south),
        ("turned", (1, n), turned),
        ("turned back", (1, n), reversed),
    ] {
        let src = open(kind, size, aff, |x, y| {
            let i = x + y;
            row[if label == "turned back" { n - 1 - i } else { i } as usize]
        })
        .await;
        let label = format!("{kind:?} {row:?} {lo}..{hi} {label} at {left}");
        let (narrow, exact) = read_f32_and_exact(&src, bbox, (1, 1), ResampleMode::Average).await;
        assert_eq!(narrow, [want as f32], "f32 {label}");
        assert_eq!(exact, [want], "f64 {label}");
    }
}

#[tokio::test]
async fn fractional_window_ties_round_away_from_zero() {
    const UTM: (f64, f64) = (500_000., 5_000_000.);
    for (row, origin, edges) in [
        // (0.9 * 0 + 1 * 3 + 0.3 * 1) / 2.2 = 1.5. Not binary fractions, so only near zero.
        (&[0., 3., 1.][..], (0., 1.), (0.1, 2.3)),
        (&[0., 3.], (0., 1.), (0.25, 1.75)),
        (&[0., 3.], UTM, (0.25, 1.75)),
        (&[0., 3., 1.], UTM, (0.125, 2.375)),
    ] {
        for kind in INTEGERS {
            average_row(kind, row, origin, edges, 2.).await;
        }
        let negative: Vec<_> = row.iter().map(|v| -v).collect();
        for kind in [SampleType::Int16, SampleType::Int32] {
            average_row(kind, &negative, origin, edges, -2.).await;
        }
    }
}

#[tokio::test]
async fn tiny_real_offset_from_a_tie_is_kept_at_a_utm_origin() {
    // (0.75 - 2^-30) * 65535 / 1.5 = 32767.499959, a real fraction below the tie.
    let tiny = 2f64.powi(-30);
    let origin = (500_000., 5_000_000.);
    for kind in [SampleType::Uint16, SampleType::Int32] {
        for (shift, want) in [(-tiny, 32_767.), (0., 32_768.), (tiny, 32_768.)] {
            let edges = (0.25 + shift, 1.75 + shift);
            average_row(kind, &[0., 65_535.], origin, edges, want).await;
        }
        // One rounding step of the easting, on one edge only: a mean of 32767.4999987.
        let edges = (0.25 - 2f64.powi(-34), 1.75);
        average_row(kind, &[0., 65_535.], origin, edges, 32_767.).await;
        // The first offset again, from whole pixels.
        for (shift, want) in [(-tiny, 32_767.), (0., 32_768.)] {
            let edges = (1. + shift, 3. + shift);
            average_row(kind, &[0., 0., 65_535.], origin, edges, want).await;
        }
    }
}

#[tokio::test]
async fn integer_averages_agree_in_f32_and_f64_off_the_pixel_grid() {
    // Two values over two pixels tie often, on every orientation and across CRSs.
    let pixel = |x: u32, y: u32| f64::from((x * 7 + y * 3) % 2 * 3);
    let mercator = CrsModel::from_epsg(3857).unwrap();
    for deg in [0., 30., 90., 180.] {
        let aff = rotated(deg, 10., 10., (499_980.3, 5_300_040.7));
        let src = open(SampleType::Uint16, (64, 64), aff, pixel).await;
        let (x, y) = aff.forward(32., 32.);
        let bbox = [x - 143., y - 143., x + 143., y + 143.];
        let native = read_f32_and_exact(&src, bbox, (22, 22), ResampleMode::Average).await;
        let (lon, lat) = utm().to_lonlat_deg_raw(x, y);
        let (mx, my) = mercator.from_lonlat_deg_raw(lon, lat);
        let bbox = [mx - 143., my - 143., mx + 143., my + 143.];
        let warped =
            read_f32_and_exact_in(&src, &mercator, bbox, (22, 22), ResampleMode::Average).await;
        for (label, (narrow, exact)) in [("native", native), ("warped", warped)] {
            let narrow: Vec<_> = narrow.into_iter().map(f64::from).collect();
            assert!(narrow.contains(&2.), "{deg} {label}");
            assert_eq!(narrow, exact, "{deg} {label}");
        }
    }
}
