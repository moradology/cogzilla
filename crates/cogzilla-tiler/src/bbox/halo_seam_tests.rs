//! Halo-ring seam parity: every edge pixel of a stencil output equals the same pixel computed as
//! an interior pixel of a padded request on the identical output grid (#3296).

use std::sync::Arc;

use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::DemAlgorithm;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

use super::{BboxRenderRequest, render_bbox_with_request};
use crate::context::TilerContext;
use crate::plan::RenderStyle;

const SIZE: u32 = 512;

async fn open_dem(bounds: [f64; 4], epsg: u16) -> (TilerContext<MemoryByteStore>, Arc<OpenedCog>) {
    let bytes = cogzilla_tiff::fixture::GeoTiffBuilder::new(SIZE, SIZE)
        .bounds(bounds)
        .epsg(epsg)
        // Small blocks, so a halo sample that was never fetched shows up.
        .options(GeoTiffWriteOptions {
            tile_size: Some(64),
            overviews: false,
            ..GeoTiffWriteOptions::default()
        })
        .build_f32_fn(1, |_, x, y| {
            let (fx, fy) = (x as f32, y as f32);
            let hill = |cx: f32, cy: f32, s: f32| {
                (-((fx - cx).powi(2) + (fy - cy).powi(2)) / (2.0 * s * s)).exp()
            };
            let noise = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503)) % 1000;
            300.0 * hill(200.0, 250.0, 40.0)
                + 200.0 * hill(300.0, 330.0, 25.0)
                + 0.4 * fx
                + 0.3 * fy
                + noise as f32 * 0.01
        });
    crate::test_support::open_mem_cog("mem://halo_seam.tif", bytes).await
}

fn dem_style(algorithm: DemAlgorithm) -> RenderStyle {
    RenderStyle::Dem {
        band_1based: 1,
        algorithm,
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: None,
    }
}

/// Count edge values of `bbox` at `w x h` that differ from the interior of the request padded by
/// `pad` output pixels. Returns `(differing, max_abs_diff)`.
async fn seam_diff(
    ctx: &TilerContext<MemoryByteStore>,
    cog: &Arc<OpenedCog>,
    style: &RenderStyle,
    (bbox, dst_crs): ([f64; 4], &CrsModel),
    (w, h): (u32, u32),
    resample: ResampleMode,
    pad: u32,
) -> (usize, f32) {
    let render = async |bbox: [f64; 4], w: u32, h: u32| -> Vec<f32> {
        let mut req =
            BboxRenderRequest::new(bbox, w, h, style, OutputFormat::RawF32).resample(resample);
        req.dst_crs = dst_crs;
        let raw = render_bbox_with_request(ctx, std::slice::from_ref(cog), &req)
            .await
            .unwrap();
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let px = (bbox[2] - bbox[0]) / f64::from(w);
    let py = (bbox[3] - bbox[1]) / f64::from(h);
    let inner = render(bbox, w, h).await;
    let n = f64::from(pad);
    let padded = render(
        [
            bbox[0] - n * px,
            bbox[1] - n * py,
            bbox[2] + n * px,
            bbox[3] + n * py,
        ],
        w + 2 * pad,
        h + 2 * pad,
    )
    .await;
    let pad = pad as usize;
    let (w, h) = (w as usize, h as usize);
    let bands = inner.len() / (w * h);
    let (mut differing, mut worst) = (0, 0.0f32);
    for b in 0..bands {
        for y in 0..h {
            for x in 0..w {
                if x != 0 && x != w - 1 && y != 0 && y != h - 1 {
                    continue;
                }
                let a = inner[b * w * h + y * w + x];
                let pw = w + 2 * pad;
                let e = padded[b * pw * (h + 2 * pad) + (y + pad) * pw + x + pad];
                if a != e && !(a.is_nan() && e.is_nan()) {
                    differing += 1;
                    worst = worst.max((a - e).abs());
                }
            }
        }
    }
    (differing, worst)
}

#[tokio::test]
async fn wgs84_dem_bbox_edges_match_padded_interior_3296() {
    let (ctx, cog) = open_dem([10.0, 45.0, 10.5, 45.5], 4326).await;
    let mut failures = Vec::new();
    for alg in [
        DemAlgorithm::Slope { z_factor: 1.0 },
        DemAlgorithm::Hillshade {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
        },
        DemAlgorithm::Roughness { normalize: false },
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: None,
            normalize: false,
        },
    ] {
        let got = seam_diff(
            &ctx,
            &cog,
            &dem_style(alg),
            ([10.15, 45.15, 10.3, 45.3], &CrsModel::WGS84),
            (128, 128),
            ResampleMode::Nearest,
            1,
        )
        .await;
        if got.0 != 0 {
            failures.push((alg, got));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

fn tpi(radius: u8, radius_m: Option<f32>) -> RenderStyle {
    dem_style(DemAlgorithm::Tpi {
        radius,
        radius_m,
        normalize: false,
    })
}

/// Projected sources read in their own CRS, where the ring used to be extrapolated.
const PROJECTED: [([f64; 4], u16); 2] = [
    ([500_000.0, 5_000_000.0, 515_360.0, 5_015_360.0], 32633),
    ([1_113_000.0, 5_621_000.0, 1_128_360.0, 5_636_360.0], 3857),
];

/// The window spanning `frac` of `b` from `(fx, fy)`.
fn window(b: [f64; 4], fx: f64, fy: f64, frac: f64) -> [f64; 4] {
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    [
        b[0] + fx * w,
        b[1] + fy * h,
        b[0] + (fx + frac) * w,
        b[1] + (fy + frac) * h,
    ]
}

#[tokio::test]
async fn same_projected_crs_edges_match_padded_interior_3296() {
    for (bounds, epsg) in PROJECTED {
        let (ctx, cog) = open_dem(bounds, epsg).await;
        let crs = CrsModel::from_epsg(u32::from(epsg)).unwrap();
        for (fx, fy, frac) in [(0.25, 0.25, 0.25), (0.3, 0.3, 0.3), (0.41, 0.33, 0.21)] {
            let bbox = window(bounds, fx, fy, frac);
            for size in [(128, 128), (64, 48), (64, 1), (7, 5)] {
                for radius in [1, 2, 5] {
                    let got = seam_diff(
                        &ctx,
                        &cog,
                        &tpi(radius, None),
                        (bbox, &crs),
                        size,
                        ResampleMode::Nearest,
                        1,
                    )
                    .await;
                    assert_eq!(
                        got.0, 0,
                        "EPSG:{epsg} {bbox:?} {size:?} radius {radius}: max {}",
                        got.1
                    );
                }
            }
        }
    }
}

/// Downsampled halo pixels lie several blocks outside the interior's, so they must be fetched.
#[tokio::test]
async fn halo_samples_of_downsampled_one_pixel_outputs_are_fetched_3296() {
    for (bounds, epsg) in PROJECTED {
        let (ctx, cog) = open_dem(bounds, epsg).await;
        let crs = CrsModel::from_epsg(u32::from(epsg)).unwrap();
        for size in [(1, 1), (1, 64), (64, 1)] {
            for (fx, fy, frac) in [(0.25, 0.25, 0.25), (0.3, 0.3, 0.3), (0.286, 0.302, 0.21)] {
                let bbox = window(bounds, fx, fy, frac);
                let got = seam_diff(
                    &ctx,
                    &cog,
                    &tpi(2, None),
                    (bbox, &crs),
                    size,
                    ResampleMode::Average,
                    1,
                )
                .await;
                // The padded grid rounds its coordinates differently.
                assert!(got.1 < 1e-2, "EPSG:{epsg} {bbox:?} {size:?}: max {}", got.1);
            }
        }
    }
}

#[tokio::test]
async fn reprojected_wgs84_to_web_mercator_edges_match_padded_interior_3296() {
    let (ctx, cog) = open_dem([10.0, 45.0, 10.5, 45.5], 4326).await;
    let merc = CrsModel::WEB_MERCATOR;
    let (x0, y0) = merc.from_lonlat_deg_raw(10.15, 45.15);
    let (x1, y1) = merc.from_lonlat_deg_raw(10.3, 45.3);
    for size in [(128, 128), (1, 64), (64, 1), (1, 1)] {
        for radius in [1, 2] {
            let got = seam_diff(
                &ctx,
                &cog,
                &tpi(radius, None),
                ([x0, y0, x1, y1], &merc),
                size,
                ResampleMode::Nearest,
                1,
            )
            .await;
            assert_eq!(got.0, 0, "{size:?} radius {radius}: max {}", got.1);
        }
    }
}

/// `radius_m` resolves to a much wider window than the style's default pixel radius.
#[tokio::test]
async fn world_space_tpi_radius_sizes_the_halo_3296() {
    let (bounds, epsg) = PROJECTED[0];
    let (ctx, cog) = open_dem(bounds, epsg).await;
    let crs = CrsModel::from_epsg(u32::from(epsg)).unwrap();
    // Ten output pixels past the east edge reach into the next source block.
    let bbox = window(bounds, 0.28, 0.28, 0.21);
    // 53.76 m output pixels, so 800 m is a radius of 15.
    let got = seam_diff(
        &ctx,
        &cog,
        &tpi(1, Some(800.0)),
        (bbox, &crs),
        (60, 60),
        ResampleMode::Nearest,
        16,
    )
    .await;
    assert_eq!(got.0, 0, "max {}", got.1);
}

/// Separable halo coordinates use the same f64 arithmetic as the separable interior so exact
/// nearest half-pixel boundaries (like UTM origin 500_000, step 0.125) never drift by 1 ULP,
/// and `fetch_bounds` does not double-count `halo_out_px` when `halo_ring` is projected.
#[tokio::test]
async fn separable_halo_tie_parity_and_no_double_fetch_3296() {
    let epsg = 32633u16;
    let bounds = [500_000.0, 5_000_000.0, 500_064.0, 5_000_064.0];
    let (ctx, cog) = open_dem(bounds, epsg).await;
    let crs = CrsModel::from_epsg(u32::from(epsg)).unwrap();
    // Exact Astra #3296 X counterexample (west halo lands on u = 127.5 exactly) paired with
    // exact dy = 0.125 on Y so padded and unpadded interior Y coordinates are identical.
    let bbox = [500_016.066, 5_000_016.0, 500_032.962, 5_000_032.0];
    let got = seam_diff(
        &ctx,
        &cog,
        &tpi(1, None),
        (bbox, &crs),
        (128, 128),
        ResampleMode::Nearest,
        1,
    )
    .await;
    assert_eq!(got.0, 0, "separable tie drift: max {}", got.1);
}
