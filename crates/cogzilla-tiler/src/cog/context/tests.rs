use super::*;
use crate::test_support::{make_const_band, rgb_style};

use cogzilla_codec::DecodedTile;
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::TileCoord;

#[allow(clippy::too_many_arguments)]
fn make_uncompressed_cog(
    uri: &str,
    tile: TileCoord,
    samples_per_pixel: u16,
    planar_config: PlanarConfig,
    extra_samples: Vec<u16>,
    tile_offsets: Vec<u64>,
    tile_byte_counts: Vec<u32>,
    scales: Vec<f32>,
    offsets: Vec<f32>,
) -> OpenedCog {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(256, 256)
        .bands(samples_per_pixel)
        .planar(planar_config)
        .extra_samples(extra_samples)
        .bbox([min_x, min_y, max_x, max_y])
        .offsets_and_counts(tile_offsets, tile_byte_counts)
        .build();
    let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
        .scales_offsets(scales, offsets)
        .build();
    OpenedCog::from_index(101, uri, index)
}

#[test]
fn band_scale_offset_handles_valid_zero_and_out_of_range_bands() {
    let tile = TileCoord::new(4, 5, 6);
    let cog = make_uncompressed_cog(
        "mem://scales.tif",
        tile,
        2,
        PlanarConfig::Chunky,
        Vec::new(),
        vec![0],
        vec![0],
        vec![0.5, 2.5],
        vec![10.0, -4.0],
    );

    assert_eq!(band_scale_offset(&cog, 1), (0.5, 10.0));
    assert_eq!(band_scale_offset(&cog, 2), (2.5, -4.0));
    // Band 0 saturates to index 0
    assert_eq!(band_scale_offset(&cog, 0), (0.5, 10.0));
    // Out-of-range band falls back to identity (1.0, 0.0)
    assert_eq!(band_scale_offset(&cog, 3), (1.0, 0.0));
    assert_eq!(band_scale_offset(&cog, 99), (1.0, 0.0));
}

#[cfg(feature = "expr-vm")]
#[test]
fn terrain_blocks_chunky_planar_and_compute_math_with_and_without_unscale() {
    let tile = TileCoord::new(4, 5, 6);
    let cog = make_uncompressed_cog(
        "mem://math.tif",
        tile,
        2,
        PlanarConfig::Chunky,
        Vec::new(),
        vec![0],
        vec![0],
        vec![2.0, 0.5],
        vec![1.0, 10.0],
    );

    // Chunky layout with one present tile and one sparse (None) tile
    let t0 = Arc::new(DecodedTile {
        bands: vec![make_const_band(2, 2, 3.0), make_const_band(2, 2, 4.0)],
    });
    let chunky = TerrainBlocks {
        tiles: vec![Some(t0), None],
        planar: false,
        planes: vec![0],
        per_plane: 2,
    };
    let b1 = chunky.band(1);
    assert_eq!(b1.len(), 2);
    assert_eq!(b1[0].unwrap().data.get_f32(0), 3.0);
    assert!(b1[1].is_none());
    assert_eq!(chunky.band(2)[0].unwrap().data.get_f32(0), 4.0);

    // Evaluate math without unscale: b1 + b2 * 2 = 3 + 4 * 2 = 11
    let prog = ExprProgram::compile("b1 + b2 * 2").expect("valid expr");
    let evaluated = chunky.eval_math(&cog, &prog, false);
    assert_eq!(evaluated.len(), 2);
    assert!((evaluated[0].as_ref().unwrap().data.get_f32(0) - 11.0).abs() < 1e-5);
    assert!(evaluated[1].is_none());

    // Planar layout with unscale = true:
    // b1_phys = 3*2 + 1 = 7, b2_phys = 4*0.5 + 10 = 12 => b1 + b2 * 2 = 31
    let p0 = Arc::new(DecodedTile {
        bands: vec![make_const_band(2, 2, 3.0)],
    });
    let p1 = Arc::new(DecodedTile {
        bands: vec![make_const_band(2, 2, 4.0)],
    });
    let planar = TerrainBlocks {
        tiles: vec![Some(p0), Some(p1)],
        planar: true,
        planes: vec![0, 1],
        per_plane: 1,
    };
    assert_eq!(planar.band(1)[0].unwrap().data.get_f32(0), 3.0);
    assert_eq!(planar.band(2)[0].unwrap().data.get_f32(0), 4.0);
    let evaluated = planar.eval_math(&cog, &prog, true);
    assert!((evaluated[0].as_ref().unwrap().data.get_f32(0) - 31.0).abs() < 1e-5);
}

#[cfg(not(target_arch = "wasm32"))]
#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn read_terrain_blocks_validates_band_bounds_and_reads_chunky_and_planar() {
    let tile = TileCoord::new(4, 5, 6);
    let px_count = 256 * 256;

    // Chunky 2-band uncompressed tile: band 1 = 10, band 2 = 20
    let mut chunky_bytes = Vec::with_capacity(px_count * 2);
    for _ in 0..px_count {
        chunky_bytes.push(10u8);
        chunky_bytes.push(20u8);
    }
    let store = MemoryByteStore::new();
    store.insert("mem://chunky.tif", chunky_bytes.clone());
    let cog = make_uncompressed_cog(
        "mem://chunky.tif",
        tile,
        2,
        PlanarConfig::Chunky,
        Vec::new(),
        vec![0],
        vec![chunky_bytes.len() as u32],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
    );
    let ctx = TilerContext::new(store.clone(), 4 * 1024 * 1024);

    // Band 0 rejected
    let err_zero = ctx.read_terrain_blocks(&cog, 0, (0, 0, 0, 0), &[0]).await;
    assert!(matches!(err_zero, Err(TilerError::BadRequest(_))));

    // Band > samples_per_pixel rejected
    let err_oob = ctx.read_terrain_blocks(&cog, 0, (0, 0, 0, 0), &[3]).await;
    assert!(matches!(err_oob, Err(TilerError::BadRequest(_))));

    // Expression referencing out-of-range band rejected
    let bad_prog = ExprProgram::compile("b1 + b4").expect("valid expr");
    let err_expr = ctx
        .read_terrain_blocks(&cog, 0, (0, 0, 0, 0), &bad_prog.used_bands)
        .await;
    assert!(matches!(err_expr, Err(TilerError::BadRequest(_))));

    // Valid chunky read fetches raw bands and eval_math consumes them
    let prog = ExprProgram::compile("b1 + b2").expect("valid expr");
    let fetched = ctx
        .read_terrain_blocks(&cog, 0, (0, 0, 0, 0), &prog.used_bands)
        .await
        .expect("chunky read ok");
    assert_eq!(fetched.band(1)[0].unwrap().data.get_f32(0), 10.0);
    let evaluated = fetched.eval_math(&cog, &prog, false);
    assert_eq!(evaluated[0].as_ref().unwrap().data.get_f32(0), 30.0);

    // Valid planar read fetches separate planes and eval_math combines them
    let mut planar_bytes = vec![7u8; px_count];
    planar_bytes.extend(vec![13u8; px_count]);
    store.insert("mem://planar.tif", planar_bytes);
    let mut planar_cog = make_uncompressed_cog(
        "mem://planar.tif",
        tile,
        2,
        PlanarConfig::Planar,
        Vec::new(),
        vec![0, px_count as u64],
        vec![px_count as u32, px_count as u32],
        vec![1.0, 1.0],
        vec![0.0, 0.0],
    );
    planar_cog.id = 102;
    let fetched = ctx
        .read_terrain_blocks(&planar_cog, 0, (0, 0, 0, 0), &prog.used_bands)
        .await
        .expect("planar read ok");
    let evaluated = fetched.eval_math(&planar_cog, &prog, false);
    assert_eq!(evaluated[0].as_ref().unwrap().data.get_f32(0), 20.0);
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn render_tile_rejects_unsupported_sizes_and_handles_rgba_alpha_and_batch() {
    let tile = TileCoord::new(6, 10, 20);
    let oob_tile = TileCoord::new(6, 40, 40);
    let px_count = 256 * 256;

    // RGBA COG with intermediate translucency (alpha = 128)
    let mut rgba_bytes = Vec::with_capacity(px_count * 4);
    for _ in 0..px_count {
        rgba_bytes.extend_from_slice(&[200, 100, 50, 128]);
    }
    let store = MemoryByteStore::new();
    store.insert("mem://rgba.tif", rgba_bytes.clone());
    let cog = make_uncompressed_cog(
        "mem://rgba.tif",
        tile,
        4,
        PlanarConfig::Chunky,
        vec![2], // unassociated alpha
        vec![0],
        vec![rgba_bytes.len() as u32],
        vec![1.0; 4],
        vec![0.0; 4],
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let ortho = crate::ortho::OrthoOptions::default();

    // build_tile_plan_with_ortho: in-bounds returns Some, out-of-bounds returns None
    assert!(
        ctx.build_tile_plan_with_ortho::<256>(
            &cog,
            tile,
            &ortho,
            cogzilla_kernel::ResampleMode::Nearest
        )
        .await
        .unwrap()
        .is_some()
    );
    assert!(
        ctx.build_tile_plan_with_ortho::<256>(
            &cog,
            oob_tile,
            &ortho,
            cogzilla_kernel::ResampleMode::Nearest
        )
        .await
        .unwrap()
        .is_none()
    );

    // Unsupported tile_size rejected across RawRgba, Npy, and RawF32
    let style = rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]);
    for fmt in [
        OutputFormat::RawRgba,
        OutputFormat::Npy,
        OutputFormat::RawF32,
    ] {
        let bad_req = TileDispatch {
            tile,
            tile_size: 128,
            style: &style,
            resample: ResampleMode::Nearest,
            format: fmt,
            unscale: false,
        };
        let res = ctx
            .render_tile_style_with_ortho_and_path(&cog, bad_req, &ortho)
            .await;
        assert!(
            matches!(res, Err(TilerError::BadRequest(_))),
            "expected BadRequest for tile_size=128 with format {fmt:?}"
        );
    }

    // Out-of-bounds tile on RGBA COG short-circuits and increments empty_short_circuits
    let oob_req = TileDispatch {
        tile: oob_tile,
        tile_size: 256,
        style: &style,
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawRgba,
        unscale: false,
    };
    let (empty_bytes, _) = ctx
        .render_tile_style_with_ortho_and_path(&cog, oob_req, &ortho)
        .await
        .expect("oob rgba ok");
    assert_eq!(empty_bytes.len(), px_count * 4);
    assert!(empty_bytes.iter().all(|&b| b == 0));
    assert_eq!(ctx.stats.empty_short_circuits.load(Ordering::Relaxed), 1);

    // In-bounds tile preserves continuous intermediate alpha (128) in RawRgba output
    let in_req = TileDispatch {
        tile,
        tile_size: 256,
        style: &style,
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawRgba,
        unscale: false,
    };
    let (rgba_out, _) = ctx
        .render_tile_style_with_ortho_and_path(&cog, in_req, &ortho)
        .await
        .expect("in-bounds rgba ok");
    assert_eq!(rgba_out.len(), px_count * 4);
    assert_eq!(&rgba_out[0..4], &[200, 100, 50, 128]);
}

#[tokio::test]
async fn straight_alpha_tile_downsampling_uses_cpu() {
    // The source covers the top-left quadrant of the requested parent tile.
    let pixels = [240, 0, 0, 51, 0, 0, 240, 255].repeat(256 * 128);
    let cog = make_uncompressed_cog(
        "mem://straight.tif",
        TileCoord::new(6, 10, 20),
        4,
        PlanarConfig::Chunky,
        vec![2],
        vec![0],
        vec![pixels.len() as u32],
        vec![1.0; 4],
        vec![0.0; 4],
    );
    let store = MemoryByteStore::new();
    store.insert("mem://straight.tif", pixels);
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let req = TileDispatch {
        tile: TileCoord::new(5, 5, 10),
        tile_size: 256,
        style: &rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]),
        resample: ResampleMode::Average,
        format: OutputFormat::RawRgba,
        unscale: false,
    };
    let (rgba, path) = ctx
        .render_tile_style_with_ortho_and_path(&cog, req, &crate::ortho::OrthoOptions::default())
        .await
        .unwrap();
    assert_eq!(path, crate::plan::RenderPath::FusedCpu);
    let offset = (64 * 256 + 64) * 4;
    assert_eq!(&rgba[offset..offset + 4], &[40, 0, 200, 153]);
}

/// #3310: translucent RGB must keep the plan origin through alpha weighting. The oracle is an
/// `f32` COG holding `color * alpha` and `alpha`, rendered through the ordinary resampler.
#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn straight_alpha_tile_keeps_the_plan_origin_3310() {
    let parent = TileCoord::new(6, 10, 20);
    // The south-east child reads the source from about pixel (127, 127).
    let child = TileCoord::new(7, 21, 41);
    let builder = || {
        cogzilla_tiff::fixture::GeoTiffBuilder::new(256, 256)
            .bounds(tile_bounds_3857(parent).to_array())
            .epsg(3857)
    };
    let color = |band: usize, col: u32, row: u32| match band {
        0 => col,
        1 => row,
        _ => 255 - col,
    };
    let constant: fn(u32) -> u32 = |_| 128;
    let ramp: fn(u32) -> u32 = |col| col;
    for (name, alpha) in [("constant", constant), ("ramp", ramp)] {
        let pixels: Vec<u8> = (0..256 * 256)
            .flat_map(|i| {
                let (col, row) = (i % 256, i / 256);
                [
                    color(0, col, row) as u8,
                    color(1, col, row) as u8,
                    color(2, col, row) as u8,
                    alpha(col) as u8,
                ]
            })
            .collect();
        let rgba_tif = builder()
            .raw_photometric(2)
            .extra_samples(&[2])
            .build_raw_ifd(4, 8, 1, &pixels);
        let product_tif = builder().build_f32_fn(4, |band, col, row| match band {
            3 => alpha(col) as f32,
            _ => (color(band, col, row) * alpha(col)) as f32,
        });
        let (ctx, cog) = crate::test_support::open_mem_cog("mem://rgba3310.tif", rgba_tif).await;
        let (ref_ctx, ref_cog) =
            crate::test_support::open_mem_cog("mem://product3310.tif", product_tif).await;

        for resample in [
            ResampleMode::Bilinear,
            ResampleMode::Cubic,
            ResampleMode::Average,
            ResampleMode::Lanczos,
        ] {
            let ortho = crate::ortho::OrthoOptions::default();
            let plan = ctx
                .build_tile_plan_with_ortho::<256>(
                    &cog,
                    child,
                    &ortho,
                    cogzilla_kernel::ResampleMode::Nearest,
                )
                .await
                .unwrap()
                .unwrap()
                .2;
            assert!(plan.origin().col > 100 && plan.origin().row > 100);

            let render = async |ctx: &TilerContext<MemoryByteStore>,
                                cog: &OpenedCog,
                                bands: [u16; 3],
                                format| {
                let style = rgb_style(bands, [0.0; 3], [255.0; 3]);
                let req = TileDispatch {
                    tile: child,
                    tile_size: 256,
                    style: &style,
                    resample,
                    format,
                    unscale: false,
                };
                ctx.render_tile_style_with_ortho_and_path(cog, req, &ortho)
                    .await
                    .unwrap()
                    .0
            };
            let planes = async |bands| {
                let npy = render(&ref_ctx, &ref_cog, bands, OutputFormat::Npy).await;
                npy[npy.len() - 4 * 256 * 256 * 4..]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect::<Vec<_>>()
            };
            let rgba = render(&ctx, &cog, [1, 2, 3], OutputFormat::RawRgba).await;
            let products = planes([1, 2, 3]).await;
            let alphas = planes([4, 4, 4]).await;

            let mut wrong = Vec::new();
            for (i, px) in rgba.chunks_exact(4).enumerate() {
                let a = alphas[i];
                assert!(a > 0.0, "the child tile is fully covered");
                let expected: [u8; 4] = std::array::from_fn(|c| {
                    let v = if c == 3 {
                        a
                    } else {
                        products[c * 256 * 256 + i] / a
                    };
                    v.round().clamp(0.0, 255.0) as u8
                });
                if px.iter().zip(expected).any(|(&g, e)| g.abs_diff(e) > 1) {
                    wrong.push((i % 256, i / 256, px.to_vec(), expected));
                }
            }
            assert!(
                wrong.is_empty(),
                "{name} alpha, {resample}: {} wrong pixels, first {:?}",
                wrong.len(),
                wrong.first()
            );
        }
    }
}

async fn xyz_14m(n: u32, x: f64, y: f64, tile: TileCoord, resample: ResampleMode) -> Vec<f32> {
    let span = 14. * f64::from(n);
    let bytes = cogzilla_tiff::fixture::GeoTiffBuilder::new(n, n)
        .bounds([x, y - span, x + span, y])
        .epsg(3857)
        .nodata((n == 1).then_some(0.))
        .build_f32_fn(1, |_, col, _| if n == 1 { 7. } else { col as f32 });
    let (ctx, cog) = crate::test_support::open_mem_cog("mem://14m.tif", bytes).await;
    let req = TileDispatch {
        tile,
        tile_size: 256,
        style: &RenderStyle::default(),
        resample,
        format: OutputFormat::RawF32,
        unscale: false,
    };
    let (out, _) = ctx
        .render_tile_style_with_ortho_and_path(&cog, req, &crate::ortho::OrthoOptions::default())
        .await
        .unwrap();
    assert_eq!(out.len(), 256 * 256 * 4);
    out.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

#[tokio::test]
async fn xyz_14m_subpixel_footprints() {
    use ResampleMode::*;
    for mode in [Average, Mode, Min, Max, Med, Q1, Q3, Rms, Sum] {
        let out = xyz_14m(1, 1., -1., TileCoord::new(10, 512, 512), mode).await;
        assert_eq!(out[0], 7., "{mode:?}");
        assert!(out[1..].iter().all(|v| v.is_nan()), "{mode:?}");
    }
}

#[tokio::test]
async fn xyz_14m_nearest_ramp() {
    let tile = TileCoord::new(16, 32932, 32768);
    let out = xyz_14m(128, 99302., 14., tile, ResampleMode::Nearest).await;
    let [west, _, east, _] = cogzilla_proj::tile_bounds_3857(tile).to_array();
    assert_eq!(out[86], 84.);
    for row in out.as_chunks::<256>().0 {
        for (i, &value) in row.iter().enumerate() {
            let x = west + (i as f64 + 0.5) * (east - west) / 256.;
            assert_eq!(value, ((x - 99302.) / 14.).floor() as f32, "column {i}");
        }
    }
}

#[tokio::test]
async fn xyz_14m_nearest_local_boundary() {
    // Keep a near-tie even after subtracting the plan's integral source origin.
    let tile = TileCoord::new(16, 32932, 32768);
    let [west, _, east, _] = cogzilla_proj::tile_bounds_3857(tile).to_array();
    let x = west + 200.5 * (east - west) / 256. - 14. * (35. - 1e-6);
    let out = xyz_14m(128, x, 14., tile, ResampleMode::Nearest).await;
    for row in out.as_chunks::<256>().0 {
        assert_eq!(&row[199..202], &[34., 34., 35.]);
    }
}

#[tokio::test]
async fn float_rgba_alpha_is_normalized_3331() {
    use cogzilla_kernel::OutputFormat;

    let tile = TileCoord::new(4, 8, 5);
    let bbox = tile_bounds_3857(tile).to_array();
    let style = rgb_style([1, 2, 3], [0.0; 3], [1.0; 3]);
    let formats = [
        OutputFormat::RawRgba,
        OutputFormat::Png,
        OutputFormat::Webp { quality: None },
    ];
    let mut wrong = Vec::new();
    for bits in [16u16, 32, 64] {
        for extra in [1u16, 2] {
            // One opacity per image takes the opaque or masked fast path. The mixed image
            // makes the opaque and transparent pixels go through the continuous plane.
            for alphas in [&[1.0f64][..], &[0.5], &[0.0], &[1.0, 0.5, 0.0]] {
                let samples = alphas.iter().flat_map(|&a| [1.0, 0.5, 0.25, a]);
                let data: Vec<u8> = match bits {
                    16 => samples
                        .flat_map(|v| half::f16::from_f64(v).to_le_bytes())
                        .collect(),
                    32 => samples.flat_map(|v| (v as f32).to_le_bytes()).collect(),
                    _ => samples.flat_map(f64::to_le_bytes).collect(),
                };
                let width = alphas.len();
                let tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(width as u32, 1)
                    .bounds(bbox)
                    .epsg(3857)
                    .raw_photometric(2)
                    .extra_samples(&[extra])
                    .build_raw_ifd(4, bits, 3, &data);
                let (ctx, cog) = crate::test_support::open_mem_cog("mem://3331.tif", tif).await;
                let cogs = [cog];
                for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
                    // Interpolation between the mixed pixels is covered elsewhere.
                    if width > 1 && resample != ResampleMode::Nearest {
                        continue;
                    }
                    let mut raw_tile = bytes::Bytes::new();
                    for format in formats {
                        let case = format!("f{bits} es={extra} {alphas:?} {resample} {format:?}");
                        let pixel = |a: f64| match a {
                            0.0 => [0; 4],
                            a => [255, 127, 63, (a * 255.0).round() as u8],
                        };

                        let rgba: Vec<u8> = alphas.iter().flat_map(|&a| pixel(a)).collect();
                        let want = crate::encode::encode_rgba_output(width, 1, &rgba, format, true);
                        let got = crate::bbox::render_bbox_with_request(
                            &ctx,
                            &cogs,
                            &crate::bbox::BboxRenderRequest::new(
                                bbox,
                                width as u32,
                                1,
                                &style,
                                format,
                            )
                            .dst_crs(&cogzilla_proj::CrsModel::WEB_MERCATOR)
                            .return_mask(true)
                            .resample(resample),
                        )
                        .await
                        .unwrap();
                        if got != want {
                            let seen = (format == OutputFormat::RawRgba).then(|| got.to_vec());
                            wrong.push(format!("bbox {case}: {seen:?}"));
                        }

                        let req = TileDispatch {
                            tile,
                            tile_size: 256,
                            style: &style,
                            resample,
                            format,
                            unscale: false,
                        };
                        let got = ctx
                            .render_tile_style_with_ortho_and_path(
                                &cogs[0],
                                req,
                                &crate::ortho::OrthoOptions::default(),
                            )
                            .await
                            .unwrap()
                            .0;
                        if format == OutputFormat::RawRgba {
                            // Sample the middle of each source column. Half opacity is a
                            // rounding tie (127.5), so resampling may land on either side.
                            for (i, &a) in alphas.iter().enumerate() {
                                let x = (2 * i + 1) * 128 / width;
                                let px = &got[(128 * 256 + x) * 4..][..4];
                                let slack = u8::from(a == 0.5);
                                if px[..3] != pixel(a)[..3] || px[3].abs_diff(pixel(a)[3]) > slack {
                                    wrong.push(format!("tile {case}: column {i} is {px:?}"));
                                }
                            }
                            raw_tile = got;
                        } else if alphas != [0.0] {
                            // A transparent tile short-circuits to the shared empty tile.
                            let want = crate::encode::encode_rgba_output(
                                256, 256, &raw_tile, format, true,
                            );
                            if got != want {
                                wrong.push(format!("tile {case}: differs from RawRgba"));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong renders:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// Render `size` x `size` Float32 pixels under `affine` through the XYZ path (#3210).
async fn xyz_affine(
    epsg: u16,
    size: u32,
    [a, b, c, d, e, f]: [f64; 6],
    pixel: impl Fn(u32, u32) -> f64,
    tile: TileCoord,
    resample: ResampleMode,
) -> Vec<f32> {
    let affine = cogzilla_proj::Affine2D { a, b, c, d, e, f };
    let tiff = cogzilla_tiff::fixture::GeoTiffBuilder::new(size, size)
        .epsg(epsg)
        .build_typed_f64_fn(crate::SampleType::Float32, 1, |_, x, y| pixel(x, y));
    let (ctx, cog) = crate::test_support::open_mem_cog("mem://3210.tif", tiff).await;
    let mut index = (*cog.index).clone();
    let ifd = &mut Arc::make_mut(&mut index.ifds)[0];
    ifd.pixel_to_crs = affine;
    ifd.crs_to_pixel = affine.invert().unwrap();
    let cog = OpenedCog::from_index(3210, cog.uri.clone(), index);
    let req = TileDispatch {
        tile,
        tile_size: 256,
        style: &RenderStyle::default(),
        resample,
        format: OutputFormat::RawF32,
        unscale: false,
    };
    let (raw, _) = ctx
        .render_tile_style_with_ortho_and_path(&cog, req, &crate::ortho::OrthoOptions::default())
        .await
        .unwrap();
    raw.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

#[tokio::test]
async fn xyz_rotated_nearest_matches_exact_affine_3210() {
    let affine = [
        2.794728846674552,
        0.549391140799271,
        14658898.659139285,
        0.549391140799271,
        -2.65140941863996,
        9402567.823997298,
    ];
    let tile = TileCoord::new(16, 56741, 17392);
    let out = xyz_affine(
        3857,
        512,
        affine,
        |x, _| f64::from(x + 1),
        tile,
        ResampleMode::Nearest,
    )
    .await;
    assert_eq!(out[7 * 256 + 217], 335.);

    let [a, b, c, d, e, f] = affine;
    let inverse = cogzilla_proj::Affine2D { a, b, c, d, e, f }
        .invert()
        .unwrap();
    let [west, south, east, north] = tile_bounds_3857(tile).to_array();
    let mut wrong = 0;
    for (i, &value) in out.iter().enumerate() {
        let x = west + ((i % 256) as f64 + 0.5) * (east - west) / 256.;
        let y = north - ((i / 256) as f64 + 0.5) * (north - south) / 256.;
        let (col, row) = inverse.forward(x, y);
        let inside = (0. ..512.).contains(&col) && (0. ..512.).contains(&row);
        let expected = if inside {
            col.floor() as f32 + 1.
        } else {
            f32::NAN
        };
        wrong += usize::from(value != expected && !(value.is_nan() && expected.is_nan()));
    }
    assert_eq!(wrong, 0);
}

#[tokio::test]
async fn xyz_utm_edge_footprint_is_not_dropped_3210() {
    use ResampleMode::*;
    let affine = [
        14.331513356650248,
        0.,
        701901.777146995,
        0.,
        -13.551532563753426,
        4360254.5554498425,
    ];
    let tile = TileCoord::new(10, 219, 390);
    for mode in [Average, Mode, Min, Max, Med, Q1, Q3, Rms, Sum] {
        let out = xyz_affine(32613, 1, affine, |_, _| 7., tile, mode).await;
        // The source spans destination columns 255.973..256.097.
        // Weighing the warped pixel as an upright box gives 1.97185, where GDAL weighs the exact
        // quadrilateral and gives 1.45155.
        let expected = if mode == Sum { 1.97185 } else { 7. };
        assert!((out[255] - expected).abs() < 1e-3, "{mode:?}: {}", out[255]);
        assert_eq!(out.iter().filter(|v| !v.is_nan()).count(), 1, "{mode:?}");
    }
}

#[tokio::test]
async fn xyz_geographic_sum_uses_local_row_spacing_3210() {
    let affine = [
        0.00020480854165327855,
        0.,
        -103.00767517089844,
        0.,
        -0.00015833427566747105,
        39.368405816551935,
    ];
    let tile = TileCoord::new(10, 219, 390);
    let out = xyz_affine(4326, 1, affine, |_, _| 7., tile, ResampleMode::Sum).await;
    // GDAL: 20% of the source row lies in the tile.
    assert!((out[0] - 1.4).abs() < 1e-3, "{}", out[0]);
}
