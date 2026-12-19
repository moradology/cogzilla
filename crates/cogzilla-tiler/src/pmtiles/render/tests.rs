use super::*;
use std::sync::atomic::AtomicUsize;

use crate::encode::encode_rgba_output;

use crate::ExprProgram;
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::ColormapName;
use cogzilla_pmtiles::{Compression, PmTilesBuilder, TileType};
use cogzilla_raster::DemAlgorithm;

use crate::pmtiles::io::open_pmtiles;

fn base_params<'a>() -> PmTilesRenderParams<'a> {
    PmTilesRenderParams {
        z: 2,
        x: 1,
        y: 1,
        scale_opt: None,
        has_explicit_ts: false,
        requested_tile_size: 256,
        max_ts: 4096,
        buffer: 0.0,
        resample: ResampleMode::Nearest,
        nodata: None,
        return_mask: true,
        algorithm: None,
        expr_raw: None,
        terrain_encoding: None,
        use_terrain_decode: false,
        color_formula: None,
        custom_cmap: None,
    }
}

fn encode_solid_rgba_png(dim: usize, rgba: [u8; 4]) -> Vec<u8> {
    let mut buf = vec![0u8; dim * dim * 4];
    for px in buf.chunks_exact_mut(4) {
        px.copy_from_slice(&rgba);
    }
    encode_rgba_output(dim, dim, &buf, OutputFormat::Png, true).to_vec()
}

fn encode_terrarium_png(dim: usize, elev_m: f32) -> Vec<u8> {
    let rgb = cogzilla_kernel::encode_terrain_pixel(
        DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        elev_m,
    );
    encode_solid_rgba_png(dim, [rgb[0], rgb[1], rgb[2], 255])
}

async fn open_memory_archive(
    uri: &str,
    tiles: Vec<(u8, u32, u32, Vec<u8>)>,
) -> (PmTilesState, Arc<OpenedPmTiles>) {
    let mut writer = PmTilesBuilder::new(TileType::Png)
        .with_internal_compression(Compression::None)
        .with_tile_compression(Compression::None);
    for (z, x, y, payload) in tiles {
        writer.add_tile(z, x, y, payload).expect("add tile");
    }
    let archive_bytes = writer.build().expect("build pmtiles");
    let store = MemoryByteStore::new();
    store.insert(uri, archive_bytes);
    let pmtiles = PmTilesState::new();
    let archive = open_pmtiles(&store, &pmtiles, uri)
        .await
        .expect("open memory pmtiles");
    (pmtiles, archive)
}

#[tokio::test]
async fn assemble_grid_rejects_non_square_and_out_of_range_buffer() {
    let params = base_params();
    let err = assemble_pmtiles_grid(
        Arc::new((256u32, 128u32)),
        PmTilesGridCenter {
            center_w: 256,
            center_h: 128,
            x: 0,
            y: 0,
            n_tiles: 1,
            needs_neighbors: false,
        },
        &params,
        |_, _| async { Ok(None) },
        |_, _| true,
        |_| 1024,
        MAX_PMTILES_GRID_DECODED_BYTES,
    )
    .await
    .expect_err("non-square should fail");
    assert!(matches!(err, TilerError::BadRequest(ref m) if m.contains("not square")));

    let mut big_buf_params = base_params();
    big_buf_params.has_explicit_ts = true;
    big_buf_params.requested_tile_size = 4096;
    big_buf_params.buffer = 4.0;
    let err_buf = assemble_pmtiles_grid(
        Arc::new(256u32),
        PmTilesGridCenter {
            center_w: 256,
            center_h: 256,
            x: 0,
            y: 0,
            n_tiles: 1,
            needs_neighbors: false,
        },
        &big_buf_params,
        |_, _| async { Ok(None) },
        |_, _| true,
        |_| 1024,
        MAX_PMTILES_GRID_DECODED_BYTES,
    )
    .await
    .expect_err("buffered > 4096 should fail");
    assert!(matches!(err_buf, TilerError::BadRequest(ref m) if m.contains("out of allowed range")));
}

#[tokio::test]
async fn assemble_grid_aborts_immediately_when_neighbor_is_cancelled() {
    use cogzilla_rt::work::WorkError;
    use std::time::Duration;

    let params = base_params();
    let res = tokio::time::timeout(
        Duration::from_secs(2),
        assemble_pmtiles_grid(
            Arc::new(256u32),
            PmTilesGridCenter {
                center_w: 256,
                center_h: 256,
                x: 1,
                y: 1,
                n_tiles: 4,
                needs_neighbors: true,
            },
            &params,
            |nx, ny| async move {
                if (nx, ny) == (0, 0) {
                    Err(TilerError::Work(WorkError::Cancelled))
                } else {
                    std::future::pending::<Result<Option<Arc<u32>>, TilerError>>().await
                }
            },
            |_, _| true,
            |_| 1024,
            MAX_PMTILES_GRID_DECODED_BYTES,
        ),
    )
    .await
    .expect("cancelled neighbor must abort grid assembly without waiting on pending siblings");

    assert!(
        matches!(res, Err(TilerError::Work(WorkError::Cancelled))),
        "expected Work(Cancelled), got {res:?}"
    );
}

#[tokio::test]
async fn assemble_grid_neighbor_fetch_clamping_filtering_and_error_propagation() {
    let params = base_params();

    // 1. needs_neighbors = false -> 1x1 grid, never calls fetch_neighbor.
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&calls);
    let single = assemble_pmtiles_grid(
        Arc::new((1u32, 1u32, 256u32)),
        PmTilesGridCenter {
            center_w: 256,
            center_h: 256,
            x: 1,
            y: 1,
            n_tiles: 4,
            needs_neighbors: false,
        },
        &params,
        move |nx, ny| {
            let c = Arc::clone(&calls_ref);
            async move {
                c.fetch_add(1, Ordering::Relaxed);
                Ok(Some(Arc::new((nx, ny, 256u32))))
            }
        },
        |t, px| t.2 == px,
        |_| 1024,
        MAX_PMTILES_GRID_DECODED_BYTES,
    )
    .await
    .expect("1x1 grid");
    assert_eq!(single.grid_w, 1);
    assert_eq!(single.grid_h, 1);
    assert_eq!(single.gx_center, 0);
    assert_eq!(single.gy_center, 0);
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    // 2. Interior (1,1) in 4x4 with needs_neighbors = true -> 3x3 grid; invalid neighbor filtered.
    let grid3 = assemble_pmtiles_grid(
        Arc::new((1u32, 1u32, 256u32)),
        PmTilesGridCenter {
            center_w: 256,
            center_h: 256,
            x: 1,
            y: 1,
            n_tiles: 4,
            needs_neighbors: true,
        },
        &params,
        |nx, ny| async move {
            // Make (0, 0) have mismatched tile size so is_valid_neighbor rejects it.
            let px = if nx == 0 && ny == 0 { 128 } else { 256 };
            Ok(Some(Arc::new((nx, ny, px))))
        },
        |t, px| t.2 == px,
        |_| 1024,
        MAX_PMTILES_GRID_DECODED_BYTES,
    )
    .await
    .expect("3x3 grid");
    assert_eq!(grid3.grid_w, 3);
    assert_eq!(grid3.grid_h, 3);
    assert_eq!(grid3.gx_center, 1);
    assert_eq!(grid3.gy_center, 1);
    assert!(
        grid3.items[0].is_none(),
        "mismatched neighbor (0,0) filtered out"
    );
    assert_eq!(grid3.items[4].as_deref(), Some(&(1, 1, 256)));
    assert_eq!(grid3.items[8].as_deref(), Some(&(2, 2, 256)));

    // 3. Corner (0,0) in 2x2 clamps to 2x2 grid.
    let corner = assemble_pmtiles_grid(
        Arc::new((0u32, 0u32, 256u32)),
        PmTilesGridCenter {
            center_w: 256,
            center_h: 256,
            x: 0,
            y: 0,
            n_tiles: 2,
            needs_neighbors: true,
        },
        &params,
        |nx, ny| async move { Ok(Some(Arc::new((nx, ny, 256u32)))) },
        |t, px| t.2 == px,
        |_| 1024,
        MAX_PMTILES_GRID_DECODED_BYTES,
    )
    .await
    .expect("corner 2x2 grid");
    assert_eq!(corner.grid_w, 2);
    assert_eq!(corner.grid_h, 2);
    assert_eq!(corner.gx_center, 0);
    assert_eq!(corner.gy_center, 0);
    assert_eq!(corner.items.len(), 4);
    assert!(corner.items.iter().all(Option::is_some));

    // 4. Neighbor fetch error propagates.
    let err = assemble_pmtiles_grid(
        Arc::new(256u32),
        PmTilesGridCenter {
            center_w: 256,
            center_h: 256,
            x: 0,
            y: 0,
            n_tiles: 2,
            needs_neighbors: true,
        },
        &params,
        |_, _| async { Err(TilerError::Upstream("neighbor io failure".into())) },
        |_, _| true,
        |_| 1024,
        MAX_PMTILES_GRID_DECODED_BYTES,
    )
    .await
    .expect_err("neighbor error should propagate");
    assert!(matches!(err, TilerError::Upstream(_)));
}

#[tokio::test]
async fn render_decoded_missing_encoding_and_tile_holes_increment_metrics() {
    // Archive has only z=0 tile so z=2/1/1 is a hole.
    let dummy = encode_solid_rgba_png(4, [0, 0, 0, 255]);
    let (pmtiles, archive) =
        open_memory_archive("mem://pmtiles_render_holes.pmtiles", vec![(0, 0, 0, dummy)]).await;
    let stats = EngineStats::default();
    let sem = tokio::sync::Semaphore::new(4);

    // 1. Missing terrain encoding -> BadRequest
    let mut p = base_params();
    p.use_terrain_decode = true;
    p.terrain_encoding = None;
    let err = render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p, |_, _| {
        unreachable!("plan should not be called")
    })
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(ref m) if m.contains("terrain encoding")));

    // 2. Terrain tile hole -> NoContent + tile_holes incremented
    p.terrain_encoding = Some(TerrainEncoding::Terrarium);
    let err_t = render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p, |_, _| {
        unreachable!("plan should not be called on hole")
    })
    .await
    .unwrap_err();
    assert!(matches!(err_t, TilerError::Empty));
    assert_eq!(pmtiles.metrics.tile_holes.load(Ordering::Relaxed), 1);

    // 3. Raster tile hole -> NoContent + tile_holes incremented
    let p_raster = base_params();
    let err_r =
        render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p_raster, |_, _| {
            unreachable!("plan should not be called on hole")
        })
        .await
        .unwrap_err();
    assert!(matches!(err_r, TilerError::Empty));
    assert_eq!(pmtiles.metrics.tile_holes.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn render_decoded_terrain_fast_256_and_general_fallback_paths() {
    let tile_256 = encode_terrarium_png(256, 500.0);
    let (pmtiles, archive) = open_memory_archive(
        "mem://pmtiles_render_terrain_paths.pmtiles",
        vec![(1, 0, 0, tile_256)],
    )
    .await;
    let stats = EngineStats::default();
    let sem = tokio::sync::Semaphore::new(4);

    // 1. Fast 256 terrain path (Single -> RawF32)
    let mut p_fast = base_params();
    p_fast.z = 1;
    p_fast.x = 0;
    p_fast.y = 0;
    p_fast.use_terrain_decode = true;
    p_fast.terrain_encoding = Some(TerrainEncoding::Terrarium);

    let fast_out = render_pmtiles_decoded(
        &pmtiles,
        None,
        &stats,
        &sem,
        &archive,
        &p_fast,
        |bands, dtype| {
            assert_eq!(bands, 1);
            assert_eq!(dtype, SampleType::Float32);
            Ok((
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 1000.0),
                    colormap: ColormapName::Grayscale,
                },
                OutputFormat::RawF32,
            ))
        },
    )
    .await
    .expect("fast 256 terrain render");
    assert_eq!(fast_out.out_dim, 256);
    assert_eq!(fast_out.eff_fmt, OutputFormat::RawF32);
    assert_eq!(fast_out.raw_bytes.len(), 256 * 256 * 4);
    let first_elev = f32::from_le_bytes(fast_out.raw_bytes[0..4].try_into().unwrap());
    assert!((first_elev - 500.0).abs() < 0.05, "got {first_elev}");
    let [bx0, by0, bx1, by1] = tile_bounds_3857(TileCoord::new(1, 0, 0)).to_array();
    assert_eq!(fast_out.bbox_3857, [bx0, by0, bx1, by1]);

    // 2. General fallback terrain path (explicit tile_size = 32 + DEM with math expr)
    let mut p_gen = p_fast;
    p_gen.has_explicit_ts = true;
    p_gen.requested_tile_size = 32;
    p_gen.algorithm = Some("slope");
    let math_prog = ExprProgram::compile("b1 * 2.0").expect("compile math");

    let gen_out = render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p_gen, |_, _| {
        Ok((
            RenderStyle::Dem {
                band_1based: 1,
                algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
                rescale: (0.0, 90.0),
                colormap: ColormapName::Grayscale,
                math: Some(math_prog),
            },
            OutputFormat::RawF32,
        ))
    })
    .await
    .expect("general terrain DEM render");
    assert_eq!(gen_out.out_dim, 32);
    assert_eq!(gen_out.raw_bytes.len(), 32 * 32 * 4);
    // Constant elevation (500 * 2 = 1000) has 0 slope in interior pixels.
    let center_idx = (16 * 32 + 16) * 4;
    let center_slope = f32::from_le_bytes(
        gen_out.raw_bytes[center_idx..center_idx + 4]
            .try_into()
            .unwrap(),
    );
    assert!(
        center_slope.abs() < 1e-3,
        "expected ~0 slope, got {center_slope}"
    );
}

#[tokio::test]
async fn render_decoded_raster_fast_256_post_rgba_and_general_fallback() {
    // RGBA tile with continuous intermediate alpha (128).
    let tile_rgba = encode_solid_rgba_png(256, [100, 150, 200, 128]);
    let (pmtiles, archive) = open_memory_archive(
        "mem://pmtiles_render_raster_paths.pmtiles",
        vec![(0, 0, 0, tile_rgba)],
    )
    .await;
    let stats = EngineStats::default();
    let sem = tokio::sync::Semaphore::new(4);

    // 1. Fast 256 path with continuous alpha + color_formula (exercises needs_post_rgba branch)
    let cf = "Gamma RGB 2.0".parse::<ColorFormula>().expect("formula");
    let mut p_fast = base_params();
    p_fast.z = 0;
    p_fast.x = 0;
    p_fast.y = 0;
    p_fast.color_formula = Some(&cf);

    let fast_out = render_pmtiles_decoded(
        &pmtiles,
        None,
        &stats,
        &sem,
        &archive,
        &p_fast,
        |data_bands, dtype| {
            // 4-channel RGBA exposes 3 data bands to plan resolution.
            assert_eq!(data_bands, 3);
            assert_eq!(dtype, SampleType::Uint8);
            Ok((
                RenderStyle::Rgb {
                    require_all_valid: false,
                    bands_1based: [1, 2, 3],
                    rescale_min: [0.0; 3],
                    rescale_max: [255.0; 3],
                },
                OutputFormat::RawRgba,
            ))
        },
    )
    .await
    .expect("fast 256 raster with post rgba");
    assert_eq!(fast_out.out_dim, 256);
    assert_eq!(fast_out.raw_bytes.len(), 256 * 256 * 4);
    assert!(fast_out.raw_bytes[0] > 100, "gamma 2.0 brightens R channel");
    assert_eq!(fast_out.raw_bytes[3], 128, "continuous alpha preserved");

    // 2. General fallback path (MultiBand -> RawF32 at explicit tile_size = 16)
    let mut p_gen = base_params();
    p_gen.z = 0;
    p_gen.x = 0;
    p_gen.y = 0;
    p_gen.has_explicit_ts = true;
    p_gen.requested_tile_size = 16;

    let gen_out = render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p_gen, |_, _| {
        Ok((
            RenderStyle::MultiBand {
                bands_1based: vec![1, 3],
            },
            OutputFormat::RawF32,
        ))
    })
    .await
    .expect("general raster multiband");
    assert_eq!(gen_out.out_dim, 16);
    assert_eq!(gen_out.raw_bytes.len(), 16 * 16 * 2 * 4);
    let b1_val = f32::from_le_bytes(gen_out.raw_bytes[0..4].try_into().unwrap());
    let b3_off = 16 * 16 * 4;
    let b3_val = f32::from_le_bytes(gen_out.raw_bytes[b3_off..b3_off + 4].try_into().unwrap());
    assert_eq!(b1_val, 100.0);
    assert_eq!(b3_val, 200.0);
}

#[tokio::test]
async fn assemble_pmtiles_grid_rejects_over_budget_before_neighbor_fetches_1689() {
    let fetched = Arc::new(AtomicUsize::new(0));
    let fetched_c = Arc::clone(&fetched);
    let mut params = base_params();
    params.max_ts = 1024;
    params.resample = ResampleMode::Bilinear;
    let center = Arc::new(vec![0u8; 1024]);
    // 3x3 grid = 9 * 1024 = 9216 bytes > budget 4096 -> must fail with 0 neighbor fetches.
    let err = assemble_pmtiles_grid(
        center,
        PmTilesGridCenter {
            center_w: 256,
            center_h: 256,
            x: 1,
            y: 1,
            n_tiles: 4,
            needs_neighbors: true,
        },
        &params,
        move |_nx, _ny| {
            let c = Arc::clone(&fetched_c);
            async move {
                c.fetch_add(1, Ordering::Relaxed);
                Ok(Some(Arc::new(vec![0u8; 1024])))
            }
        },
        |_, _| true,
        |v| v.len(),
        4096,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));
    assert_eq!(fetched.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn render_decoded_alpha_ignores_data_nodata_override_and_missing_neighbor_is_hole() {
    let tile_rgba = encode_solid_rgba_png(256, [100, 150, 200, 128]);
    let (pmtiles, archive) = open_memory_archive(
        "mem://pmtiles_render_alpha_nodata_and_neighbor.pmtiles",
        vec![(2, 1, 1, tile_rgba)],
    )
    .await;
    let stats = EngineStats::default();
    let sem = tokio::sync::Semaphore::new(4);
    let rgb_req = || RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };

    // 1. Fixed 256: nodata=128 matches alpha, not RGB; alpha plane must ignore data nodata override.
    let mut p = base_params();
    p.nodata = Some(128.0);
    let out = render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p, |_, _| {
        Ok((rgb_req(), OutputFormat::RawRgba))
    })
    .await
    .unwrap();
    assert_eq!(&out.raw_bytes[0..4], &[100, 150, 200, 128]);
    assert_eq!(pmtiles.metrics.tile_holes.load(Ordering::Relaxed), 0);

    let raw_f32 = render_pmtiles_decoded(
        &pmtiles,
        None,
        &stats,
        &sem,
        &archive,
        &base_params(),
        |_, _| Ok((rgb_req(), OutputFormat::RawF32)),
    )
    .await
    .unwrap();
    let n_px = 256 * 256;
    assert_eq!(raw_f32.raw_bytes.len(), 3 * n_px * 4);
    let plane_at = |band: usize| {
        f32::from_le_bytes(
            raw_f32.raw_bytes[band * n_px * 4..band * n_px * 4 + 4]
                .try_into()
                .unwrap(),
        )
    };
    assert_eq!(
        (plane_at(0), plane_at(1), plane_at(2)),
        (100.0, 150.0, 200.0)
    );

    // 2. Buffered general (out_dim=260): missing neighbors are transparent holes, not center tile_holes.
    p.buffer = 2.0;
    let out = render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p, |_, _| {
        Ok((rgb_req(), OutputFormat::RawRgba))
    })
    .await
    .unwrap();
    assert_eq!(
        (
            out.out_dim,
            pmtiles.metrics.tile_holes.load(Ordering::Relaxed)
        ),
        (260, 0)
    );
    assert_eq!(out.raw_bytes[3], 0);
    let inner = (10 * 260 + 10) * 4;
    assert_eq!(&out.raw_bytes[inner..inner + 4], &[100, 150, 200, 128]);

    // 3. Buffered NPY with mask (16 + 2*2 = 20): border mask=0.0, interior RGB=(100,150,200) & mask=255.0.
    let mut p_npy = base_params();
    p_npy.has_explicit_ts = true;
    p_npy.requested_tile_size = 16;
    p_npy.buffer = 2.0;
    p_npy.return_mask = true;
    let out_npy = render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p_npy, |_, _| {
        Ok((rgb_req(), OutputFormat::Npy))
    })
    .await
    .unwrap();
    assert_eq!(&out_npy.raw_bytes[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([out_npy.raw_bytes[8], out_npy.raw_bytes[9]]) as usize;
    let hdr = std::str::from_utf8(&out_npy.raw_bytes[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("(4, 20, 20)"), "unexpected NPY header {hdr:?}");
    let body = &out_npy.raw_bytes[10 + hdr_len..];
    assert_eq!(body.len(), 4 * 20 * 20 * 4);
    let vals: Vec<f32> = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let (sz, px) = (20 * 20, 5 * 20 + 5);
    assert!(vals[0].is_nan() && vals[3 * sz] == 0.0);
    assert_eq!(
        (
            vals[px],
            vals[sz + px],
            vals[2 * sz + px],
            vals[3 * sz + px]
        ),
        (100.0, 150.0, 200.0, 255.0)
    );

    // 4. Band 0 rejected consistently on both fixed-256 and general-17 paths (Single + Rgb).
    let bad_reqs = [
        RenderStyle::SingleBand {
            band_1based: 0,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        },
        RenderStyle::Rgb {
            require_all_valid: false,
            bands_1based: [1, 0, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        },
    ];
    for (explicit_ts, req_ts) in [(false, 256u32), (true, 17u32)] {
        let mut p0 = base_params();
        p0.has_explicit_ts = explicit_ts;
        p0.requested_tile_size = req_ts;
        for req in &bad_reqs {
            let err =
                render_pmtiles_decoded(&pmtiles, None, &stats, &sem, &archive, &p0, |_, _| {
                    Ok((req.clone(), OutputFormat::RawRgba))
                })
                .await
                .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(ref m) if m.contains("band 0 out of range"))
            );
        }
    }
}

#[tokio::test]
async fn pmtiles_admits_center_and_each_neighbor_before_decode() {
    let tile = encode_terrarium_png(32, 100.0);
    let (mut pmtiles, archive) = open_memory_archive(
        "mem://grid-budget.pmtiles",
        vec![(2, 1, 1, tile.clone()), (2, 2, 1, tile)],
    )
    .await;
    let mut p = base_params();
    p.use_terrain_decode = true;
    p.terrain_encoding = Some(TerrainEncoding::Terrarium);
    p.resample = ResampleMode::Bilinear;
    let peak = 32 * 32 * (4 + 24);
    for limit in [23 * 32 * 32, peak - 1, peak] {
        pmtiles.decoded_tile_cache.clear();
        let budget = Arc::new(cogzilla_rt::WorkingMemoryBudget::new(limit));
        *pmtiles.working_mem.get_mut().unwrap() = budget.clone();
        let result = render_pmtiles_decoded(
            &pmtiles,
            None,
            &EngineStats::default(),
            &tokio::sync::Semaphore::new(1),
            &archive,
            &p,
            |_, _| {
                Ok((
                    RenderStyle::SingleBand {
                        band_1based: 1,
                        rescale: (0.0, 1000.0),
                        colormap: ColormapName::Grayscale,
                    },
                    OutputFormat::RawF32,
                ))
            },
        )
        .await;
        if limit == peak {
            result.unwrap();
        } else {
            assert!(matches!(result, Err(TilerError::Work(_))), "{result:?}");
        }
        assert_eq!(budget.live_bytes(), 0);
    }
}

#[tokio::test]
async fn terrain_math_masks_source_nodata_only() {
    let algorithm = DemAlgorithm::Terrarium {
        nodata_height: Some(7.0),
    };
    let mut rgba = Vec::new();
    for height in [100., 99., 100., 99.] {
        rgba.extend(cogzilla_kernel::encode_terrain_pixel(algorithm, height));
        rgba.push(255);
    }
    let png = encode_rgba_output(2, 2, &rgba, OutputFormat::Png, true);
    let (pmtiles, archive) =
        open_memory_archive("mem://terrain_math.pmtiles", vec![(2, 1, 1, png.to_vec())]).await;
    let params = PmTilesRenderParams {
        use_terrain_decode: true,
        terrain_encoding: Some(TerrainEncoding::Terrarium),
        nodata: Some(100.),
        expr_raw: Some("b1 + 1"),
        ..base_params()
    };
    let out = render_pmtiles_decoded(
        &pmtiles,
        None,
        &EngineStats::default(),
        &tokio::sync::Semaphore::new(1),
        &archive,
        &params,
        |_, _| {
            Ok((
                RenderStyle::Terrain {
                    band_1based: 1,
                    algorithm,
                    math: Some(ExprProgram::compile("b1 + 1").unwrap()),
                },
                OutputFormat::RawF32,
            ))
        },
    )
    .await
    .unwrap();
    // Terrarium encodes the integer heights here as R=128, G=height, B=0.
    let green = &out.raw_bytes[4 * 4..8 * 4];
    let heights: Vec<_> = green
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    assert_eq!(heights, [7., 100., 7., 100.]);
}

#[tokio::test]
async fn general_terrain_focal_mean_uses_neighbor_halo_at_128() {
    let (pmtiles, archive) = open_memory_archive(
        "mem://terrain_focal.pmtiles",
        vec![
            (2, 1, 1, encode_terrarium_png(256, 30.)),
            (2, 2, 1, encode_terrarium_png(256, 60.)),
        ],
    )
    .await;
    let expr = "focal_mean(b1, 1)";
    let params = PmTilesRenderParams {
        use_terrain_decode: true,
        terrain_encoding: Some(TerrainEncoding::Terrarium),
        has_explicit_ts: true,
        requested_tile_size: 128,
        expr_raw: Some(expr),
        ..base_params()
    };
    let out = render_pmtiles_decoded(
        &pmtiles,
        None,
        &EngineStats::default(),
        &tokio::sync::Semaphore::new(1),
        &archive,
        &params,
        |_, _| {
            Ok((
                RenderStyle::ExprVm {
                    prog: ExprProgram::compile(expr).unwrap(),
                    rescale: (0., 100.),
                    colormap: ColormapName::Grayscale,
                },
                OutputFormat::RawF32,
            ))
        },
    )
    .await
    .unwrap();
    assert_eq!(out.raw_bytes.len(), 128 * 128 * 4);
    let sample = |x: usize| {
        let i = (64 * 128 + x) * 4;
        f32::from_le_bytes(out.raw_bytes[i..i + 4].try_into().unwrap())
    };
    assert_eq!(sample(126), 30.);
    assert_eq!(sample(127), 40.);
}
