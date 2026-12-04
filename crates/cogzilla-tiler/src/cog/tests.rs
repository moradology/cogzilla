use std::sync::Arc;
use std::sync::atomic::Ordering;

use cogzilla_io::{IoError, OpenedCog};
use cogzilla_proj::{CrsModel, tile_bounds_3857};
use cogzilla_raster::{Affine2D, SampleType};
use cogzilla_tiff::{Compression, IfdMeta, PlanarConfig};

use crate::error::TilerError;

use super::passthrough::{aligned_passthrough_tile_coord, splice_jpeg_tables};
use super::*;

fn make_aligned_ifd(
    tile: TileCoord,
    compression: Compression,
    tile_size: u32,
    tiles_across: u32,
    tiles_down: u32,
) -> IfdMeta {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
    let res_x = (max_x - min_x) / tile_size as f64;
    let res_y = (max_y - min_y) / tile_size as f64;
    // Anchor COG origin 1 tile west and 1 tile north so `tile` sits at internal `(tx=1, ty=1)`.
    let origin_x = min_x - (max_x - min_x);
    let origin_y = max_y + (max_y - min_y);
    let pixel_to_crs = Affine2D {
        a: res_x,
        b: 0.0,
        c: origin_x,
        d: 0.0,
        e: -res_y,
        f: origin_y,
    };
    let crs_to_pixel = pixel_to_crs.invert().unwrap();
    let n_tiles = (tiles_across * tiles_down) as usize;
    IfdMeta {
        width: tile_size * tiles_across,
        height: tile_size * tiles_down,
        tile_width: tile_size,
        tile_height: tile_size,
        tiles_across,
        tiles_down,
        sample_type: SampleType::Uint8,
        samples_per_pixel: 3,
        planar_config: PlanarConfig::Chunky,
        compression,
        predictor: cogzilla_tiff::Predictor::None,
        photometric: 6,
        extra_samples: Vec::new(),
        jpeg_tables: None,
        mask_ifd: None,
        is_stripped: false,
        layout: cogzilla_tiff::BlockLayout {
            tile_width: tile_size,
            tile_height: tile_size,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 3,
            planar_config: PlanarConfig::Chunky,
            compression,
            predictor: cogzilla_tiff::Predictor::None,
            byte_order: cogzilla_tiff::ByteOrder::Little,
            photometric: 6,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: None,
        },
        pixel_to_crs,
        crs_to_pixel,
        gcp_poly: None,
        tile_offsets: vec![0u64; n_tiles].into_boxed_slice(),
        tile_byte_counts: vec![128u32; n_tiles].into_boxed_slice(),
    }
}

#[test]
fn zero_decode_passthrough_matches_aligned_jpeg_and_webp_and_rejects_transforms() {
    let tile = TileCoord { z: 12, x: 655, y: 1583 };
    let ifd_jpeg = make_aligned_ifd(tile, Compression::Jpeg, 256, 4, 4);
    let ifd_webp = make_aligned_ifd(tile, Compression::Webp, 256, 4, 4);

    let rgb_id = crate::plan::RenderStyle::Rgb {
        bands_1based: [1, 2, 3],
        rescale_min: [0.0, 0.0, 0.0],
        rescale_max: [255.0, 255.0, 255.0],
    };

    let req_jpeg = TileDispatch {
        tile,
        tile_size: 256,
        style: &rgb_id,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::Jpeg { quality: 85 },
        unscale: false,
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_jpeg, None, req_jpeg),
        Some((1, 1))
    );

    let req_webp = TileDispatch {
        tile,
        tile_size: 256,
        style: &rgb_id,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::Webp { quality: Some(85.0) },
        unscale: false,
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_webp, None, req_webp),
        Some((1, 1))
    );

    // Reject mismatched format (PNG requested on JPEG COG)
    let req_png = TileDispatch {
        format: OutputFormat::Png,
        ..req_jpeg
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_jpeg, None, req_png),
        None
    );

    // Reject rescaled request
    let rescaled_style = crate::plan::RenderStyle::Rgb {
        bands_1based: [1, 2, 3],
        rescale_min: [10.0, 10.0, 10.0],
        rescale_max: [200.0, 200.0, 200.0],
    };
    let req_rescaled = TileDispatch {
        style: &rescaled_style,
        ..req_jpeg
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_jpeg, None, req_rescaled),
        None
    );

    // Reject band-swapped request
    let swap_style = crate::plan::RenderStyle::Rgb {
        bands_1based: [3, 2, 1],
        rescale_min: [0.0, 0.0, 0.0],
        rescale_max: [255.0, 255.0, 255.0],
    };
    let req_swap = TileDispatch {
        style: &swap_style,
        ..req_jpeg
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_jpeg, None, req_swap),
        None
    );

    // Reject non-aligned (half-tile shifted) IFD
    let mut ifd_shifted = ifd_jpeg.clone();
    ifd_shifted.pixel_to_crs.c += ifd_shifted.pixel_to_crs.a * 128.0;
    ifd_shifted.crs_to_pixel = ifd_shifted.pixel_to_crs.invert().unwrap();
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_shifted, None, req_jpeg),
        None
    );

    // Verify JPEGTables splicing strips trailing EOI (FF D9) from tables and leading SOI (FF D8) from tile
    let spliced = splice_jpeg_tables(
        &[0xFF, 0xD8, 0xFF, 0xDB, 0x01, 0x02, 0xFF, 0xD9],
        &[0xFF, 0xD8, 0xFF, 0xC0, 0xAA, 0xBB, 0xFF, 0xD9],
    );
    assert_eq!(
        spliced.as_ref(),
        &[0xFF, 0xD8, 0xFF, 0xDB, 0x01, 0x02, 0xFF, 0xC0, 0xAA, 0xBB, 0xFF, 0xD9]
    );
}

#[tokio::test]
async fn zero_decode_passthrough_streams_exact_bytes_without_decoding() {
    let tile = TileCoord { z: 12, x: 655, y: 1583 };
    let mut ifd = make_aligned_ifd(tile, Compression::Jpeg, 256, 2, 2);
    // Write a real payload to a temp file and point tile (1, 1) (index 3) to it.
    let payload = b"\xFF\xD8\xFF\xE0\x00\x10JFIF_ZERO_DECODE_TEST_PAYLOAD\xFF\xD9";
    let tmp_path = std::env::temp_dir().join(format!(
        "cogzilla_passthrough_test_{}.bin",
        std::process::id()
    ));
    std::fs::write(&tmp_path, payload).unwrap();
    ifd.tile_offsets = vec![0, 0, 0, 0].into_boxed_slice();
    ifd.tile_byte_counts = vec![0, 0, 0, payload.len() as u32].into_boxed_slice();

    let geo_keys = cogzilla_tiff::GeoKeys {
        model_type: Some(1),
        projected_cs_type: Some(3857),
        ..cogzilla_tiff::GeoKeys::default()
    };
    let index = cogzilla_tiff::CogIndex {
        byte_order: cogzilla_tiff::ByteOrder::Little,
        is_bigtiff: false,
        is_georeferenced: true,
        has_geo_transform: true,
        has_rpc: false,
        rpc: None,
        main_ifd_offset: 8,
        ifd_offsets: vec![8],
        gcp_residual_px: None,
        geo_keys,
        nodata: None,
        nodata_f64: None,
        nodata_i64: None,
        nodata_u64: None,
        nodata_raw: None,
        scales: vec![1.0; 3],
        offsets: vec![0.0; 3],
        scales_f64: vec![1.0; 3],
        offsets_f64: vec![0.0; 3],
        band_metadata: vec![Vec::new(); 3],
        band_descriptions: vec![String::new(); 3],
        color_map: None,
        ifds: vec![ifd].into(),
    };
    let store = cogzilla_io::MemoryByteStore::new();
    store.insert("mem://passthrough.tif", payload.to_vec());
    let cog = OpenedCog::from_index(999_999, "mem://passthrough.tif", index);

    let engine = TilerContext::new(store, 16 * 1024 * 1024);
    let style = crate::plan::RenderStyle::Rgb {
        bands_1based: [1, 2, 3],
        rescale_min: [0.0, 0.0, 0.0],
        rescale_max: [255.0, 255.0, 255.0],
    };
    let req = TileDispatch {
        tile,
        tile_size: 256,
        style: &style,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::Jpeg { quality: 85 },
        unscale: false,
    };
    let (out, path) = engine
        .render_tile_style_with_ortho_and_path(&cog, req, &crate::ortho::OrthoOptions::default())
        .await
        .unwrap();
    assert_eq!(path, crate::plan::RenderPath::Passthrough);
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(out.as_ref(), payload);
    assert_eq!(engine.stats.passthrough_hits.load(Ordering::Relaxed), 1);
    assert_eq!(engine.block_cache.hits.load(Ordering::Relaxed), 0);
    assert_eq!(engine.block_cache.misses.load(Ordering::Relaxed), 0);
}

#[test]
fn tile_fetch_range_for_plan_pads_large_footprint() {
    // Construct a Separable1D plan spanning u in [260..=4340] across 256 samples (sx = 16.0).
    // Tile width = 256: u=260 is 4 px inside tile 1, so half-footprint = 8 px reaches into tile 0!
    let mut u = [0.0f32; 256];
    let mut v = [0.0f32; 256];
    for i in 0..256 {
        u[i] = 260.0 + (i as f32) * 16.0;
        v[i] = 260.0 + (i as f32) * 16.0;
    }
    let plan = CoordPlan::Separable1D {
        u: Box::new(u),
        v: Box::new(v),
        src_min_col: 260,
        src_max_col: 4341,
        src_min_row: 260,
        src_max_row: 4341,
        all_in_bounds: true,
    };
    let ifd = make_aligned_ifd(TileCoord { z: 8, x: 0, y: 0 }, Compression::None, 256, 32, 32);
    let (tx0, _tx1, ty0, _ty1) =
        tile_fetch_range_for_plan(&plan, ResampleMode::Average, 0, &ifd);
    assert_eq!(tx0, 0, "footprint sx=16 at u=260 must fetch left neighbor tile 0");
    assert_eq!(ty0, 0, "footprint sy=16 at v=260 must fetch top neighbor tile 0");

    // TPI radius=16 at scale=2.0 reaches ceil(16*2.0)+1 = 33 source pixels across tile edge u=265 -> tile 0.
    let mut u2 = [0.0f32; 256];
    let mut v2 = [0.0f32; 256];
    for i in 0..256 {
        u2[i] = 265.0 + (i as f32) * 2.0;
        v2[i] = 265.0 + (i as f32) * 2.0;
    }
    let plan2 = CoordPlan::Separable1D {
        u: Box::new(u2),
        v: Box::new(v2),
        src_min_col: 265,
        src_max_col: 777,
        src_min_row: 265,
        src_max_row: 777,
        all_in_bounds: true,
    };
    let (tpi_tx0, _, tpi_ty0, _) =
        tile_fetch_range_for_plan(&plan2, ResampleMode::Bilinear, 16, &ifd);
    assert_eq!(tpi_tx0, 0, "TPI r=16 scale=2.0 at u=265 must fetch left neighbor tile 0");
    assert_eq!(tpi_ty0, 0, "TPI r=16 scale=2.0 at v=265 must fetch top neighbor tile 0");
}

#[test]
fn value_bands_covers_custom_expr_and_terrain() {
    let p = cogzilla_kernel::ExprProgram::compile("b1").unwrap();
    assert_eq!(
        crate::plan::RenderStyle::ExprRgb {
            progs: [p.clone(), p.clone(), p.clone()],
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
        }
        .output_bands(),
        3
    );
    assert_eq!(
        crate::plan::RenderStyle::ExprMulti {
            progs: vec![p.clone(), p.clone(), p.clone(), p.clone()],
        }
        .output_bands(),
        4
    );
    assert_eq!(
        crate::plan::RenderStyle::Terrain {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Terrarium { nodata_height: None },
            math: None,
        }
        .output_bands(),
        3
    );
    assert_eq!(
        crate::plan::RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        }
        .output_bands(),
        2
    );
    assert_eq!(
        crate::plan::RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        }
        .output_bands(),
        1
    );
}

#[test]
fn format_float_tile_handles_raw_f64_and_npy_f64() {
    let raw_f32: Vec<u8> = [1.5f32, -2.0, 0.25, f32::NAN]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let raw64 = format_float_tile(Bytes::from(raw_f32.clone()), 1, 2, OutputFormat::RawF64);
    assert_eq!(raw64.len(), 4 * 8);
    let vals: Vec<f64> = raw64
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals[0], 1.5);
    assert_eq!(vals[1], -2.0);
    assert_eq!(vals[2], 0.25);
    assert!(vals[3].is_nan());

    let npy64 = format_float_tile(Bytes::from(raw_f32), 1, 2, OutputFormat::NpyF64);
    assert_eq!(&npy64[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([npy64[8], npy64[9]]) as usize;
    let hdr = std::str::from_utf8(&npy64[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("<f8"), "expected float64 dtype, got {hdr}");
    assert!(hdr.contains("(2, 2, 2)"), "expected (band+mask, 2, 2), got {hdr}");
}

#[test]
fn tolerate_asset_failure_surfaces_fatal_and_absorbs_non_fatal() {
    use crate::tolerate_asset_failure;
    let forbidden = TilerError::Io(IoError::Forbidden("https://blocked.example/a.tif".into()));
    assert!(forbidden.is_fatal());
    assert!(tolerate_asset_failure::<u32>(Err(forbidden)).is_err());

    let shared_forbidden = TilerError::Io(IoError::Shared(Arc::new(IoError::Forbidden(
        "https://blocked.example/b.tif".into(),
    ))));
    assert!(shared_forbidden.is_fatal());
    assert!(tolerate_asset_failure::<u32>(Err(shared_forbidden)).is_err());

    let transient = TilerError::Io(IoError::HttpStatus {
        status: 503,
        url: "https://ok.example/a.tif".into(),
    });
    assert!(!transient.is_fatal());
    assert_eq!(tolerate_asset_failure::<u32>(Err(transient)).unwrap(), None);
    assert_eq!(tolerate_asset_failure(Ok(42u32)).unwrap(), Some(42));
}

#[test]
fn resolve_dem_algorithm_and_pixel_size_uses_ground_meters_at_high_latitude() {
    // z=8, x=137, y=73 is ~60.5°N where cos(lat) ≈ 0.49, so ground metres ≈ 0.5× Web Mercator metres.
    let tile = TileCoord { z: 8, x: 137, y: 73 };
    let (bx0, _, bx1, _) = tile_bounds_3857(tile);
    let merc_px = (bx1 - bx0) / 256.0;
    let ground_px = cogzilla_proj::tile_ground_dxy_3857(tile, 256).0 as f32;
    assert!(
        ground_px < (merc_px as f32) * 0.55,
        "expected ~2x Mercator distortion at ~60°N: ground={ground_px}, merc={merc_px}"
    );

    // Algorithms with uses_ground_meters() == true must resolve to ground metres.
    for alg in [
        cogzilla_kernel::DemAlgorithm::Curvature {
            kind: cogzilla_kernel::CurvatureKind::Mean,
            z_factor: 1.0,
        },
        cogzilla_kernel::DemAlgorithm::Svf {
            directions: 8,
            radius: 16,
            z_factor: 1.0,
        },
        cogzilla_kernel::DemAlgorithm::Shadows {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            radius: 16,
            z_factor: 1.0,
            penumbra_deg: 0.0,
        },
    ] {
        let (resolved, px) =
            super::render::resolve_dem_algorithm_and_pixel_size(alg, tile, 256, merc_px);
        assert!(resolved.uses_ground_meters());
        assert_eq!(px, ground_px);
    }

    // Web Mercator-native algorithms retain the Web Mercator pixel size.
    for alg in [
        cogzilla_kernel::DemAlgorithm::Slope { z_factor: 1.0 },
        cogzilla_kernel::DemAlgorithm::Hillshade {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
        },
    ] {
        let (resolved, px) =
            super::render::resolve_dem_algorithm_and_pixel_size(alg, tile, 256, merc_px);
        assert!(!resolved.uses_ground_meters());
        assert_eq!(px, merc_px as f32);
    }
}

/// Build an in-memory 3×3-tile Float32 EPSG:3857 DEM COG centered on `tile` (which sits at
/// internal tile `(1, 1)` with full neighbor tiles on all four sides for DEM stencils).
fn make_synthetic_dem_cog(
    tile: TileCoord,
) -> (cogzilla_io::MemoryByteStore, OpenedCog) {
    let mut ifd = make_aligned_ifd(tile, Compression::None, 256, 3, 3);
    ifd.sample_type = SampleType::Float32;
    ifd.samples_per_pixel = 1;
    ifd.photometric = 1;

    let tile_pixels = 256usize * 256usize;
    let tile_bytes = tile_pixels * 4;
    let mut raw = Vec::with_capacity(9 * tile_bytes);
    let mut offsets = Vec::with_capacity(9);
    let mut byte_counts = Vec::with_capacity(9);

    let cx = 384.0f32;
    let cy = 384.0f32;
    for ty in 0..3u32 {
        for tx in 0..3u32 {
            offsets.push(raw.len() as u64);
            byte_counts.push(tile_bytes as u32);
            for py in 0..256u32 {
                let gy = (ty * 256 + py) as f32;
                for px in 0..256u32 {
                    let gx = (tx * 256 + px) as f32;
                    // Smooth quadratic bowl + linear ramp: non-zero first & second derivatives.
                    let dx = gx - cx;
                    let dy = gy - cy;
                    let elev = 500.0 + 0.12 * (dx * dx + dy * dy) + 12.0 * dx - 8.0 * dy;
                    raw.extend_from_slice(&elev.to_le_bytes());
                }
            }
        }
    }
    ifd.tile_offsets = offsets.into_boxed_slice();
    ifd.tile_byte_counts = byte_counts.into_boxed_slice();

    let geo_keys = cogzilla_tiff::GeoKeys {
        model_type: Some(1),
        projected_cs_type: Some(3857),
        ..cogzilla_tiff::GeoKeys::default()
    };
    let index = cogzilla_tiff::CogIndex {
        byte_order: cogzilla_tiff::ByteOrder::Little,
        is_bigtiff: false,
        is_georeferenced: true,
        has_geo_transform: true,
        has_rpc: false,
        rpc: None,
        main_ifd_offset: 8,
        ifd_offsets: vec![8],
        gcp_residual_px: None,
        geo_keys,
        nodata: None,
        nodata_f64: None,
        nodata_i64: None,
        nodata_u64: None,
        nodata_raw: None,
        scales: vec![1.0],
        offsets: vec![0.0],
        scales_f64: vec![1.0],
        offsets_f64: vec![0.0],
        band_metadata: vec![Vec::new()],
        band_descriptions: vec![String::new()],
        color_map: None,
        ifds: vec![ifd].into(),
    };
    let store = cogzilla_io::MemoryByteStore::new();
    store.insert("mem://high_lat_dem.tif", raw);
    let cog = OpenedCog::from_index(917_001, "mem://high_lat_dem.tif", index);
    (store, cog)
}

fn make_gpu_forced_ctx(
    store: cogzilla_io::MemoryByteStore,
    cache_bytes: usize,
) -> TilerContext<cogzilla_io::MemoryByteStore> {
    let ctx = TilerContext::new(store, cache_bytes);
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    let ctx = {
        let mut ctx = ctx;
        if ctx.gpu.is_none() && cogzilla_gpu::gpu_required_by_env() {
            panic!(
                "COGZILLA_REQUIRE_GPU is set, but TilerContext::new initialized without a GPU adapter"
            );
        }
        if let Some(gpu_arc) = ctx.gpu.take()
            && let Ok(mut backend) = Arc::try_unwrap(gpu_arc)
        {
            backend.policy.override_mode = cogzilla_gpu::PolicyOverride::Always;
            ctx.gpu = Some(Arc::new(backend));
        }
        ctx
    };
    ctx
}

#[tokio::test]
async fn dem_with_expr_gpu_cpu_parity_at_high_latitude() {
    // ~60.5°N where Web Mercator metres differ from ground metres by ~2x.
    let tile = TileCoord { z: 8, x: 137, y: 73 };
    let (store, cog) = make_synthetic_dem_cog(tile);

    let gpu_ctx = make_gpu_forced_ctx(store.clone(), 16 * 1024 * 1024);
    let mut cpu_ctx = TilerContext::new(store, 16 * 1024 * 1024);
    cpu_ctx.gpu = None;

    let prog = cogzilla_kernel::ExprProgram::compile("b1").unwrap();
    let cases = [
        (
            "curvature_mean",
            cogzilla_kernel::DemAlgorithm::Curvature {
                kind: cogzilla_kernel::CurvatureKind::Mean,
                z_factor: 1.0,
            },
            (-1.0e-5f32, 1.0e-5f32),
        ),
        (
            "slope",
            cogzilla_kernel::DemAlgorithm::Slope { z_factor: 1.0 },
            (0.0f32, 90.0f32),
        ),
        (
            "hillshade",
            cogzilla_kernel::DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            (0.0f32, 255.0f32),
        ),
    ];

    for (label, algorithm, rescale) in cases {
        let style = crate::plan::RenderStyle::Dem {
            band_1based: 1,
            algorithm,
            rescale,
            colormap: ColormapName::Grayscale,
            math: Some(prog.clone()),
        };
        let req = TileDispatch {
            tile,
            tile_size: 256,
            style: &style,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::RawRgba,
            unscale: false,
        };

        let (cpu_bytes, cpu_path) = cpu_ctx
            .render_tile_style_with_ortho_and_path(&cog, req, &crate::ortho::OrthoOptions::default())
            .await
            .unwrap();
        assert_eq!(cpu_path, crate::plan::RenderPath::FusedCpu);
        assert_eq!(cpu_bytes.len(), 256 * 256 * 4);

        // Verify the test signal is non-degenerate (not saturated to a single value).
        let r_min = cpu_bytes.chunks_exact(4).map(|p| p[0]).min().unwrap();
        let r_max = cpu_bytes.chunks_exact(4).map(|p| p[0]).max().unwrap();
        assert!(
            r_max > r_min || (r_min > 10 && r_max < 245),
            "{label}: expected informative mid-range signal, got [{r_min}, {r_max}]"
        );

        // Gracefully skip GPU parity check when built without `--features gpu` or no adapter exists.
        if gpu_ctx.gpu.is_none() {
            continue;
        }

        let (gpu_bytes, gpu_path) = gpu_ctx
            .render_tile_style_with_ortho_and_path(&cog, req, &crate::ortho::OrthoOptions::default())
            .await
            .unwrap();
        assert_eq!(
            gpu_path,
            crate::plan::RenderPath::Gpu,
            "{label}: expected GPU dispatch for Dem+expr"
        );
        assert_eq!(gpu_bytes.len(), cpu_bytes.len());

        let max_diff = gpu_bytes
            .iter()
            .zip(cpu_bytes.iter())
            .map(|(&g, &c)| g.abs_diff(c))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "{label}: GPU vs CPU max RGBA diff {max_diff} > 2 at ~60°N with expression=b1"
        );
    }
}

/// Build a minimal classic little-endian EPSG:4326 GeoTIFF with `PhotometricInterpretation = 0`
/// (`MinIsWhite` / `WhiteIsZero`), 1 band, uncompressed, 1 strip covering `[0.0, 0.0, 2.0, 2.0]`.
fn build_miniswhite_geotiff_bytes(bits_per_sample: u16, width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let n_entries: u16 = 12;
    let ifd_end: u32 = 8 + 2 + u32::from(n_entries) * 12 + 4;
    let scale_off = ifd_end;
    let tiepoint_off = scale_off + 24;
    let geokey_off = tiepoint_off + 48;
    let data_off = geokey_off + 24;

    let entries: [(u16, u16, u32, u32); 12] = [
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, u32::from(bits_per_sample)),
        (259, 3, 1, 1), // Compression = None
        (262, 3, 1, 0), // Photometric = MinIsWhite (0)
        (273, 4, 1, data_off),
        (277, 3, 1, 1), // SamplesPerPixel = 1
        (278, 4, 1, height),
        (279, 4, 1, pixels.len() as u32),
        (33550, 12, 3, scale_off),    // ModelPixelScaleTag (3 x f64)
        (33922, 12, 6, tiepoint_off), // ModelTiepointTag (6 x f64)
        (34735, 3, 12, geokey_off),   // GeoKeyDirectoryTag (12 x u16)
    ];

    buf.extend_from_slice(&n_entries.to_le_bytes());
    for (tag, typ, cnt, val) in entries {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&typ.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }
    buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

    // ModelPixelScaleTag: 1.0 deg/px in X and Y
    for v in [1.0f64, 1.0, 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    // ModelTiepointTag: pixel (0, 0) -> lon 0.0, lat 2.0
    for v in [0.0f64, 0.0, 0.0, 0.0, 2.0, 0.0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    // GeoKeyDirectoryTag: Geographic EPSG:4326
    let geokeys: [u16; 12] = [
        1, 1, 0, 2,    // version 1.1.0, 2 keys
        1024, 0, 1, 2, // GTModelTypeGeoKey = ModelTypeGeographic
        2048, 0, 1, 4326, // GeographicTypeGeoKey = WGS 84
    ];
    for k in geokeys {
        buf.extend_from_slice(&k.to_le_bytes());
    }
    debug_assert_eq!(buf.len() as u32, data_off);
    buf.extend_from_slice(pixels);
    buf
}

fn decode_npy_f32_values(npy: &[u8]) -> Vec<f32> {
    assert!(npy.len() >= 10 && &npy[..6] == b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
    let body = &npy[10 + hdr_len..];
    body.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[tokio::test]
async fn miniswhite_u16_visual_png_inverts_and_npy_preserves_raw_samples() {
    // Issue #1274: 2x2 16-bit MinIsWhite GeoTIFF with [[0, 65535], [16384, 49151]].
    let samples: [u16; 4] = [0, 65_535, 16_384, 49_151];
    let mut pixel_bytes = Vec::with_capacity(8);
    for s in samples {
        pixel_bytes.extend_from_slice(&s.to_le_bytes());
    }
    let tif_bytes = build_miniswhite_geotiff_bytes(16, 2, 2, &pixel_bytes);
    let index = cogzilla_tiff::parse_cog(&tif_bytes).expect("parse 16-bit MinIsWhite GeoTIFF");
    assert_eq!(index.full_res().photometric, 0);
    assert_eq!(index.full_res().sample_type, SampleType::Uint16);
    assert!(index.color_map.is_none());

    let store = cogzilla_io::MemoryByteStore::new();
    store.insert("mem://miniswhite_u16.tif", tif_bytes);
    let cog = Arc::new(OpenedCog::from_index(127_416, "mem://miniswhite_u16.tif", index));
    let mut cpu_ctx = TilerContext::new(store.clone(), 8 * 1024 * 1024);
    cpu_ctx.gpu = None;

    let style = crate::plan::RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 65_535.0),
        colormap: ColormapName::Grayscale,
    };

    // Output format selection: visual .png must NOT route through RawF32 16-bit BlackIsZero PNG,
    // while .tif and .npy still take raw numeric formats.
    let q_default = crate::output::select::OutputInputs {
        unscale: false,
        has_rescale: false,
        colormap_explicit: false,
        has_custom_colormap: false,
        has_color_formula: false,
        is_shown: false,
        algorithm: None,
        has_expr_raw: false,
        buffer: 0.0,
        resample: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        return_mask: false,
        has_embedded_palette: false,
    };
    assert_eq!(
        crate::output::select::render_output_format(
            OutputFormat::Png,
            "image/png",
            &q_default,
            Some(&cog),
            &style,
            SampleType::Uint16,
            true,
        ),
        OutputFormat::Png
    );
    assert_eq!(
        crate::output::select::render_output_format(
            OutputFormat::RawF32,
            crate::output::select::GEOTIFF_CONTENT_TYPE,
            &q_default,
            Some(&cog),
            &style,
            SampleType::Uint16,
            true,
        ),
        OutputFormat::RawF32
    );
    assert_eq!(
        crate::output::select::render_output_format(
            OutputFormat::Npy,
            "application/x-binary",
            &q_default,
            Some(&cog),
            &style,
            SampleType::Uint16,
            true,
        ),
        OutputFormat::Npy
    );

    // 1. Visual PNG preview (matches /cog/preview/2x2.png?resampling=nearest&return_mask=false).
    let png = crate::bbox::render_crs_bbox_style_with_ortho(
        &cpu_ctx,
        std::slice::from_ref(&cog),
        [0.0, 0.0, 2.0, 2.0],
        &CrsModel::Geographic,
        2,
        2,
        None,
        &style,
        ResampleMode::Nearest,
        OutputFormat::Png,
        None,
        None,
        None,
        false,
        false,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
    .expect("render 16-bit MinIsWhite PNG");
    let (w, h, rgba) = cogzilla_codec::png::decode_png_rgba(&png).expect("decode PNG");
    assert_eq!((w, h), (2, 2));
    // Pixel (0,0)=0 -> white (255), (1,0)=65535 -> black (0),
    // (0,1)=16384 -> lighter gray (~191), (1,1)=49151 -> darker gray (~63-64).
    let grays: Vec<u8> = rgba.chunks_exact(4).map(|p| p[0]).collect();
    assert_eq!(grays[0], 255, "0 must render white, got {grays:?}");
    assert_eq!(grays[1], 0, "65535 must render black, got {grays:?}");
    assert!(
        (190..=192).contains(&grays[2]),
        "16384 must render ~191, got {grays:?}"
    );
    assert!(
        (63..=64).contains(&grays[3]),
        "49151 must render ~63-64, got {grays:?}"
    );
    // R == G == B for grayscale pixels.
    for px in rgba.chunks_exact(4) {
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
        assert_eq!(px[3], 255);
    }

    // 2. GPU vs CPU parity (when built with --features gpu and an adapter is present).
    let gpu_ctx = make_gpu_forced_ctx(store, 8 * 1024 * 1024);
    if gpu_ctx.gpu.is_some() {
        let gpu_png = crate::bbox::render_crs_bbox_style_with_ortho(
            &gpu_ctx,
            std::slice::from_ref(&cog),
            [0.0, 0.0, 2.0, 2.0],
            &CrsModel::Geographic,
            2,
            2,
            None,
            &style,
            ResampleMode::Nearest,
            OutputFormat::Png,
            None,
            None,
            None,
            false,
            false,
            &crate::ortho::OrthoOptions::default(),
        )
        .await
        .expect("GPU render 16-bit MinIsWhite PNG");
        let (_, _, gpu_rgba) = cogzilla_codec::png::decode_png_rgba(&gpu_png).expect("decode GPU PNG");
        assert_eq!(gpu_rgba, rgba, "GPU and CPU 16-bit MinIsWhite renders must match");
    }

    // 3. Raw .npy read must preserve exact stored samples [0, 65535, 16384, 49151] (#627).
    let npy = crate::bbox::render_crs_bbox_style_with_ortho(
        &cpu_ctx,
        std::slice::from_ref(&cog),
        [0.0, 0.0, 2.0, 2.0],
        &CrsModel::Geographic,
        2,
        2,
        None,
        &style,
        ResampleMode::Nearest,
        OutputFormat::Npy,
        None,
        None,
        None,
        false,
        false,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
    .expect("render 16-bit MinIsWhite NPY");
    let npy_vals = decode_npy_f32_values(&npy);
    assert_eq!(npy_vals, vec![0.0, 65_535.0, 16_384.0, 49_151.0]);

    // 4. Explicit user rescale or non-grayscale colormap must NOT be auto-inverted.
    assert_eq!(
        crate::output::select::apply_miniswhite_visual_rescale(
            &cog,
            (1000.0, 5000.0),
            ColormapName::Grayscale,
            OutputFormat::Png,
            false,
        ),
        (1000.0, 5000.0)
    );
    assert_eq!(
        crate::output::select::apply_miniswhite_visual_rescale(
            &cog,
            (0.0, 65_535.0),
            ColormapName::Viridis,
            OutputFormat::Png,
            false,
        ),
        (0.0, 65_535.0)
    );
}

#[tokio::test]
async fn miniswhite_u8_control_fixture_maps_zero_white_and_255_black() {
    let pixel_bytes: [u8; 4] = [0, 255, 255, 0];
    let tif_bytes = build_miniswhite_geotiff_bytes(8, 2, 2, &pixel_bytes);
    let index = cogzilla_tiff::parse_cog(&tif_bytes).expect("parse 8-bit MinIsWhite GeoTIFF");
    assert_eq!(index.full_res().photometric, 0);
    assert_eq!(index.full_res().sample_type, SampleType::Uint8);
    let pal = index
        .color_map
        .clone()
        .expect("8-bit MinIsWhite should synthesize inverted 256-entry palette");
    let custom_lut = cogzilla_kernel::CustomColormap::from_rgba_palette(&pal);

    let store = cogzilla_io::MemoryByteStore::new();
    store.insert("mem://miniswhite_u8.tif", tif_bytes);
    let cog = Arc::new(OpenedCog::from_index(127_408, "mem://miniswhite_u8.tif", index));
    let mut cpu_ctx = TilerContext::new(store, 8 * 1024 * 1024);
    cpu_ctx.gpu = None;

    let style = crate::plan::RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };

    let png = crate::bbox::render_crs_bbox_style_with_ortho(
        &cpu_ctx,
        std::slice::from_ref(&cog),
        [0.0, 0.0, 2.0, 2.0],
        &CrsModel::Geographic,
        2,
        2,
        None,
        &style,
        ResampleMode::Nearest,
        OutputFormat::Png,
        None,
        Some(&custom_lut),
        None,
        false,
        false,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
    .expect("render 8-bit MinIsWhite PNG");
    let (w, h, rgba) = cogzilla_codec::png::decode_png_rgba(&png).expect("decode 8-bit PNG");
    assert_eq!((w, h), (2, 2));
    let grays: Vec<u8> = rgba.chunks_exact(4).map(|p| p[0]).collect();
    assert_eq!(grays, vec![255, 0, 0, 255]);

    let npy = crate::bbox::render_crs_bbox_style_with_ortho(
        &cpu_ctx,
        std::slice::from_ref(&cog),
        [0.0, 0.0, 2.0, 2.0],
        &CrsModel::Geographic,
        2,
        2,
        None,
        &style,
        ResampleMode::Nearest,
        OutputFormat::Npy,
        None,
        Some(&custom_lut),
        None,
        false,
        false,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
    .expect("render 8-bit MinIsWhite NPY");
    let npy_vals = decode_npy_f32_values(&npy);
    assert_eq!(npy_vals, vec![0.0, 255.0, 255.0, 0.0]);
}

fn build_two_page_geotiff_u8(
    page0_dim: u32,
    page0_val: u8,
    page1_dim: u32,
    page1_val: u8,
    page1_subfile_type: Option<u32>,
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());

    let pages = [
        (page0_dim, page0_val, None, true),
        (page1_dim, page1_val, page1_subfile_type, false),
    ];
    let mut prev_next_pos: Option<usize> = None;

    for (idx, (dim, val, subfile_type, write_geo)) in pages.into_iter().enumerate() {
        if buf.len() % 2 == 1 {
            buf.push(0);
        }
        let n_bytes = (dim as usize) * (dim as usize);
        let data_off = buf.len() as u32;
        buf.extend(std::iter::repeat_n(val, n_bytes));

        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (256, 4, 1, dim),
            (257, 4, 1, dim),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (277, 3, 1, 1),
            (284, 3, 1, 1),
            (322, 4, 1, dim),
            (323, 4, 1, dim),
            (324, 4, 1, data_off),
            (325, 4, 1, n_bytes as u32),
            (339, 3, 1, 1),
        ];
        if let Some(st) = subfile_type {
            entries.push((254, 4, 1, st));
        }
        if write_geo {
            let scale_off = buf.len() as u32;
            let sx = 1.0 / (dim as f64);
            for v in [sx, sx, 0.0_f64] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let tie_off = buf.len() as u32;
            for v in [0.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let gk_off = buf.len() as u32;
            let gk: [u16; 16] = [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326];
            for v in gk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            entries.push((33550, 12, 3, scale_off));
            entries.push((33922, 12, 6, tie_off));
            entries.push((34735, 3, gk.len() as u32, gk_off));
        }
        entries.sort_by_key(|e| e.0);

        if buf.len() % 2 == 1 {
            buf.push(0);
        }
        let ifd_off = buf.len() as u32;
        if idx == 0 {
            buf[4..8].copy_from_slice(&ifd_off.to_le_bytes());
        } else if let Some(pos) = prev_next_pos {
            buf[pos..pos + 4].copy_from_slice(&ifd_off.to_le_bytes());
        }
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, count, v) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        prev_next_pos = Some(buf.len());
        buf.extend_from_slice(&0u32.to_le_bytes());
    }
    buf
}

#[tokio::test]
async fn multipage_tiff_preview_ignores_extra_page_and_uses_true_overview() {
    let style = crate::plan::RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };

    // Case 1 & 2: Page 1 has NewSubfileType = 0 or absent -> ignored, 0 overviews,
    // reduced 32x32 preview returns page 0's value (100.0).
    for (label, st) in [("explicit_zero", Some(0)), ("absent", None)] {
        let tif = build_two_page_geotiff_u8(256, 100, 64, 200, st);
        let index = cogzilla_tiff::parse_cog(&tif).expect("parse multipage GeoTIFF");
        assert_eq!(index.ifds.len(), 1, "{label}: expected 0 overviews");

        let url = format!("mem://multipage_{label}.tif");
        let store = cogzilla_io::MemoryByteStore::new();
        store.insert(&url, tif);
        let cog = Arc::new(OpenedCog::from_index(1185, &url, index));
        let mut ctx = TilerContext::new(store, 8 * 1024 * 1024);
        ctx.gpu = None;

        let npy = crate::bbox::render_crs_bbox_style_with_ortho(
            &ctx,
            std::slice::from_ref(&cog),
            [0.0, 0.0, 1.0, 1.0],
            &CrsModel::Geographic,
            32,
            32,
            None,
            &style,
            ResampleMode::Nearest,
            OutputFormat::Npy,
            None,
            None,
            None,
            false,
            false,
            &crate::ortho::OrthoOptions::default(),
        )
        .await
        .expect("render reduced preview");
        let vals = decode_npy_f32_values(&npy);
        assert_eq!(vals.len(), 32 * 32);
        assert!(
            vals.iter().all(|&v| v == 100.0),
            "{label}: expected all 100.0 from page 0, got {:?}",
            &vals[..4]
        );
    }

    // Positive control: Page 1 has NewSubfileType = 1 (reduced-resolution overview) ->
    // 1 overview reported, reduced 32x32 preview uses the overview and returns 200.0.
    let tif_ovr = build_two_page_geotiff_u8(256, 100, 64, 200, Some(1));
    let index_ovr = cogzilla_tiff::parse_cog(&tif_ovr).expect("parse COG with overview");
    assert_eq!(index_ovr.ifds.len(), 2, "expected 1 overview");

    let store = cogzilla_io::MemoryByteStore::new();
    store.insert("mem://multipage_ovr.tif", tif_ovr);
    let cog = Arc::new(OpenedCog::from_index(1186, "mem://multipage_ovr.tif", index_ovr));
    let mut ctx = TilerContext::new(store, 8 * 1024 * 1024);
    ctx.gpu = None;

    let npy = crate::bbox::render_crs_bbox_style_with_ortho(
        &ctx,
        std::slice::from_ref(&cog),
        [0.0, 0.0, 1.0, 1.0],
        &CrsModel::Geographic,
        32,
        32,
        None,
        &style,
        ResampleMode::Nearest,
        OutputFormat::Npy,
        None,
        None,
        None,
        false,
        false,
        &crate::ortho::OrthoOptions::default(),
    )
    .await
    .expect("render overview preview");
    let vals = decode_npy_f32_values(&npy);
    assert_eq!(vals.len(), 32 * 32);
    assert!(
        vals.iter().all(|&v| v == 200.0),
        "expected all 200.0 from true overview, got {:?}",
        &vals[..4]
    );
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn heavy_cpu_render_with_semaphore_enforces_concurrency_cap() {
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    let sem = Arc::new(tokio::sync::Semaphore::new(1));
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));

    let (entered1_tx, entered1_rx) = tokio::sync::oneshot::channel();
    let (release1_tx, release1_rx) = std::sync::mpsc::channel::<()>();

    let t1 = tokio::spawn({
        let sem = Arc::clone(&sem);
        let in_flight = Arc::clone(&in_flight);
        let max_in_flight = Arc::clone(&max_in_flight);
        async move {
            run_heavy_cpu_render_with_semaphore(&sem, move || {
                let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                max_in_flight.fetch_max(cur, Ordering::SeqCst);
                let _ = entered1_tx.send(());
                release1_rx.recv().expect("release task 1");
                in_flight.fetch_sub(1, Ordering::SeqCst);
                1u32
            })
            .await
        }
    });

    tokio::time::timeout(Duration::from_secs(5), entered1_rx)
        .await
        .expect("task 1 should enter render closure")
        .expect("task 1 entry channel");
    assert_eq!(sem.available_permits(), 0);
    assert_eq!(in_flight.load(Ordering::SeqCst), 1);

    let (entered2_tx, mut entered2_rx) = tokio::sync::oneshot::channel();
    let t2 = tokio::spawn({
        let sem = Arc::clone(&sem);
        let in_flight = Arc::clone(&in_flight);
        let max_in_flight = Arc::clone(&max_in_flight);
        async move {
            run_heavy_cpu_render_with_semaphore(&sem, move || {
                let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                max_in_flight.fetch_max(cur, Ordering::SeqCst);
                let _ = entered2_tx.send(());
                in_flight.fetch_sub(1, Ordering::SeqCst);
                2u32
            })
            .await
        }
    });

    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut entered2_rx)
            .await
            .is_err(),
        "task 2 must wait while task 1 holds the sole semaphore permit"
    );
    assert_eq!(in_flight.load(Ordering::SeqCst), 1);

    release1_tx.send(()).expect("signal task 1 release");

    tokio::time::timeout(Duration::from_secs(5), entered2_rx)
        .await
        .expect("task 2 should enter after task 1 releases permit")
        .expect("task 2 entry channel");

    assert_eq!(t1.await.expect("join task 1"), 1);
    assert_eq!(t2.await.expect("join task 2"), 2);
    assert_eq!(max_in_flight.load(Ordering::SeqCst), 1);
    assert_eq!(in_flight.load(Ordering::SeqCst), 0);
    assert_eq!(sem.available_permits(), 1);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn heavy_cpu_render_with_semaphore_offloads_blocking_work_off_tokio_workers() {
    use std::time::Duration;

    // With `worker_threads = 2` and 2 concurrent synchronously-blocking heavy renders,
    // failing to offload via `block_in_place` would wedge all Tokio worker threads and
    // starve both this test task and any concurrent lightweight async task.
    let sem = Arc::new(tokio::sync::Semaphore::new(2));
    let (entered_tx, mut entered_rx) = tokio::sync::mpsc::unbounded_channel::<u8>();
    let (release1_tx, release1_rx) = std::sync::mpsc::channel::<()>();
    let (release2_tx, release2_rx) = std::sync::mpsc::channel::<()>();

    let t1 = tokio::spawn({
        let sem = Arc::clone(&sem);
        let entered_tx = entered_tx.clone();
        async move {
            run_heavy_cpu_render_with_semaphore(&sem, move || {
                let _ = entered_tx.send(1);
                release1_rx.recv().expect("release heavy task 1");
                101u32
            })
            .await
        }
    });
    let t2 = tokio::spawn({
        let sem = Arc::clone(&sem);
        async move {
            run_heavy_cpu_render_with_semaphore(&sem, move || {
                let _ = entered_tx.send(2);
                release2_rx.recv().expect("release heavy task 2");
                202u32
            })
            .await
        }
    });

    for _ in 0..2 {
        tokio::time::timeout(Duration::from_secs(5), entered_rx.recv())
            .await
            .expect("heavy render should start without deadlocking runtime")
            .expect("entered channel open");
    }
    assert_eq!(sem.available_permits(), 0);
    assert!(!t1.is_finished());
    assert!(!t2.is_finished());

    // A lightweight async task on the same 2-worker runtime must complete immediately
    // while both heavy synchronous renders remain blocked.
    let fast_result = tokio::time::timeout(
        Duration::from_secs(2),
        tokio::spawn(async {
            tokio::task::yield_now().await;
            "healthy"
        }),
    )
    .await
    .expect("lightweight async task must not be starved while heavy renders block")
    .expect("join lightweight task");
    assert_eq!(fast_result, "healthy");
    assert!(!t1.is_finished());
    assert!(!t2.is_finished());

    release1_tx.send(()).expect("unblock heavy task 1");
    release2_tx.send(()).expect("unblock heavy task 2");

    assert_eq!(t1.await.expect("join heavy task 1"), 101);
    assert_eq!(t2.await.expect("join heavy task 2"), 202);
    assert_eq!(sem.available_permits(), 2);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cpu_render_with_semaphore_gates_heavy_and_bypasses_lightweight_renders() {
    use std::time::Duration;

    let sem = Arc::new(tokio::sync::Semaphore::new(1));
    let held = Arc::clone(&sem)
        .acquire_owned()
        .await
        .expect("acquire sole permit");
    assert_eq!(sem.available_permits(), 0);

    // Lightweight renders (<=256 with Nearest or Bilinear) bypass the semaphore even with 0 permits.
    let nearest_val = tokio::time::timeout(
        Duration::from_secs(1),
        run_cpu_render_with_semaphore(&sem, 256, ResampleMode::Nearest, || 11u32),
    )
    .await
    .expect("256 Nearest render must bypass semaphore");
    assert_eq!(nearest_val, 11);

    let bilinear_val = tokio::time::timeout(
        Duration::from_secs(1),
        run_cpu_render_with_semaphore(&sem, 256, ResampleMode::Bilinear, || 22u32),
    )
    .await
    .expect("256 Bilinear render must bypass semaphore");
    assert_eq!(bilinear_val, 22);

    // Heavy renders (size > 256, non-Nearest/Bilinear resample, or unconditional heavy render)
    // must wait for a permit.
    let (done_512_tx, mut done_512_rx) = tokio::sync::oneshot::channel();
    let t_512 = tokio::spawn({
        let sem = Arc::clone(&sem);
        async move {
            let v = run_cpu_render_with_semaphore(&sem, 512, ResampleMode::Nearest, || 512u32).await;
            let _ = done_512_tx.send(v);
        }
    });

    let (done_cubic_tx, mut done_cubic_rx) = tokio::sync::oneshot::channel();
    let t_cubic = tokio::spawn({
        let sem = Arc::clone(&sem);
        async move {
            let v = run_cpu_render_with_semaphore(&sem, 256, ResampleMode::Cubic, || 33u32).await;
            let _ = done_cubic_tx.send(v);
        }
    });

    let (done_heavy_tx, mut done_heavy_rx) = tokio::sync::oneshot::channel();
    let t_heavy = tokio::spawn({
        let sem = Arc::clone(&sem);
        async move {
            let v = run_heavy_cpu_render_with_semaphore(&sem, || 99u32).await;
            let _ = done_heavy_tx.send(v);
        }
    });

    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut done_512_rx)
            .await
            .is_err(),
        "512 Nearest render must wait for semaphore permit"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut done_cubic_rx)
            .await
            .is_err(),
        "256 Cubic render must wait for semaphore permit"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut done_heavy_rx)
            .await
            .is_err(),
        "unconditional heavy render must wait for semaphore permit"
    );

    drop(held);

    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), done_512_rx)
            .await
            .expect("512 render completes after permit release")
            .expect("512 channel"),
        512
    );
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), done_cubic_rx)
            .await
            .expect("Cubic render completes after permit release")
            .expect("Cubic channel"),
        33
    );
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), done_heavy_rx)
            .await
            .expect("heavy render completes after permit release")
            .expect("heavy channel"),
        99
    );

    t_512.await.expect("join 512 task");
    t_cubic.await.expect("join cubic task");
    t_heavy.await.expect("join heavy task");
    assert_eq!(sem.available_permits(), 1);
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn expr_vm_256_nearest_render_acquires_cpu_render_semaphore() {
    use std::time::Duration;

    let tile = TileCoord { z: 12, x: 655, y: 1583 };
    let ifd = make_aligned_ifd(tile, Compression::None, 256, 2, 2);
    let geo_keys = cogzilla_tiff::GeoKeys {
        model_type: Some(1),
        projected_cs_type: Some(3857),
        ..cogzilla_tiff::GeoKeys::default()
    };
    let index = cogzilla_tiff::CogIndex {
        byte_order: cogzilla_tiff::ByteOrder::Little,
        is_bigtiff: false,
        is_georeferenced: true,
        has_geo_transform: true,
        has_rpc: false,
        rpc: None,
        main_ifd_offset: 8,
        ifd_offsets: vec![8],
        gcp_residual_px: None,
        geo_keys,
        nodata: None,
        nodata_f64: None,
        nodata_i64: None,
        nodata_u64: None,
        nodata_raw: None,
        scales: vec![1.0; 3],
        offsets: vec![0.0; 3],
        scales_f64: vec![1.0; 3],
        offsets_f64: vec![0.0; 3],
        band_metadata: vec![Vec::new(); 3],
        band_descriptions: vec![String::new(); 3],
        color_map: None,
        ifds: vec![ifd].into(),
    };
    let store = cogzilla_io::MemoryByteStore::new();
    let cog = Arc::new(OpenedCog::from_index(1546, "mem://expr_vm_gate.tif", index));

    let mut engine = TilerContext::new(store, 8 * 1024 * 1024).with_cpu_render_permits(1);
    engine.gpu = None;
    let engine = Arc::new(engine);

    let held = Arc::clone(engine.cpu_render_semaphore())
        .acquire_owned()
        .await
        .expect("acquire sole cpu render permit");
    assert_eq!(engine.cpu_render_semaphore().available_permits(), 0);

    let (done_tx, mut done_rx) = tokio::sync::oneshot::channel();
    let render_task = tokio::spawn({
        let engine = Arc::clone(&engine);
        let cog = Arc::clone(&cog);
        async move {
            let prog = cogzilla_kernel::ExprProgram::compile("42.0").expect("compile const expr");
            let style = crate::plan::RenderStyle::ExprVm {
                prog,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            };
            let req = TileDispatch {
                tile,
                tile_size: 256,
                style: &style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            };
            let res = engine
                .render_tile_style_with_ortho_and_path(
                    &cog,
                    req,
                    &crate::ortho::OrthoOptions::default(),
                )
                .await;
            let _ = done_tx.send(res);
        }
    });

    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut done_rx)
            .await
            .is_err(),
        "256x256 Nearest expr_vm render must wait for cpu_render_semaphore permit"
    );

    drop(held);

    let (bytes, path) = tokio::time::timeout(Duration::from_secs(5), done_rx)
        .await
        .expect("expr_vm render completes after permit release")
        .expect("render channel")
        .expect("expr_vm render succeeds");
    assert_eq!(path, crate::plan::RenderPath::FusedCpu);
    assert_eq!(bytes.len(), 256 * 256 * 4);
    render_task.await.expect("join render task");
    assert_eq!(engine.cpu_render_semaphore().available_permits(), 1);
}
