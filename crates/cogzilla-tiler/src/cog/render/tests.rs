use std::sync::Arc;
use std::sync::atomic::Ordering;

#[cfg(feature = "expr-vm")]
use crate::ExprProgram;
use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand, DecodedTile};
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{
    ColormapName, ComplexMode, DemAlgorithm, OutputFormat, PansharpenParams, ResampleMode,
    SpectralExpr,
};
use cogzilla_proj::{TileCoord, tile_bounds_3857, tile_ground_dxy_3857};
use cogzilla_raster::{CurvatureKind, SampleType};
use cogzilla_tiff::PlanarConfig;
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
};

use crate::cog::{TileDispatch, TilerContext};
use crate::error::TilerError;
use crate::ortho::OrthoOptions;
use crate::plan::{ContourExtractSpec, RenderPath, RenderStyle, VectorExtractMode};

use super::{BandSourceGrid, FetchedTileBands, resolve_dem_algorithm_and_pixel_size};

fn make_const_bands_cog(w: u32, h: u32, bbox: [f64; 4], band_vals: &[f32]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(band_vals.len() * (w as usize) * (h as usize) * 4);
    for &val in band_vals {
        let bytes = val.to_le_bytes();
        for _ in 0..(w * h) {
            raw.extend_from_slice(&bytes);
        }
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        GeoTiffGridSpec {
            width: w,
            height: h,
            bbox,
            epsg: 4326,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec()
}

async fn open_mem_cog(
    key: &str,
    bytes: Vec<u8>,
) -> (TilerContext<MemoryByteStore>, Arc<cogzilla_io::OpenedCog>) {
    let store = MemoryByteStore::new();
    store.insert(key, bytes);
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(key).await.expect("open synthetic COG");
    (ctx, cog)
}

fn make_decoded_band(val: f32) -> DecodedBand {
    let mut slab = AlignedF32Slab::new_uninit(16);
    slab.as_mut_slice().fill(val);
    DecodedBand {
        data: BandData::F32(slab),
        width: 4,
        height: 4,
        stats: BlockStats {
            all_nodata: val.is_nan(),
            no_nodata: !val.is_nan(),
            min: val,
            max: val,
        },
    }
}

#[test]
fn resolve_dem_algorithm_and_pixel_size_distinguishes_ground_vs_mercator() {
    // High-latitude tile (~66°N) where cos(lat) shrinks ground spacing significantly.
    let tile = TileCoord::new(4, 8, 2);
    let tile_size = 256u32;
    let [bx0, _, bx1, _] = tile_bounds_3857(tile).to_array();
    let tile_px_m = (bx1 - bx0) / tile_size as f64;
    let expected_ground = tile_ground_dxy_3857(tile, tile_size).0 as f32;
    assert!(
        expected_ground < (tile_px_m as f32) * 0.6,
        "expected high-latitude ground spacing ({expected_ground}) << mercator ({tile_px_m})"
    );

    // Web Mercator-native algorithms keep tile_pixel_size_m.
    let (alg, px_m) = resolve_dem_algorithm_and_pixel_size(
        DemAlgorithm::Slope { z_factor: 1.0 },
        tile,
        tile_size,
        tile_px_m,
    );
    assert_eq!(alg, DemAlgorithm::Slope { z_factor: 1.0 });
    assert!((px_m - tile_px_m as f32).abs() < 1e-3);

    let (_, sr_plain_px) = resolve_dem_algorithm_and_pixel_size(
        DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.5,
            multidirectional: false,
            cast_shadows: false,
            ambient_svf: 0.0,
            shadow_radius: 4,
            penumbra_deg: 0.0,
        },
        tile,
        tile_size,
        tile_px_m,
    );
    assert!((sr_plain_px - tile_px_m as f32).abs() < 1e-3);

    // Ground-metre algorithms use tile_ground_dxy_3857.
    for metric_alg in [
        DemAlgorithm::Curvature {
            kind: CurvatureKind::Mean,
            z_factor: 1.0,
        },
        DemAlgorithm::Svf {
            radius: 4,
            directions: 8,
            z_factor: 1.0,
        },
        DemAlgorithm::Shadows {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            radius: 4,
            z_factor: 1.0,
            penumbra_deg: 0.0,
        },
        DemAlgorithm::ShadedRelief {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
            blend_intensity: 0.5,
            multidirectional: false,
            cast_shadows: true,
            ambient_svf: 0.0,
            shadow_radius: 4,
            penumbra_deg: 0.0,
        },
    ] {
        let (_, m_px) =
            resolve_dem_algorithm_and_pixel_size(metric_alg, tile, tile_size, tile_px_m);
        assert!(
            (m_px - expected_ground).abs() < 1e-3,
            "expected ground meters {expected_ground} for {metric_alg:?}, got {m_px}"
        );
    }

    // World-space TPI radius_m uses ground metres at the tile latitude.
    let (resolved_tpi, tpi_px) = resolve_dem_algorithm_and_pixel_size(
        DemAlgorithm::Tpi {
            radius: 1,
            radius_m: Some((expected_ground * 5.0) as f32),
            normalize: false,
        },
        tile,
        tile_size,
        tile_px_m,
    );
    assert!(
        (tpi_px - expected_ground).abs() < 1e-3,
        "expected ground meters {expected_ground} for TPI radius_m, got {tpi_px}"
    );
    assert_eq!(
        resolved_tpi,
        DemAlgorithm::Tpi {
            radius: 5,
            radius_m: None,
            normalize: false,
        }
    );
}

#[tokio::test]
async fn fetched_tile_bands_chunky_planar_refs_and_unscale_sources() {
    let bytes = make_const_bands_cog(4, 4, [0.0, 0.0, 4.0, 4.0], &[1.0, 2.0]);
    let (ctx, cog_arc) = open_mem_cog("mem://scale_test.tif", bytes).await;
    drop(ctx);
    let mut cog = Arc::try_unwrap(cog_arc).expect("sole OpenedCog owner after dropping ctx");
    let mut idx = (*cog.index).clone();
    idx.scales = vec![2.5]; // only band 0 has explicit scale/offset; band 1 falls back to (1, 0)
    idx.offsets = vec![10.0];
    cog.index = Arc::new(idx);

    // Chunky: 2 tiles (first present with 2 bands, second missing/None), requesting b0=[1, 0, 5]
    let chunky_tile = Arc::new(DecodedTile {
        bands: vec![make_decoded_band(4.0), make_decoded_band(9.0)],
    });
    let chunky = FetchedTileBands {
        tiles: vec![Some(chunky_tile), None],
        planar: PlanarConfig::Chunky,
        grid_len: 2,
        b0: vec![1, 0, 5],
        plane_slots: Vec::new(),
    };
    let refs = chunky.band_refs();
    assert_eq!(refs.len(), 3);
    assert!(refs[0][0].is_some() && refs[0][1].is_none());
    assert!(refs[1][0].is_some() && refs[1][1].is_none());
    assert!(refs[2][0].is_none() && refs[2][1].is_none());

    let grid = BandSourceGrid {
        ifd: &cog.index.ifds[0],
        tx0: 0,
        ty0: 0,
        grid_w: 2,
        grid_h: 1,
        cog: &cog,
    };
    // apply_unscale = false -> raw values (band 1 = 9.0, band 0 = 4.0)
    let raw_srcs = chunky.band_sources(grid, &refs, false, Default::default());
    assert_eq!(raw_srcs.len(), 3);
    assert!((raw_srcs[0].sample_checked(0, 0) - 9.0).abs() < 1e-5);
    assert!((raw_srcs[1].sample_checked(0, 0) - 4.0).abs() < 1e-5);

    // apply_unscale = true -> band 0 gets 4.0 * 2.5 + 10.0 = 20.0; band 1 falls back to (1.0, 0.0)
    let unscaled_srcs = chunky.band_sources(grid, &refs, true, Default::default());
    assert!((unscaled_srcs[0].sample_checked(0, 0) - 9.0).abs() < 1e-5);
    assert!((unscaled_srcs[1].sample_checked(0, 0) - 20.0).abs() < 1e-5);

    // Planar: 2 unique planes across grid_len=2, plane_slots=[1, 0, 1]
    let p0_t0 = Arc::new(DecodedTile {
        bands: vec![make_decoded_band(11.0)],
    });
    let p1_t0 = Arc::new(DecodedTile {
        bands: vec![make_decoded_band(22.0)],
    });
    let planar = FetchedTileBands {
        tiles: vec![Some(p0_t0), None, Some(p1_t0), None],
        planar: PlanarConfig::Planar,
        grid_len: 2,
        b0: vec![1, 0, 1],
        plane_slots: vec![1, 0, 1],
    };
    let p_refs = planar.band_refs();
    assert_eq!(p_refs.len(), 3);
    let p_srcs = planar.band_sources(grid, &p_refs, false, Default::default());
    assert!((p_srcs[0].sample_checked(0, 0) - 22.0).abs() < 1e-5);
    assert!((p_srcs[1].sample_checked(0, 0) - 11.0).abs() < 1e-5);
    assert!((p_srcs[2].sample_checked(0, 0) - 22.0).abs() < 1e-5);
}

#[tokio::test]
async fn fetch_tile_bands_validates_band_bounds_and_error_messages() {
    let bytes = make_const_bands_cog(8, 8, [0.0, 0.0, 8.0, 8.0], &[1.0, 2.0]);
    let (ctx, cog) = open_mem_cog("mem://bounds_check.tif", bytes).await;

    // require_nonzero = true rejects band 0 with both message formats
    let err = ctx
        .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[0], true, false)
        .await
        .err()
        .expect("band 0 should fail when require_nonzero=true");
    assert!(
        matches!(&err, TilerError::BadRequest(msg) if msg.contains("band 0 out of range (dataset has 2 bands)")),
        "unexpected error: {err:?}"
    );

    let err = ctx
        .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[0], true, true)
        .await
        .err()
        .expect("expression band b0 should fail when require_nonzero=true");
    assert!(
        matches!(&err, TilerError::BadRequest(msg) if msg.contains("expression band b0 out of range (dataset has 2 bands)")),
        "unexpected error: {err:?}"
    );

    // require_nonzero = false saturates band 0 to index 0
    let ok = ctx
        .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[0], false, false)
        .await
        .expect("band 0 saturates when require_nonzero=false");
    assert_eq!(ok.b0, vec![0]);

    // Out-of-range band 3 (> 2) fails with both formats
    let err = ctx
        .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[3], false, false)
        .await
        .err()
        .expect("band 3 should fail on 2-band dataset");
    assert!(
        matches!(&err, TilerError::BadRequest(msg) if msg.contains("band 3 out of range")),
        "unexpected error: {err:?}"
    );

    let err = ctx
        .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[3], true, true)
        .await
        .err()
        .expect("expression band b3 should fail on 2-band dataset");
    assert!(
        matches!(&err, TilerError::BadRequest(msg) if msg.contains("expression band b3 out of range")),
        "unexpected error: {err:?}"
    );

    // Valid repeated bands succeed with 0-based indices preserved
    let fetched = ctx
        .fetch_tile_bands(&cog, 0, (0, 0, 0, 0), &[2, 1, 2], true, false)
        .await
        .expect("valid repeated bands");
    assert_eq!(fetched.b0, vec![1, 0, 1]);
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn render_tile_sized_out_of_bounds_and_bbox_only_style_errors() {
    let bytes = make_const_bands_cog(16, 16, [0.0, 0.0, 20.0, 20.0], &[10.0, 20.0, 30.0]);
    let (ctx, cog) = open_mem_cog("mem://oob_and_styles.tif", bytes).await;
    let ortho = OrthoOptions::default();

    // Tile completely outside [0, 0, 20, 20] -> short-circuits with empty tile
    let style = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };
    let before = ctx.stats.empty_short_circuits.load(Ordering::Relaxed);
    let (raw, path) = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile: TileCoord::new(4, 0, 0),
                tile_size: 64,
                style: &style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .expect("OOB tile should return empty tile");
    assert_eq!(path, RenderPath::FusedCpu);
    assert_eq!(raw.len(), 64 * 64 * 4);
    assert!(
        raw.chunks_exact(4)
            .all(|c| f32::from_le_bytes(c.try_into().unwrap()).is_nan())
    );
    assert_eq!(
        ctx.stats.empty_short_circuits.load(Ordering::Relaxed),
        before + 1
    );

    // Intersecting tile (z=4, x=8, y=7 covers [0..22.5°, 0..~21.9°]) rejects bbox/vector-only styles
    let prog = ExprProgram::compile("b1").expect("compile b1");
    let unsupported_styles = [
        RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        },
        RenderStyle::ExprMulti {
            progs: vec![prog.clone()],
        },
        RenderStyle::ExprRgb {
            progs: [prog.clone(), prog.clone(), prog.clone()],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        },
        RenderStyle::Pansharpen {
            bands_1based: [1, 2, 3, 1, 0],
            band_count: 4,
            params: PansharpenParams::default(),
            ms_resample: ResampleMode::Bilinear,
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        },
        RenderStyle::Vector {
            band_1based: 1,
            math: None,
            mode: VectorExtractMode::Contours,
            spec: ContourExtractSpec::default(),
            mvt_extent: 4096,
            mvt_buffer: 64,
            corner_lattice: false,
        },
    ];
    for bad_style in &unsupported_styles {
        let err = ctx
            .render_tile_sized_with_ortho::<64>(
                &cog,
                TileDispatch {
                    tile: TileCoord::new(4, 8, 7),
                    tile_size: 64,
                    style: bad_style,
                    resample: ResampleMode::Nearest,
                    format: OutputFormat::RawF32,
                    unscale: false,
                },
                &ortho,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&err, TilerError::BadRequest(m) if m.contains("bbox/vector pipeline")),
            "expected bbox/vector BadRequest for {bad_style:?}, got {err:?}"
        );
    }
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn render_tile_sized_single_rgb_spectral_and_expr_vm() {
    let bytes = make_const_bands_cog(16, 16, [-20.0, -20.0, 25.0, 25.0], &[10.0, 30.0, 50.0]);
    let (ctx, cog) = open_mem_cog("mem://multi_style.tif", bytes).await;
    let ortho = OrthoOptions::default();
    // z=4, x=8, y=7 covers [0..22.5°, 0..~21.9°], completely inside [-20..25°, -20..25°]
    let tile = TileCoord::new(4, 8, 7);
    let center_idx = 32 * 64 + 32;

    // 1. SingleBand (band 2 = 30.0)
    let sb_style = RenderStyle::SingleBand {
        band_1based: 2,
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    };
    let (raw, path) = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &sb_style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .expect("single band render");
    assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
    assert_eq!(raw.len(), 64 * 64 * 4);
    let center_val =
        f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
    assert!((center_val - 30.0).abs() < 1e-4, "got {center_val}");

    // 2. RGB ([1, 2, 3] -> 10.0, 30.0, 50.0 in band-major RawF32)
    let rgb_style = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [100.0; 3],
    };
    let (raw, path) = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &rgb_style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .expect("rgb render");
    assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
    assert_eq!(raw.len(), 3 * 64 * 64 * 4);
    for (band_i, expected) in [10.0f32, 30.0, 50.0].into_iter().enumerate() {
        let off = (band_i * 64 * 64 + center_idx) * 4;
        let v = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        assert!(
            (v - expected).abs() < 1e-4,
            "band {band_i}: got {v}, expected {expected}"
        );
    }

    // 3. Spectral NormalizedDiff on [b2=30, b1=10] -> (30-10)/(30+10) = 0.5
    let spec_style = RenderStyle::Spectral {
        expr: SpectralExpr::NormalizedDiff,
        bands_1based: [2, 1, 1, 1],
        rescale: (-1.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let (raw, path) = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &spec_style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .expect("spectral render");
    assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
    let ndvi = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
    assert!((ndvi - 0.5).abs() < 1e-4, "expected 0.5, got {ndvi}");

    // 4. ExprVm constant (used_bands.is_empty() fast path)
    let const_style = RenderStyle::ExprVm {
        prog: ExprProgram::compile("42.5").expect("const expr"),
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    };
    let (raw, path) = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &const_style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .expect("constant expr render");
    assert_eq!(path, RenderPath::FusedCpu);
    let cval = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
    assert!((cval - 42.5).abs() < 1e-4, "got {cval}");

    // 5. ExprVm with bands: b1 + b3 * 0.5 = 10 + 25 = 35.0
    let expr_style = RenderStyle::ExprVm {
        prog: ExprProgram::compile("b1 + b3 * 0.5").expect("band expr"),
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    };
    let (raw, path) = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &expr_style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .expect("band expr render");
    assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
    let eval = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
    assert!((eval - 35.0).abs() < 1e-4, "got {eval}");

    // 6. ExprVm out-of-range band -> BadRequest
    let bad_expr = RenderStyle::ExprVm {
        prog: ExprProgram::compile("b9").expect("b9 expr"),
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    };
    let err = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &bad_expr,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .unwrap_err();
    assert!(
        matches!(&err, TilerError::BadRequest(m) if m.contains("expression band b9 out of range")),
        "got {err:?}"
    );
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn render_tile_sized_dem_terrain_nodata_and_complex_validation() {
    let bytes = make_const_bands_cog(16, 16, [-20.0, -20.0, 25.0, 25.0], &[100.0]);
    let (ctx, cog) = open_mem_cog("mem://flat_dem.tif", bytes).await;
    let ortho = OrthoOptions::default();
    let tile = TileCoord::new(4, 8, 7);
    let center_idx = 32 * 64 + 32;

    // Flat DEM slope -> 0.0 degrees
    let dem_style = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };
    let (raw, path) = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &dem_style,
                resample: ResampleMode::Bilinear,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .expect("dem slope render");
    assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
    let slope = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
    assert!(
        slope.is_finite() && slope.abs() < 1e-3,
        "expected flat slope 0, got {slope}"
    );

    // DEM with math expression (b1 * 2.0 is still flat -> slope 0.0)
    let dem_math = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: Some(ExprProgram::compile("b1 * 2.0").expect("compile math")),
    };
    let (raw, path) = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &dem_math,
                resample: ResampleMode::Bilinear,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .expect("dem math render");
    assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
    let slope_m = f32::from_le_bytes(raw[center_idx * 4..center_idx * 4 + 4].try_into().unwrap());
    assert!(slope_m.is_finite() && slope_m.abs() < 1e-3, "got {slope_m}");

    // Terrain Terrarium PNG output
    let terrain_style = RenderStyle::Terrain {
        band_1based: 1,
        algorithm: DemAlgorithm::Terrarium {
            nodata_height: None,
        },
        math: None,
    };
    let (png, path) = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &terrain_style,
                resample: ResampleMode::Bilinear,
                format: OutputFormat::Png,
                unscale: false,
            },
            &ortho,
        )
        .await
        .expect("terrain terrarium render");
    assert!(matches!(path, RenderPath::FusedCpu | RenderPath::Gpu));
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"), "expected PNG header");

    // Complex with band_1based = 0 hits require_nonzero validation
    let complex_zero = RenderStyle::Complex {
        band_1based: 0,
        mode: ComplexMode::Amplitude,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    let err = ctx
        .render_tile_sized_with_ortho::<64>(
            &cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &complex_zero,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

    // All-NaN COG increments empty_short_circuits
    let nan_bytes = make_const_bands_cog(16, 16, [-20.0, -20.0, 25.0, 25.0], &[f32::NAN]);
    let (nan_ctx, nan_cog) = open_mem_cog("mem://all_nan.tif", nan_bytes).await;
    let sb_style = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    };
    let before = nan_ctx.stats.empty_short_circuits.load(Ordering::Relaxed);
    let _ = nan_ctx
        .render_tile_sized_with_ortho::<64>(
            &nan_cog,
            TileDispatch {
                tile,
                tile_size: 64,
                style: &sb_style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &ortho,
        )
        .await
        .expect("all-nan render");
    assert_eq!(
        nan_ctx.stats.empty_short_circuits.load(Ordering::Relaxed),
        before + 1
    );
}
