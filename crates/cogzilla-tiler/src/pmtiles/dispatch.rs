//! Fast 256×256 and 512×512 GPU/CPU kernel dispatch for decoded PMTiles terrain and raster tiles.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use cogzilla_codec::{DecodedBand, DecodedTile};
use cogzilla_kernel::{
    ColormapName, OutputFormat, ResampleMode, RgbStyle, SingleBandStyle, render_bandmath1,
    render_bandmath2, render_bandmath3, render_bandmath4, render_dem_algorithm, render_expr_vm,
    render_rgb_bands, render_sar_rgb, render_single_band, render_terrain_tile,
};

use super::build_pmtiles_coord_plan;
use crate::cog::{BandRequest, run_cpu_render_with_semaphore, run_heavy_cpu_render_with_semaphore};
use crate::engine_stats::EngineStats;
use crate::encode::encode_rgba_output;
use crate::error::TilerError;
use crate::gpu::GpuBackend;

/// Tile-grid layout for fixed-size (`N x N`) PMTiles tile rendering.
#[derive(Debug, Clone, Copy)]
pub struct PmTilesGridLayout {
    /// Source tile edge size in pixels.
    pub tile_px: u32,
    /// Unbuffered output tile edge size in pixels.
    pub tile_size: u32,
    /// Border buffer in output pixels.
    pub buffer: f32,
    /// Center-tile X offset in the assembled grid (pixels).
    pub ox: u32,
    /// Center-tile Y offset in the assembled grid (pixels).
    pub oy: u32,
    /// Assembled grid width in tiles.
    pub grid_w: u32,
    /// Assembled grid height in tiles.
    pub grid_h: u32,
}

/// Parameters for [`dispatch_terrain_n`].
#[derive(Debug, Clone, Copy)]
pub struct TerrainDispatchParams<'a> {
    /// Assembled elevation band source.
    pub src: &'a cogzilla_kernel::BandSource<'a>,
    /// Band/DEM/terrain rendering request.
    pub bands: &'a BandRequest,
    /// Tile-grid layout.
    pub layout: PmTilesGridLayout,
    /// Ground or Mercator pixel size in meters.
    pub pixel_size_m: f32,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Encoded output format.
    pub format: OutputFormat,
}

pub async fn dispatch_terrain_n<const N: usize>(
    gpu: Option<&GpuBackend>,
    stats: &EngineStats,
    cpu_render_sem: &tokio::sync::Semaphore,
    params: &TerrainDispatchParams<'_>,
) -> Result<Bytes, TilerError> {
    let TerrainDispatchParams {
        src,
        bands,
        layout: PmTilesGridLayout { tile_px, tile_size, buffer, ox, oy, grid_w, grid_h },
        pixel_size_m,
        resample,
        format,
    } = *params;
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    match bands {
        BandRequest::Dem {
            algorithm,
            rescale,
            colormap,
            ..
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            if let Some(gpu) = gpu
                && let Some(bytes) = gpu
                    .try_render_dem::<N>(
                        None,
                        &plan,
                        src,
                        crate::gpu_types::DemTileParams::isotropic(*algorithm, pixel_size_m),
                        &style,
                    )
                    .await
            {
                stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok(bytes);
            }
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                render_dem_algorithm::<N>(&plan, src, *algorithm, pixel_size_m, &style)
            })
            .await)
        }
        BandRequest::Terrain { algorithm, .. } => {
            if let Some(gpu) = gpu
                && let Some(bytes) = gpu
                    .try_render_terrain::<N>(
                        None,
                        &plan,
                        src,
                        crate::gpu_types::TerrainOutputParams {
                            algorithm: *algorithm,
                            resample,
                            format,
                        },
                    )
                    .await
            {
                stats.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
                return Ok(bytes);
            }
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                render_terrain_tile::<N>(&plan, src, *algorithm, resample, format)
            })
            .await)
        }
        BandRequest::Single {
            rescale, colormap, ..
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || render_single_band::<N>(&plan, src, &style)).await)
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            for &b in &prog.used_bands {
                if b > 1 {
                    return Err(TilerError::BadRequest(format!(
                        "expression references band b{b}, but terrain PMTiles has 1 elevation band"
                    )));
                }
            }
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_heavy_cpu_render_with_semaphore(cpu_render_sem, || {
                render_expr_vm::<N>(&plan, std::slice::from_ref(src), prog, &style, ifd_dims)
            })
            .await)
        }
        _ => Err(TilerError::BadRequest(
            "requested multi-band operation is not supported on 1-band terrain PMTiles".into(),
        )),
    }
}

/// Parameters for [`dispatch_raster_n`].
#[derive(Debug, Clone, Copy)]
pub struct RasterDispatchParams<'a> {
    /// Decoded source tiles in row-major grid order.
    pub grid_tiles: &'a [Option<Arc<DecodedTile>>],
    /// Number of channels per decoded tile.
    pub n_channels: usize,
    /// Band/expression rendering request.
    pub bands: &'a BandRequest,
    /// Tile-grid layout.
    pub layout: PmTilesGridLayout,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Encoded output format.
    pub format: OutputFormat,
}

pub async fn dispatch_raster_n<const N: usize>(
    cpu_render_sem: &tokio::sync::Semaphore,
    params: &RasterDispatchParams<'_>,
) -> Result<Bytes, TilerError> {
    let RasterDispatchParams {
        grid_tiles,
        n_channels,
        bands,
        layout: PmTilesGridLayout { tile_px, tile_size, buffer, ox, oy, grid_w, grid_h },
        resample,
        nodata_override,
        format,
    } = *params;
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    let make_src = |b0: usize| -> Result<Vec<Option<&DecodedBand>>, TilerError> {
        if b0 >= n_channels {
            return Err(TilerError::BadRequest(format!(
                "band {} out of range (PMTiles tile has {n_channels} channels)",
                b0 + 1
            )));
        }
        Ok(grid_tiles
            .iter()
            .map(|opt| opt.as_ref().and_then(|t| t.bands.get(b0)))
            .collect())
    };
    let make_src_1based = |b: u16| -> Result<Vec<Option<&DecodedBand>>, TilerError> {
        if b == 0 || (b as usize) > n_channels {
            return Err(TilerError::BadRequest(format!(
                "band {b} out of range (PMTiles tile has {n_channels} channels)"
            )));
        }
        make_src((b - 1) as usize)
    };
    fn wrap_src<'a>(
        refs: &'a [Option<&'a DecodedBand>],
        grid_w: u32,
        grid_h: u32,
        tile_px: u32,
        nodata_override: Option<f64>,
    ) -> cogzilla_kernel::BandSource<'a> {
        cogzilla_kernel::BandSource::new(
            grid_w * tile_px,
            grid_h * tile_px,
            tile_px,
            tile_px,
            0,
            0,
            grid_w,
            grid_h,
            refs,
        )
        .with_nodata_override(nodata_override)
    }
    macro_rules! band_src {
        ($refs:expr) => {
            wrap_src($refs, grid_w, grid_h, tile_px, nodata_override)
        };
    }

    match bands {
        BandRequest::Single {
            band_1based,
            rescale,
            colormap,
        } => {
            let refs = make_src(band_1based.saturating_sub(1) as usize)?;
            let src = band_src!(&refs);
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || render_single_band::<N>(&plan, &src, &style)).await)
        }
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let r_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
            let g_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
            let b_refs = make_src(bands_1based[2].saturating_sub(1) as usize)?;
            let srcs = [band_src!(&r_refs), band_src!(&g_refs), band_src!(&b_refs)];
            let style = RgbStyle {
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                resample,
                format,
            };
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || render_rgb_bands::<N>(&plan, &srcs, &style)).await)
        }
        BandRequest::Spectral {
            expr,
            bands_1based,
            rescale,
            colormap,
        } => {
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            match expr.required_bands() {
                1 => {
                    let refs = make_src_1based(bands_1based[0])?;
                    let src = band_src!(&refs);
                    Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                        render_bandmath1::<N>(&plan, &src, *expr, &style)
                    })
                    .await)
                }
                2 => {
                    let a_refs = make_src_1based(bands_1based[0])?;
                    let b_refs = make_src_1based(bands_1based[1])?;
                    let srcs = [band_src!(&a_refs), band_src!(&b_refs)];
                    Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                        render_bandmath2::<N>(&plan, &srcs, *expr, &style)
                    })
                    .await)
                }
                3 => {
                    let a_refs = make_src_1based(bands_1based[0])?;
                    let b_refs = make_src_1based(bands_1based[1])?;
                    let c_refs = make_src_1based(bands_1based[2])?;
                    let srcs = [band_src!(&a_refs), band_src!(&b_refs), band_src!(&c_refs)];
                    Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                        render_bandmath3::<N>(&plan, &srcs, *expr, &style)
                    })
                    .await)
                }
                4 => {
                    let a_refs = make_src_1based(bands_1based[0])?;
                    let b_refs = make_src_1based(bands_1based[1])?;
                    let c_refs = make_src_1based(bands_1based[2])?;
                    let d_refs = make_src_1based(bands_1based[3])?;
                    let srcs = [
                        band_src!(&a_refs),
                        band_src!(&b_refs),
                        band_src!(&c_refs),
                        band_src!(&d_refs),
                    ];
                    Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || {
                        render_bandmath4::<N>(&plan, &srcs, *expr, &style)
                    })
                    .await)
                }
                n => Err(TilerError::BadRequest(format!(
                    "unsupported spectral expression band count {n}"
                ))),
            }
        }
        BandRequest::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            let a_refs = make_src(bands_1based[0].saturating_sub(1) as usize)?;
            let b_refs = make_src(bands_1based[1].saturating_sub(1) as usize)?;
            let srcs = [band_src!(&a_refs), band_src!(&b_refs)];
            let style = RgbStyle {
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                resample,
                format,
            };
            Ok(run_cpu_render_with_semaphore(cpu_render_sem, N, resample, || render_sar_rgb::<N>(&plan, &srcs, &style)).await)
        }
        BandRequest::CustomExpr {
            prog,
            rescale,
            colormap,
        } => {
            let mut ref_vecs = Vec::with_capacity(prog.used_bands.len());
            for &b in &prog.used_bands {
                ref_vecs.push(make_src(b.saturating_sub(1) as usize)?);
            }
            let srcs: Vec<_> = ref_vecs.iter().map(|r| band_src!(r)).collect();
            let style = SingleBandStyle {
                rescale_min: rescale.0,
                rescale_max: rescale.1,
                colormap: *colormap,
                resample,
                format,
            };
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_heavy_cpu_render_with_semaphore(cpu_render_sem, || {
                render_expr_vm::<N>(&plan, &srcs, prog, &style, ifd_dims)
            })
            .await)
        }
        BandRequest::CustomExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => {
            let mut ch_ref_vecs: [Vec<Vec<Option<&DecodedBand>>>; 3] =
                [Vec::new(), Vec::new(), Vec::new()];
            for ch in 0..3 {
                if progs[ch].used_bands.is_empty() {
                    if n_channels > 0 {
                        ch_ref_vecs[ch].push(make_src(0)?);
                    }
                } else {
                    ch_ref_vecs[ch].reserve(progs[ch].used_bands.len());
                    for &b in &progs[ch].used_bands {
                        ch_ref_vecs[ch].push(make_src_1based(b)?);
                    }
                }
            }
            let ch_srcs: [Vec<_>; 3] = std::array::from_fn(|ch| {
                ch_ref_vecs[ch].iter().map(|r| band_src!(r)).collect()
            });
            let ifd_dims = (grid_w * tile_px, grid_h * tile_px);
            Ok(run_heavy_cpu_render_with_semaphore(cpu_render_sem, || {
                let mut raw = Vec::with_capacity(N * N * 12);
                for ch in 0..3 {
                    let st = SingleBandStyle {
                        rescale_min: rescale_min[ch],
                        rescale_max: rescale_max[ch],
                        colormap: ColormapName::Grayscale,
                        resample,
                        format: OutputFormat::RawF32,
                    };
                    let b_bytes =
                        render_expr_vm::<N>(&plan, &ch_srcs[ch], &progs[ch], &st, ifd_dims);
                    raw.extend_from_slice(&b_bytes);
                }
                let mut rgba = vec![0u8; N * N * 4];
                let n_px = N * N;
                let raw_chunks = raw.as_chunks::<4>().0;
                for i in 0..n_px {
                    let mut valid = true;
                    for ch in 0..3 {
                        let v = f32::from_le_bytes(raw_chunks[ch * n_px + i]);
                        if v.is_nan() {
                            valid = false;
                            break;
                        }
                        let denom =
                            cogzilla_kernel::safe_rescale_denom(rescale_min[ch], rescale_max[ch]);
                        rgba[i * 4 + ch] = (((v - rescale_min[ch]) / denom) * 255.0)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                    rgba[i * 4 + 3] = if valid { 255 } else { 0 };
                }
                encode_rgba_output(N, N, &rgba, format, true)
            })
            .await)
        }
        _ => Err(TilerError::BadRequest(
            "unsupported band request on PMTiles tile".into(),
        )),
    }
}

pub(super) fn render_alpha_plane_n<const N: usize>(
    a_src: &cogzilla_kernel::BandSource<'_>,
    layout: PmTilesGridLayout,
    resample: ResampleMode,
) -> Bytes {
    let PmTilesGridLayout { tile_px, tile_size, buffer, ox, oy, grid_w, grid_h } = layout;
    let plan = build_pmtiles_coord_plan::<N>(tile_px, tile_size, buffer, ox, oy, grid_w, grid_h);
    let st = SingleBandStyle {
        rescale_min: 0.0,
        rescale_max: 255.0,
        colormap: ColormapName::Grayscale,
        resample,
        format: OutputFormat::RawF32,
    };
    render_single_band::<N>(&plan, a_src, &st)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats};
    use cogzilla_kernel::{BandSource, DemAlgorithm, ExprProgram, SpectralExpr};

    const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

    fn make_f32_band(width: u32, height: u32, values: &[f32]) -> DecodedBand {
        assert_eq!(values.len(), (width * height) as usize);
        let mut slab = AlignedF32Slab::new_uninit(values.len());
        slab.as_mut_slice().copy_from_slice(values);
        let mut any_valid = false;
        let mut any_nodata = false;
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for &v in values {
            if v.is_finite() {
                any_valid = true;
                min = min.min(v);
                max = max.max(v);
            } else {
                any_nodata = true;
            }
        }
        DecodedBand {
            width,
            height,
            data: BandData::F32(slab),
            stats: if !any_valid {
                BlockStats::ALL_NODATA
            } else {
                BlockStats {
                    all_nodata: false,
                    no_nodata: !any_nodata,
                    min,
                    max,
                }
            },
        }
    }

    fn make_const_band(size: u32, val: f32) -> DecodedBand {
        make_f32_band(size, size, &vec![val; (size * size) as usize])
    }

    fn make_tile(bands: Vec<DecodedBand>) -> Arc<DecodedTile> {
        Arc::new(DecodedTile { bands })
    }

    fn single_layout(size: u32) -> PmTilesGridLayout {
        PmTilesGridLayout {
            tile_px: size,
            tile_size: size,
            buffer: 0.0,
            ox: 0,
            oy: 0,
            grid_w: 1,
            grid_h: 1,
        }
    }

    fn single_band_src<'a>(band: &'a [Option<&'a DecodedBand>], size: u32) -> BandSource<'a> {
        BandSource::new(size, size, size, size, 0, 0, 1, 1, band)
    }

    fn decode_f32_plane(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0, "expected f32-aligned byte length");
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn assert_bad_request(err: TilerError, expected_substr: &str) {
        match err {
            TilerError::BadRequest(msg) => {
                assert!(
                    msg.contains(expected_substr),
                    "expected BadRequest containing {expected_substr:?}, got {msg:?}"
                );
            }
            other => panic!("expected TilerError::BadRequest, got {other:?}"),
        }
    }

    // ------------------------------------------------------------------------
    // dispatch_terrain_n tests
    // ------------------------------------------------------------------------

    #[tokio::test]
    async fn terrain_dem_slope_and_hillshade_raw_f32_and_png() {
        const N: usize = 16;
        // Linear ramp z(x, y) = 100 + 10 * x with pixel_size_m = 10 -> dz/dx = 1 -> slope = 45 deg
        let mut elev = Vec::with_capacity(N * N);
        for _y in 0..N {
            for x in 0..N {
                elev.push(100.0 + 10.0 * (x as f32));
            }
        }
        let band = make_f32_band(N as u32, N as u32, &elev);
        let refs = [Some(&band)];
        let src = single_band_src(&refs, N as u32);
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);

        let slope_req = BandRequest::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let params = TerrainDispatchParams {
            src: &src,
            bands: &slope_req,
            layout: single_layout(N as u32),
            pixel_size_m: 10.0,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::RawF32,
        };
        let bytes = dispatch_terrain_n::<N>(None, &stats, &sem, &params)
            .await
            .expect("slope dispatch should succeed");
        assert_eq!(stats.gpu_dispatches.load(Ordering::Relaxed), 0);
        let plane = decode_f32_plane(&bytes);
        assert_eq!(plane.len(), N * N);
        // Check interior pixel (away from 1-px finite-difference boundary)
        let center = plane[(N / 2) * N + (N / 2)];
        assert!(
            (center - 45.0).abs() < 0.5,
            "expected ~45 deg slope on dz/dx=1 ramp, got {center}"
        );

        let hillshade_req = BandRequest::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let hs_params = TerrainDispatchParams {
            bands: &hillshade_req,
            format: OutputFormat::Png,
            ..params
        };
        let png = dispatch_terrain_n::<N>(None, &stats, &sem, &hs_params)
            .await
            .expect("hillshade PNG dispatch should succeed");
        assert!(png.starts_with(PNG_MAGIC), "expected PNG header");
    }

    #[tokio::test]
    async fn terrain_dem_with_3x3_neighbor_halo_layout() {
        const N: usize = 16;
        // Build a continuous global ramp across a 3x3 grid of N x N tiles
        let mut tiles = Vec::with_capacity(9);
        for gy in 0..3u32 {
            for gx in 0..3u32 {
                let mut elev = Vec::with_capacity(N * N);
                for y in 0..N {
                    for x in 0..N {
                        let global_x = (gx * N as u32 + x as u32) as f32;
                        let _ = y;
                        elev.push(10.0 * global_x);
                    }
                }
                let _ = gy;
                tiles.push(make_f32_band(N as u32, N as u32, &elev));
            }
        }
        let refs: Vec<Option<&DecodedBand>> = tiles.iter().map(Some).collect();
        let src = BandSource::new(
            3 * N as u32,
            3 * N as u32,
            N as u32,
            N as u32,
            0,
            0,
            3,
            3,
            &refs,
        );
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);
        let req = BandRequest::Dem {
            band_1based: 1,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Grayscale,
            math: None,
        };
        let layout = PmTilesGridLayout {
            tile_px: N as u32,
            tile_size: N as u32,
            buffer: 0.0,
            ox: N as u32,
            oy: N as u32,
            grid_w: 3,
            grid_h: 3,
        };
        let params = TerrainDispatchParams {
            src: &src,
            bands: &req,
            layout,
            pixel_size_m: 10.0,
            resample: ResampleMode::Bilinear,
            format: OutputFormat::RawF32,
        };
        let bytes = dispatch_terrain_n::<N>(None, &stats, &sem, &params)
            .await
            .expect("3x3 halo slope dispatch should succeed");
        let plane = decode_f32_plane(&bytes);
        // Even edge columns (col 0 and col N-1) have neighbor halo data -> ~45 deg slope
        for &col in &[0, N / 2, N - 1] {
            let v = plane[(N / 2) * N + col];
            assert!(
                (v - 45.0).abs() < 0.5,
                "expected ~45 deg slope at col {col} with 3x3 halo, got {v}"
            );
        }
    }

    #[tokio::test]
    async fn terrain_encoding_terrarium_and_terrain_rgb() {
        const N: usize = 16;
        let elev_m = 1000.0f32;
        let band = make_const_band(N as u32, elev_m);
        let refs = [Some(&band)];
        let src = single_band_src(&refs, N as u32);
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);

        // Terrarium: elev = (R * 256 + G + B / 256) - 32768
        let terrarium_req = BandRequest::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::Terrarium {
                nodata_height: None,
            },
            math: None,
        };
        let params = TerrainDispatchParams {
            src: &src,
            bands: &terrarium_req,
            layout: single_layout(N as u32),
            pixel_size_m: 10.0,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawRgba,
        };
        let rgba = dispatch_terrain_n::<N>(None, &stats, &sem, &params)
            .await
            .expect("terrarium dispatch should succeed");
        assert_eq!(rgba.len(), N * N * 4);
        assert_eq!(stats.gpu_dispatches.load(Ordering::Relaxed), 0);
        let (r, g, b, a) = (rgba[0] as f32, rgba[1] as f32, rgba[2] as f32, rgba[3]);
        assert_eq!(a, 255);
        let decoded_terrarium = (r * 256.0 + g + b / 256.0) - 32768.0;
        assert!(
            (decoded_terrarium - elev_m).abs() < 0.01,
            "terrarium decoded {decoded_terrarium}, expected {elev_m}"
        );

        // Mapbox Terrain-RGB: elev = -10000 + ((R * 65536 + G * 256 + B) * 0.1)
        let trgb_req = BandRequest::Terrain {
            band_1based: 1,
            algorithm: DemAlgorithm::TerrainRgb {
                nodata_height: None,
            },
            math: None,
        };
        let trgb_params = TerrainDispatchParams {
            bands: &trgb_req,
            ..params
        };
        let rgba = dispatch_terrain_n::<N>(None, &stats, &sem, &trgb_params)
            .await
            .expect("terrain-rgb dispatch should succeed");
        assert_eq!(rgba.len(), N * N * 4);
        let (r, g, b, a) = (rgba[0] as f64, rgba[1] as f64, rgba[2] as f64, rgba[3]);
        assert_eq!(a, 255);
        let decoded_trgb = -10000.0 + (r * 65536.0 + g * 256.0 + b) * 0.1;
        assert!(
            (decoded_trgb - elev_m as f64).abs() < 0.15,
            "terrain-rgb decoded {decoded_trgb}, expected {elev_m}"
        );
    }

    #[tokio::test]
    async fn terrain_single_band_raw_f32_and_colormapped_rgba() {
        const N: usize = 16;
        let band = make_const_band(N as u32, 500.0);
        let refs = [Some(&band)];
        let src = single_band_src(&refs, N as u32);
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);

        let req = BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 1000.0),
            colormap: ColormapName::Grayscale,
        };
        let params = TerrainDispatchParams {
            src: &src,
            bands: &req,
            layout: single_layout(N as u32),
            pixel_size_m: 10.0,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
        };
        let f32_bytes = dispatch_terrain_n::<N>(None, &stats, &sem, &params)
            .await
            .expect("single-band RawF32 should succeed");
        let plane = decode_f32_plane(&f32_bytes);
        assert!(plane.iter().all(|&v| (v - 500.0).abs() < 1e-5));

        let rgba_params = TerrainDispatchParams {
            format: OutputFormat::RawRgba,
            ..params
        };
        let rgba = dispatch_terrain_n::<N>(None, &stats, &sem, &rgba_params)
            .await
            .expect("single-band RawRgba should succeed");
        assert_eq!(rgba.len(), N * N * 4);
        // 500 / 1000 * 255 = 127.5 -> 127 or 128
        assert!((rgba[0] as i32 - 128).abs() <= 1);
        assert_eq!(rgba[0], rgba[1]);
        assert_eq!(rgba[1], rgba[2]);
        assert_eq!(rgba[3], 255);
    }

    #[tokio::test]
    async fn terrain_custom_expr_valid_b1_and_constant() {
        const N: usize = 16;
        let band = make_const_band(N as u32, 50.0);
        let refs = [Some(&band)];
        let src = single_band_src(&refs, N as u32);
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);

        let req = BandRequest::CustomExpr {
            prog: ExprProgram::compile("b1 * 2.0 + 10.0").expect("valid expr"),
            rescale: (0.0, 200.0),
            colormap: ColormapName::Grayscale,
        };
        let params = TerrainDispatchParams {
            src: &src,
            bands: &req,
            layout: single_layout(N as u32),
            pixel_size_m: 10.0,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
        };
        let out = dispatch_terrain_n::<N>(None, &stats, &sem, &params)
            .await
            .expect("b1 expr should succeed");
        let plane = decode_f32_plane(&out);
        assert!(plane.iter().all(|&v| (v - 110.0).abs() < 1e-4));

        let const_req = BandRequest::CustomExpr {
            prog: ExprProgram::compile("42.0").expect("valid const expr"),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let const_params = TerrainDispatchParams {
            bands: &const_req,
            ..params
        };
        let out = dispatch_terrain_n::<N>(None, &stats, &sem, &const_params)
            .await
            .expect("constant expr should succeed");
        let plane = decode_f32_plane(&out);
        assert!(plane.iter().all(|&v| (v - 42.0).abs() < 1e-4));
    }

    #[tokio::test]
    async fn terrain_custom_expr_rejects_band_gt_1() {
        const N: usize = 16;
        let band = make_const_band(N as u32, 50.0);
        let refs = [Some(&band)];
        let src = single_band_src(&refs, N as u32);
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);

        let req = BandRequest::CustomExpr {
            prog: ExprProgram::compile("b1 + b2").expect("valid expr"),
            rescale: (0.0, 200.0),
            colormap: ColormapName::Grayscale,
        };
        let params = TerrainDispatchParams {
            src: &src,
            bands: &req,
            layout: single_layout(N as u32),
            pixel_size_m: 10.0,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
        };
        let err = dispatch_terrain_n::<N>(None, &stats, &sem, &params)
            .await
            .expect_err("b2 must be rejected on 1-band terrain");
        assert_bad_request(err, "band b2");
    }

    #[tokio::test]
    async fn terrain_rejects_multiband_requests() {
        const N: usize = 16;
        let band = make_const_band(N as u32, 50.0);
        let refs = [Some(&band)];
        let src = single_band_src(&refs, N as u32);
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);

        let unsupported = [
            BandRequest::Rgb {
                bands_1based: [1, 1, 1],
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            },
            BandRequest::Spectral {
                expr: SpectralExpr::NormalizedDiff,
                bands_1based: [1, 1, 1, 1],
                rescale: (-1.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            BandRequest::SarRgb {
                bands_1based: [1, 1],
                rescale_min: [-25.0; 3],
                rescale_max: [0.0; 3],
            },
            BandRequest::CustomExprRgb {
                progs: [
                    ExprProgram::compile("b1").unwrap(),
                    ExprProgram::compile("b1").unwrap(),
                    ExprProgram::compile("b1").unwrap(),
                ],
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            },
            BandRequest::MultiBand {
                bands_1based: vec![1],
            },
        ];

        for req in &unsupported {
            let params = TerrainDispatchParams {
                src: &src,
                bands: req,
                layout: single_layout(N as u32),
                pixel_size_m: 10.0,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawRgba,
            };
            let err = dispatch_terrain_n::<N>(None, &stats, &sem, &params)
                .await
                .expect_err("multi-band op should be rejected on terrain PMTiles");
            assert_bad_request(err, "not supported on 1-band terrain PMTiles");
        }
    }

    #[tokio::test]
    async fn terrain_dispatch_256_and_512_sizes() {
        let stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(4);
        let req = BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };

        let b256 = make_const_band(256, 75.0);
        let refs256 = [Some(&b256)];
        let src256 = single_band_src(&refs256, 256);
        let p256 = TerrainDispatchParams {
            src: &src256,
            bands: &req,
            layout: single_layout(256),
            pixel_size_m: 10.0,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
        };
        let out256 = dispatch_terrain_n::<256>(None, &stats, &sem, &p256)
            .await
            .expect("256x256 terrain dispatch");
        assert_eq!(out256.len(), 256 * 256 * 4);

        let b512 = make_const_band(512, 75.0);
        let refs512 = [Some(&b512)];
        let src512 = single_band_src(&refs512, 512);
        let p512 = TerrainDispatchParams {
            src: &src512,
            bands: &req,
            layout: single_layout(512),
            pixel_size_m: 10.0,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
        };
        let out512 = dispatch_terrain_n::<512>(None, &stats, &sem, &p512)
            .await
            .expect("512x512 terrain dispatch");
        assert_eq!(out512.len(), 512 * 512 * 4);
    }

    // ------------------------------------------------------------------------
    // dispatch_raster_n tests
    // ------------------------------------------------------------------------

    #[tokio::test]
    async fn raster_single_band_selection_and_nodata_override() {
        const N: usize = 16;
        let tile = make_tile(vec![
            make_const_band(N as u32, 10.0),
            make_const_band(N as u32, 20.0),
            make_const_band(N as u32, 30.0),
        ]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        for (band_1based, expected) in [(1u16, 10.0f32), (2, 20.0), (3, 30.0)] {
            let req = BandRequest::Single {
                band_1based,
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            };
            let params = RasterDispatchParams {
                grid_tiles: &grid,
                n_channels: 3,
                bands: &req,
                layout: single_layout(N as u32),
                resample: ResampleMode::Nearest,
                nodata_override: None,
                format: OutputFormat::RawF32,
            };
            let bytes = dispatch_raster_n::<N>(&sem, &params)
                .await
                .expect("single-band raster dispatch should succeed");
            let plane = decode_f32_plane(&bytes);
            assert!(
                plane.iter().all(|&v| (v - expected).abs() < 1e-5),
                "band {band_1based} expected {expected}, got {}",
                plane[0]
            );
        }

        // nodata_override matching band 2's value (20.0) should turn all pixels to NaN
        let req_b2 = BandRequest::Single {
            band_1based: 2,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let params_nd = RasterDispatchParams {
            grid_tiles: &grid,
            n_channels: 3,
            bands: &req_b2,
            layout: single_layout(N as u32),
            resample: ResampleMode::Nearest,
            nodata_override: Some(20.0),
            format: OutputFormat::RawF32,
        };
        let bytes = dispatch_raster_n::<N>(&sem, &params_nd)
            .await
            .expect("nodata override dispatch should succeed");
        let plane = decode_f32_plane(&bytes);
        assert!(
            plane.iter().all(|v| v.is_nan()),
            "expected all pixels to be NaN with nodata_override=20.0"
        );
    }

    #[tokio::test]
    async fn raster_single_band_out_of_range_error() {
        const N: usize = 16;
        let tile = make_tile(vec![
            make_const_band(N as u32, 1.0),
            make_const_band(N as u32, 2.0),
            make_const_band(N as u32, 3.0),
        ]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        let req = BandRequest::Single {
            band_1based: 4,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        let params = RasterDispatchParams {
            grid_tiles: &grid,
            n_channels: 3,
            bands: &req,
            layout: single_layout(N as u32),
            resample: ResampleMode::Nearest,
            nodata_override: None,
            format: OutputFormat::RawF32,
        };
        let err = dispatch_raster_n::<N>(&sem, &params)
            .await
            .expect_err("band 4 on 3-channel tile must fail");
        assert_bad_request(err, "band 4 out of range (PMTiles tile has 3 channels)");
    }

    #[tokio::test]
    async fn raster_rgb_bands_channel_order_and_bounds_check() {
        const N: usize = 16;
        let tile = make_tile(vec![
            make_const_band(N as u32, 50.0),
            make_const_band(N as u32, 100.0),
            make_const_band(N as u32, 200.0),
        ]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        let req = BandRequest::Rgb {
            bands_1based: [3, 1, 2],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [255.0, 255.0, 255.0],
        };
        let params = RasterDispatchParams {
            grid_tiles: &grid,
            n_channels: 3,
            bands: &req,
            layout: single_layout(N as u32),
            resample: ResampleMode::Nearest,
            nodata_override: None,
            format: OutputFormat::RawRgba,
        };
        let rgba = dispatch_raster_n::<N>(&sem, &params)
            .await
            .expect("RGB dispatch should succeed");
        assert_eq!(rgba.len(), N * N * 4);
        assert_eq!(&rgba[0..4], &[200, 50, 100, 255]);

        // Verify out-of-range check on each of R, G, B slots
        for bad_bands in [[4, 1, 1], [1, 4, 1], [1, 1, 4]] {
            let bad_req = BandRequest::Rgb {
                bands_1based: bad_bands,
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            };
            let bad_params = RasterDispatchParams {
                bands: &bad_req,
                ..params
            };
            let err = dispatch_raster_n::<N>(&sem, &bad_params)
                .await
                .expect_err("out-of-range RGB band must fail");
            assert_bad_request(err, "band 4 out of range");
        }
    }

    #[tokio::test]
    async fn raster_spectral_1band_db() {
        const N: usize = 16;
        let tile = make_tile(vec![make_const_band(N as u32, 100.0)]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        let req = BandRequest::Spectral {
            expr: SpectralExpr::Db,
            bands_1based: [1, 1, 1, 1],
            rescale: (-25.0, 25.0),
            colormap: ColormapName::Grayscale,
        };
        let params = RasterDispatchParams {
            grid_tiles: &grid,
            n_channels: 1,
            bands: &req,
            layout: single_layout(N as u32),
            resample: ResampleMode::Nearest,
            nodata_override: None,
            format: OutputFormat::RawF32,
        };
        let bytes = dispatch_raster_n::<N>(&sem, &params)
            .await
            .expect("1-band SpectralExpr::Db should succeed");
        let plane = decode_f32_plane(&bytes);
        // 10 * log10(100) = 20.0 dB (fast_db_from_power uses a polynomial log approximation)
        assert!(
            plane.iter().all(|&v| (v - 20.0).abs() < 0.05),
            "expected ~20 dB, got {}",
            plane[0]
        );

        let bad_req = BandRequest::Spectral {
            expr: SpectralExpr::Db,
            bands_1based: [2, 1, 1, 1],
            rescale: (-25.0, 25.0),
            colormap: ColormapName::Grayscale,
        };
        let err = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                bands: &bad_req,
                ..params
            },
        )
        .await
        .expect_err("out-of-range 1-band spectral must fail");
        assert_bad_request(err, "band 2 out of range");
    }

    #[tokio::test]
    async fn raster_spectral_2band_ndvi_ratio_diff() {
        const N: usize = 16;
        let tile = make_tile(vec![
            make_const_band(N as u32, 0.8),
            make_const_band(N as u32, 0.2),
        ]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        for (expr, expected) in [
            (SpectralExpr::NormalizedDiff, 0.6f32), // (0.8 - 0.2) / (0.8 + 0.2)
            (SpectralExpr::Ratio, 4.0f32),          // 0.8 / 0.2
            (SpectralExpr::Diff, 0.6f32),           // 0.8 - 0.2
        ] {
            let req = BandRequest::Spectral {
                expr,
                bands_1based: [1, 2, 1, 1],
                rescale: (-1.0, 5.0),
                colormap: ColormapName::Grayscale,
            };
            let params = RasterDispatchParams {
                grid_tiles: &grid,
                n_channels: 2,
                bands: &req,
                layout: single_layout(N as u32),
                resample: ResampleMode::Nearest,
                nodata_override: None,
                format: OutputFormat::RawF32,
            };
            let bytes = dispatch_raster_n::<N>(&sem, &params)
                .await
                .expect("2-band spectral should succeed");
            let plane = decode_f32_plane(&bytes);
            assert!(
                plane.iter().all(|&v| (v - expected).abs() < 1e-4),
                "{expr:?}: expected {expected}, got {}",
                plane[0]
            );
        }

        let bad_req = BandRequest::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [1, 3, 1, 1],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let err = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                grid_tiles: &grid,
                n_channels: 2,
                bands: &bad_req,
                layout: single_layout(N as u32),
                resample: ResampleMode::Nearest,
                nodata_override: None,
                format: OutputFormat::RawF32,
            },
        )
        .await
        .expect_err("out-of-range 2-band spectral must fail");
        assert_bad_request(err, "band 3 out of range");
    }

    #[tokio::test]
    async fn raster_spectral_3band_evi() {
        const N: usize = 16;
        // NIR=0.8, RED=0.2, BLUE=0.1 -> 2.5 * (0.8 - 0.2) / (0.8 + 1.2 - 0.75 + 1.0) = 1.5 / 2.25
        let tile = make_tile(vec![
            make_const_band(N as u32, 0.8),
            make_const_band(N as u32, 0.2),
            make_const_band(N as u32, 0.1),
        ]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        let req = BandRequest::Spectral {
            expr: SpectralExpr::Evi,
            bands_1based: [1, 2, 3, 1],
            rescale: (-0.2, 0.8),
            colormap: ColormapName::Grayscale,
        };
        let params = RasterDispatchParams {
            grid_tiles: &grid,
            n_channels: 3,
            bands: &req,
            layout: single_layout(N as u32),
            resample: ResampleMode::Nearest,
            nodata_override: None,
            format: OutputFormat::RawF32,
        };
        let bytes = dispatch_raster_n::<N>(&sem, &params)
            .await
            .expect("3-band EVI should succeed");
        let plane = decode_f32_plane(&bytes);
        let expected = 1.5f32 / 2.25f32;
        assert!(
            plane.iter().all(|&v| (v - expected).abs() < 1e-4),
            "EVI expected {expected}, got {}",
            plane[0]
        );
    }

    #[tokio::test]
    async fn raster_spectral_4band_bsi_and_bounds_check() {
        const N: usize = 16;
        // SWIR=0.5, RED=0.3, NIR=0.1, BLUE=0.1 -> ((0.8) - (0.2)) / ((0.8) + (0.2)) = 0.6
        let tile4 = make_tile(vec![
            make_const_band(N as u32, 0.5),
            make_const_band(N as u32, 0.3),
            make_const_band(N as u32, 0.1),
            make_const_band(N as u32, 0.1),
        ]);
        let grid4 = [Some(tile4)];
        let sem = tokio::sync::Semaphore::new(4);

        let req = BandRequest::Spectral {
            expr: SpectralExpr::Bsi,
            bands_1based: [1, 2, 3, 4],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let params = RasterDispatchParams {
            grid_tiles: &grid4,
            n_channels: 4,
            bands: &req,
            layout: single_layout(N as u32),
            resample: ResampleMode::Nearest,
            nodata_override: None,
            format: OutputFormat::RawF32,
        };
        let bytes = dispatch_raster_n::<N>(&sem, &params)
            .await
            .expect("4-band BSI should succeed");
        let plane = decode_f32_plane(&bytes);
        assert!(
            plane.iter().all(|&v| (v - 0.6).abs() < 1e-4),
            "BSI expected 0.6, got {}",
            plane[0]
        );

        // Band 4 out of range on a 3-channel tile must return BadRequest
        let tile3 = make_tile(vec![
            make_const_band(N as u32, 0.5),
            make_const_band(N as u32, 0.3),
            make_const_band(N as u32, 0.1),
        ]);
        let grid3 = [Some(tile3)];
        let err = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                grid_tiles: &grid3,
                n_channels: 3,
                ..params
            },
        )
        .await
        .expect_err("4-band BSI on 3-channel tile must fail");
        assert_bad_request(err, "band 4 out of range");
    }

    #[tokio::test]
    async fn raster_sar_rgb_dual_pol_and_png_encoding() {
        const N: usize = 16;
        // VV=1.0 (0 dB), VH=0.1 (-10 dB) -> VV_dB - VH_dB = 10 dB
        let tile = make_tile(vec![
            make_const_band(N as u32, 1.0),
            make_const_band(N as u32, 0.1),
        ]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        let req = BandRequest::SarRgb {
            bands_1based: [1, 2],
            rescale_min: [-20.0, -20.0, 0.0],
            rescale_max: [0.0, 0.0, 20.0],
        };
        let params = RasterDispatchParams {
            grid_tiles: &grid,
            n_channels: 2,
            bands: &req,
            layout: single_layout(N as u32),
            resample: ResampleMode::Nearest,
            nodata_override: None,
            format: OutputFormat::RawRgba,
        };
        let rgba = dispatch_raster_n::<N>(&sem, &params)
            .await
            .expect("SAR RGB RawRgba should succeed");
        assert_eq!(rgba.len(), N * N * 4);
        // R: 0 dB in [-20, 0] -> 255; G: -10 dB in [-20, 0] -> ~128; B: 10 dB in [0, 20] -> ~128; A: 255
        assert_eq!(rgba[0], 255);
        assert!((rgba[1] as i32 - 128).abs() <= 2);
        assert!((rgba[2] as i32 - 128).abs() <= 2);
        assert_eq!(rgba[3], 255);

        let png = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                format: OutputFormat::Png,
                ..params
            },
        )
        .await
        .expect("SAR RGB PNG should succeed");
        assert!(png.starts_with(PNG_MAGIC));

        let bad_req = BandRequest::SarRgb {
            bands_1based: [1, 3],
            rescale_min: [-20.0; 3],
            rescale_max: [0.0; 3],
        };
        let err = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                bands: &bad_req,
                ..params
            },
        )
        .await
        .expect_err("out-of-range SAR RGB band must fail");
        assert_bad_request(err, "band 3 out of range");
    }

    #[tokio::test]
    async fn raster_custom_expr_multiband_nonsequential_order() {
        const N: usize = 16;
        let tile = make_tile(vec![
            make_const_band(N as u32, 10.0),
            make_const_band(N as u32, 30.0),
            make_const_band(N as u32, 100.0),
        ]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        // used_bands = [3, 1]: b3 - b1 = 100 - 10 = 90
        let req = BandRequest::CustomExpr {
            prog: ExprProgram::compile("b3 - b1").expect("valid expr"),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let params = RasterDispatchParams {
            grid_tiles: &grid,
            n_channels: 3,
            bands: &req,
            layout: single_layout(N as u32),
            resample: ResampleMode::Nearest,
            nodata_override: None,
            format: OutputFormat::RawF32,
        };
        let bytes = dispatch_raster_n::<N>(&sem, &params)
            .await
            .expect("custom expr should succeed");
        let plane = decode_f32_plane(&bytes);
        assert!(
            plane.iter().all(|&v| (v - 90.0).abs() < 1e-4),
            "expected 90.0 for b3 - b1, got {}",
            plane[0]
        );

        let bad_req = BandRequest::CustomExpr {
            prog: ExprProgram::compile("b4 + 1.0").expect("valid expr"),
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        let err = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                bands: &bad_req,
                ..params
            },
        )
        .await
        .expect_err("b4 on 3-channel tile must fail");
        assert_bad_request(err, "band 4 out of range");
    }

    #[tokio::test]
    async fn raster_custom_expr_rgb_channel_mapping_nan_alpha_and_png() {
        const N: usize = 16;
        let tile = make_tile(vec![
            make_const_band(N as u32, 50.0),
            make_const_band(N as u32, 120.0),
            make_const_band(N as u32, 200.0),
        ]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        // R = b3 (200), G = b2 - b1 (70), B = b1 (50)
        let req = BandRequest::CustomExprRgb {
            progs: [
                ExprProgram::compile("b3").expect("valid"),
                ExprProgram::compile("b2 - b1").expect("valid"),
                ExprProgram::compile("b1").expect("valid"),
            ],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [255.0, 255.0, 255.0],
        };
        let params = RasterDispatchParams {
            grid_tiles: &grid,
            n_channels: 3,
            bands: &req,
            layout: single_layout(N as u32),
            resample: ResampleMode::Nearest,
            nodata_override: None,
            format: OutputFormat::RawRgba,
        };
        let rgba = dispatch_raster_n::<N>(&sem, &params)
            .await
            .expect("CustomExprRgb RawRgba should succeed");
        assert_eq!(rgba.len(), N * N * 4);
        assert_eq!(&rgba[0..4], &[200, 70, 50, 255]);

        // PNG output encoding
        let png = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                format: OutputFormat::Png,
                ..params
            },
        )
        .await
        .expect("CustomExprRgb PNG should succeed");
        assert!(png.starts_with(PNG_MAGIC));

        // NaN in one pixel of band 2 should produce alpha=0 for that pixel and alpha=255 elsewhere
        let mut b2_vals = vec![120.0f32; N * N];
        b2_vals[0] = f32::NAN;
        let tile_nan = make_tile(vec![
            make_const_band(N as u32, 50.0),
            make_f32_band(N as u32, N as u32, &b2_vals),
            make_const_band(N as u32, 200.0),
        ]);
        let grid_nan = [Some(tile_nan)];
        let rgba_nan = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                grid_tiles: &grid_nan,
                ..params
            },
        )
        .await
        .expect("CustomExprRgb with partial NaN should succeed");
        assert_eq!(rgba_nan[3], 0, "NaN pixel must have alpha=0");
        assert_eq!(&rgba_nan[4..8], &[200, 70, 50, 255]);

        // Out-of-range band in any channel program must fail
        let bad_req = BandRequest::CustomExprRgb {
            progs: [
                ExprProgram::compile("b1").unwrap(),
                ExprProgram::compile("b2").unwrap(),
                ExprProgram::compile("b5").unwrap(),
            ],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let err = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                bands: &bad_req,
                ..params
            },
        )
        .await
        .expect_err("b5 in CustomExprRgb on 3-channel tile must fail");
        assert_bad_request(err, "band 5 out of range");
    }

    #[tokio::test]
    async fn raster_custom_expr_rgb_constant_preserves_all_nodata_transparency() {
        const N: usize = 16;
        let sem = tokio::sync::Semaphore::new(4);
        let const_req = BandRequest::CustomExprRgb {
            progs: [
                ExprProgram::compile("10.0").expect("valid const"),
                ExprProgram::compile("20.0").expect("valid const"),
                ExprProgram::compile("30.0").expect("valid const"),
            ],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [255.0, 255.0, 255.0],
        };

        // On an all-nodata tile, constant CustomExprRgb must remain fully transparent (alpha == 0)
        let nodata_tile = make_tile(vec![make_const_band(N as u32, f32::NAN)]);
        let nodata_grid = [Some(nodata_tile)];
        let rgba_nd = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                grid_tiles: &nodata_grid,
                n_channels: 1,
                bands: &const_req,
                layout: single_layout(N as u32),
                resample: ResampleMode::Nearest,
                nodata_override: None,
                format: OutputFormat::RawRgba,
            },
        )
        .await
        .expect("constant CustomExprRgb on all-nodata tile should succeed");
        assert_eq!(rgba_nd.len(), N * N * 4);
        assert!(
            rgba_nd.chunks_exact(4).all(|px| px[3] == 0),
            "constant CustomExprRgb on all-nodata tile must stay transparent"
        );

        // On a valid tile, constant CustomExprRgb renders [10, 20, 30, 255]
        let valid_tile = make_tile(vec![make_const_band(N as u32, 1.0)]);
        let valid_grid = [Some(valid_tile)];
        let rgba_ok = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                grid_tiles: &valid_grid,
                n_channels: 1,
                bands: &const_req,
                layout: single_layout(N as u32),
                resample: ResampleMode::Nearest,
                nodata_override: None,
                format: OutputFormat::RawRgba,
            },
        )
        .await
        .expect("constant CustomExprRgb on valid tile should succeed");
        assert_eq!(&rgba_ok[0..4], &[10, 20, 30, 255]);
    }

    #[tokio::test]
    async fn raster_spectral_rejects_zero_band_index() {
        const N: usize = 16;
        let tile = make_tile(vec![
            make_const_band(N as u32, 0.5),
            make_const_band(N as u32, 0.3),
        ]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        let zero_req = BandRequest::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [0, 2, 1, 1],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let err = dispatch_raster_n::<N>(
            &sem,
            &RasterDispatchParams {
                grid_tiles: &grid,
                n_channels: 2,
                bands: &zero_req,
                layout: single_layout(N as u32),
                resample: ResampleMode::Nearest,
                nodata_override: None,
                format: OutputFormat::RawF32,
            },
        )
        .await
        .expect_err("band 0 must be rejected instead of mapping to band 1");
        assert_bad_request(err, "band 0 out of range");
    }

    #[tokio::test]
    async fn raster_unsupported_band_request_returns_bad_request() {
        const N: usize = 16;
        let tile = make_tile(vec![make_const_band(N as u32, 10.0)]);
        let grid = [Some(tile)];
        let sem = tokio::sync::Semaphore::new(4);

        let unsupported = [
            BandRequest::Dem {
                band_1based: 1,
                algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
                rescale: (0.0, 90.0),
                colormap: ColormapName::Grayscale,
                math: None,
            },
            BandRequest::Terrain {
                band_1based: 1,
                algorithm: DemAlgorithm::Terrarium {
                    nodata_height: None,
                },
                math: None,
            },
            BandRequest::MultiBand {
                bands_1based: vec![1],
            },
        ];

        for req in &unsupported {
            let params = RasterDispatchParams {
                grid_tiles: &grid,
                n_channels: 1,
                bands: req,
                layout: single_layout(N as u32),
                resample: ResampleMode::Nearest,
                nodata_override: None,
                format: OutputFormat::RawF32,
            };
            let err = dispatch_raster_n::<N>(&sem, &params)
                .await
                .expect_err("unsupported request must fail on raster PMTiles");
            assert_bad_request(err, "unsupported band request on PMTiles tile");
        }
    }

    #[tokio::test]
    async fn raster_sparse_grid_with_missing_neighbor_tiles() {
        const TILE_PX: u32 = 8;
        const N: usize = 16;
        // 2x2 grid of 8x8 tiles (total 16x16), only top-left tile present
        let top_left = make_tile(vec![make_const_band(TILE_PX, 77.0)]);
        let grid = [Some(top_left), None, None, None];
        let sem = tokio::sync::Semaphore::new(4);

        let req = BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        // Sample the full 2x2 grid (16x16) into N=16 by setting tile_px=8, tile_size=8?
        // With tile_px=8, tile_size=8, step=1.0, ox=0, oy=0, N=16 samples [0..16) x [0..16).
        let layout = PmTilesGridLayout {
            tile_px: TILE_PX,
            tile_size: TILE_PX,
            buffer: 0.0,
            ox: 0,
            oy: 0,
            grid_w: 2,
            grid_h: 2,
        };
        let params = RasterDispatchParams {
            grid_tiles: &grid,
            n_channels: 1,
            bands: &req,
            layout,
            resample: ResampleMode::Nearest,
            nodata_override: None,
            format: OutputFormat::RawF32,
        };
        let bytes = dispatch_raster_n::<N>(&sem, &params)
            .await
            .expect("sparse grid dispatch should succeed");
        let plane = decode_f32_plane(&bytes);
        // Top-left quadrant (0..8, 0..8) has value 77.0; other quadrants are NaN
        assert!((plane[2 * N + 2] - 77.0).abs() < 1e-4);
        assert!(plane[2 * N + 12].is_nan());
        assert!(plane[12 * N + 2].is_nan());
        assert!(plane[12 * N + 12].is_nan());
    }

    #[tokio::test]
    async fn raster_dispatch_256_and_512_sizes() {
        let sem = tokio::sync::Semaphore::new(4);
        let req = BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };

        let t256 = [Some(make_tile(vec![make_const_band(256, 42.0)]))];
        let out256 = dispatch_raster_n::<256>(
            &sem,
            &RasterDispatchParams {
                grid_tiles: &t256,
                n_channels: 1,
                bands: &req,
                layout: single_layout(256),
                resample: ResampleMode::Nearest,
                nodata_override: None,
                format: OutputFormat::RawF32,
            },
        )
        .await
        .expect("256x256 raster dispatch");
        assert_eq!(out256.len(), 256 * 256 * 4);

        let t512 = [Some(make_tile(vec![make_const_band(512, 42.0)]))];
        let out512 = dispatch_raster_n::<512>(
            &sem,
            &RasterDispatchParams {
                grid_tiles: &t512,
                n_channels: 1,
                bands: &req,
                layout: single_layout(512),
                resample: ResampleMode::Nearest,
                nodata_override: None,
                format: OutputFormat::RawF32,
            },
        )
        .await
        .expect("512x512 raster dispatch");
        assert_eq!(out512.len(), 512 * 512 * 4);
    }

    // ------------------------------------------------------------------------
    // render_alpha_plane_n tests
    // ------------------------------------------------------------------------

    #[test]
    fn render_alpha_plane_constant_spatial_and_buffered() {
        const N: usize = 16;
        // Constant alpha = 128
        let const_band = make_const_band(N as u32, 128.0);
        let refs = [Some(&const_band)];
        let src = single_band_src(&refs, N as u32);
        let bytes = render_alpha_plane_n::<N>(&src, single_layout(N as u32), ResampleMode::Nearest);
        let plane = decode_f32_plane(&bytes);
        assert_eq!(plane.len(), N * N);
        assert!(plane.iter().all(|&v| (v - 128.0).abs() < 1e-4));

        // Left half = 0, right half = 255
        let mut split_vals = Vec::with_capacity(N * N);
        for _y in 0..N {
            for x in 0..N {
                split_vals.push(if x < N / 2 { 0.0 } else { 255.0 });
            }
        }
        let split_band = make_f32_band(N as u32, N as u32, &split_vals);
        let split_refs = [Some(&split_band)];
        let split_src = single_band_src(&split_refs, N as u32);
        let bytes =
            render_alpha_plane_n::<N>(&split_src, single_layout(N as u32), ResampleMode::Nearest);
        let plane = decode_f32_plane(&bytes);
        assert!((plane[0] - 0.0).abs() < 1e-4);
        assert!((plane[N - 1] - 255.0).abs() < 1e-4);

        // Buffered layout with 3x3 grid: center tile = 255, neighbor tiles = 64
        const TILE_PX: u32 = 12;
        let mut grid_bands = Vec::with_capacity(9);
        for idx in 0..9 {
            let val = if idx == 4 { 255.0 } else { 64.0 };
            grid_bands.push(make_const_band(TILE_PX, val));
        }
        let grid_refs: Vec<Option<&DecodedBand>> = grid_bands.iter().map(Some).collect();
        let grid_src = BandSource::new(
            3 * TILE_PX,
            3 * TILE_PX,
            TILE_PX,
            TILE_PX,
            0,
            0,
            3,
            3,
            &grid_refs,
        );
        let buffered_layout = PmTilesGridLayout {
            tile_px: TILE_PX,
            tile_size: TILE_PX,
            buffer: 2.0, // 12 + 2*2 = 16 == N
            ox: TILE_PX,
            oy: TILE_PX,
            grid_w: 3,
            grid_h: 3,
        };
        let buf_bytes = render_alpha_plane_n::<N>(&grid_src, buffered_layout, ResampleMode::Nearest);
        let buf_plane = decode_f32_plane(&buf_bytes);
        // Border pixel (0, 0) comes from neighbor tile (64.0); center pixel (8, 8) comes from center (255.0)
        assert!((buf_plane[0] - 64.0).abs() < 1e-4);
        assert!((buf_plane[8 * N + 8] - 255.0).abs() < 1e-4);
    }
}
