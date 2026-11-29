//! Core bbox/preview pixel rendering (GPU fast paths + CPU fallback).

use std::sync::Arc;

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{
    BandSource, ColorFormula, ColormapName, CustomColormap, OutputFormat, ResampleMode,
    fast_db_from_power,
};
use cogzilla_zonal::{HistDtype, PolygonMask, StatsOptions};

use crate::band_stats::gpu_band_stats_to_json;
use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TilerContext};
use crate::encode::encode_rgba_output;
use crate::error::TilerError as EngineError;

use super::coord_map::BboxCoordMap;
use super::core::BboxGridGeom;
use super::exact_f64::fetch_blocks_for_mask_mode;
use super::{BboxRenderOutput, paint_rgb_band_math};

#[allow(clippy::too_many_arguments)]
pub(super) async fn render_bbox_with_geom<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    native_preview: bool,
    w: usize,
    h: usize,
    _poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    fused_stats: Option<(&StatsOptions, &str)>,
    crs: cogzilla_proj::CrsModel,
    ifd_idx: usize,
    dlx: f64,
    dly: f64,
    geom: BboxGridGeom,
) -> Result<BboxRenderOutput, EngineError> {
    let BboxGridGeom {
        coord_map,
        footprint_sx,
        footprint_sy,
        widen_kernel,
        tx0,
        tx1,
        ty0,
        ty1,
        grid_w,
        grid_h,
    } = geom;
    let primary = &cogs[0];
    let ifd = &primary.index.ifds[ifd_idx];

    let grid_len = (grid_w * grid_h) as usize;
    let is_single_planar =
        cogs.len() == 1 && ifd.planar_config == cogzilla_tiff::PlanarConfig::Planar;

    // Validate 1-based band indices on both single- and multi-COG requests and collect unique
    // 0-based planes needed when a single COG is `PlanarConfig::Planar`.
    let mut planar_bands: Vec<u16> = Vec::new();
    let max_bands = if cogs.len() == 1 {
        ifd.samples_per_pixel
    } else {
        cogs.len() as u16
    };
    {
        let mut check_band = |b_1based: u16| -> Result<(), EngineError> {
            let b0 = b_1based.saturating_sub(1);
            if b_1based == 0 || b0 >= max_bands {
                return Err(EngineError::BadRequest(format!(
                    "band {} out of range (dataset has {} bands)",
                    b_1based, max_bands
                )));
            }
            if is_single_planar && !planar_bands.contains(&b0) {
                planar_bands.push(b0);
            }
            Ok(())
        };
        match bands {
            // A terrain algorithm over band math reads the bands of the band math.
            BandRequest::Dem { math: Some(prog), .. } | BandRequest::Terrain { math: Some(prog), .. } => {
                for &b in &prog.used_bands {
                    check_band(b)?;
                }
            }
            BandRequest::Single { band_1based, .. }
            | BandRequest::Terrain { band_1based, .. }
            | BandRequest::Dem { band_1based, .. } => check_band(*band_1based)?,
            BandRequest::Spectral { expr, bands_1based, .. } => {
                for &b in &bands_1based[..expr.required_bands()] {
                    check_band(b)?;
                }
            }
            BandRequest::SarRgb { bands_1based, .. } => {
                check_band(bands_1based[0])?;
                check_band(bands_1based[1])?;
            }
            BandRequest::Rgb { bands_1based, .. }
            | BandRequest::LuptonRgb { bands_1based, .. } => {
                check_band(bands_1based[0])?;
                check_band(bands_1based[1])?;
                check_band(bands_1based[2])?;
            }
            BandRequest::Pansharpen {
                bands_1based,
                band_count,
                ..
            } => {
                for &b in &bands_1based[..usize::from(*band_count)] {
                    check_band(b)?;
                }
            }
            BandRequest::CustomExpr { prog, .. } => {
                for &b in &prog.used_bands {
                    check_band(b)?;
                }
            }
            BandRequest::CustomExprRgb { progs, .. } => {
                for prog in progs {
                    for &b in &prog.used_bands {
                        check_band(b)?;
                    }
                }
            }
            BandRequest::CustomExprMulti { progs } => {
                for prog in progs {
                    for &b in &prog.used_bands {
                        check_band(b)?;
                    }
                }
            }
            BandRequest::MultiBand { bands_1based }
            | BandRequest::Speckle { bands_1based, .. } => {
                for &b in bands_1based {
                    check_band(b)?;
                }
            }
            BandRequest::Complex { band_1based, .. } => check_band(*band_1based)?,
            BandRequest::ComplexCoherence { bands_1based, .. } => {
                check_band(bands_1based[0])?;
                check_band(bands_1based[1])?;
            }
        }
    }

    // For single-COG RGBA / Gray+Alpha sources, capture the 1-based alpha band index and
    // include it in `planar_bands` when planar so intermediate translucency (1..254) can be
    // preserved on visual and `.npy` outputs.
    let alpha_band_info: Option<(u16, f32)> = if return_mask
        && cogs.len() == 1
        && fused_stats.is_none()
        && matches!(
            format,
            OutputFormat::Png | OutputFormat::Webp { .. } | OutputFormat::RawRgba | OutputFormat::Npy
        )
        && let Some(alpha_idx) =
            cogzilla_codec::alpha_channel_index(ifd.samples_per_pixel as usize, &ifd.extra_samples)
    {
        let alpha_b0 = alpha_idx as u16;
        if is_single_planar && !planar_bands.contains(&alpha_b0) {
            planar_bands.push(alpha_b0);
        }
        Some((alpha_b0 + 1, cogzilla_kernel::alpha_full_opaque(ifd.sample_type)))
    } else {
        None
    };

    // Skip block I/O completely for 0-band constant expressions (u_map/v_map already enforce
    // raster footprint + polygon bounds).
    let zero_band_expr = match bands {
        BandRequest::CustomExpr { prog, .. } => prog.used_bands.is_empty(),
        BandRequest::CustomExprRgb { progs, .. } => {
            progs.iter().all(|p| p.used_bands.is_empty())
        }
        BandRequest::CustomExprMulti { progs } => {
            progs.iter().all(|p| p.used_bands.is_empty())
        }
        _ => false,
    };

    // Fetch needed bands (single COG chunky/planar or multi-COG)
    let cog_tiles = if zero_band_expr {
        vec![Vec::new(); cogs.len()]
    } else if cogs.len() == 1 {
        if is_single_planar {
            let mut indices = Vec::with_capacity(grid_len * planar_bands.len().max(1));
            for &band in &planar_bands {
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        indices.push(Some(ifd.tile_index(tx, ty, band) as u32));
                    }
                }
            }
            vec![fetch_blocks_for_mask_mode(engine, &cogs[0], ifd_idx, &indices, return_mask).await?]
        } else {
            let mut indices = Vec::with_capacity(grid_len);
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                }
            }
            vec![fetch_blocks_for_mask_mode(engine, &cogs[0], ifd_idx, &indices, return_mask).await?]
        }
    } else {
        let mut indices = Vec::with_capacity(grid_len);
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
            }
        }
        futures_util::future::try_join_all(
            cogs.iter()
                .map(|c| fetch_blocks_for_mask_mode(engine, c, ifd_idx, &indices, return_mask)),
        )
        .await?
    };

    let ifd_width = ifd.width;
    let ifd_height = ifd.height;
    let ifd_tile_width = ifd.tile_width;
    let ifd_tile_height = ifd.tile_height;
    let num_cogs = cogs.len();
    let gpu_ifd_idx = if !return_mask && cogzilla_io::ifd_has_alpha_or_mask(ifd) {
        ifd_idx | 0x8000
    } else {
        ifd_idx
    };
    let band_scale_offsets: Vec<(f32, f32)> = if num_cogs > 1 {
        cogs.iter()
            .map(|c| {
                (
                    c.index.scales.first().copied().unwrap_or(1.0),
                    c.index.offsets.first().copied().unwrap_or(0.0),
                )
            })
            .collect()
    } else {
        let n = primary.index.scales.len().max(primary.index.offsets.len());
        (0..n)
            .map(|i| {
                (
                    primary.index.scales.get(i).copied().unwrap_or(1.0),
                    primary.index.offsets.get(i).copied().unwrap_or(0.0),
                )
            })
            .collect()
    };

    let native_dem_dxy: Option<(f32, f32)> = if native_preview {
        let full = primary.index.full_res();
        let rx = full.pixel_to_crs.a.hypot(full.pixel_to_crs.d) * (full.width as f64) / (w as f64);
        let ry = full.pixel_to_crs.b.hypot(full.pixel_to_crs.e) * (full.height as f64) / (h as f64);
        // In the raster's own units, as TiTiler divides by the transform's pixel size.
        Some((rx.max(1e-9) as f32, ry.max(1e-9) as f32))
    } else {
        None
    };
    let ground_meters_scale: Option<(f64, f64)> = if native_preview {
        if (crs.is_geographic() || matches!(crs, cogzilla_proj::CrsModel::Epsg3857))
            && primary.index.is_georeferenced
        {
            let full = primary.index.full_res();
            let wb = crs.wgs84_bounds(
                &full.pixel_to_crs,
                full.gcp_poly.as_deref(),
                full.width,
                full.height,
            );
            let mid_lat = 0.5 * (wb[1] + wb[3]);
            if crs.is_geographic() {
                Some(cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(mid_lat))
            } else {
                let c = mid_lat.to_radians().cos().max(1e-6);
                Some((c, c))
            }
        } else {
            None
        }
    } else if dst_crs.is_geographic() {
        Some(cogzilla_proj::Ellipsoid::WGS84.meters_per_degree(0.5 * (bbox[1] + bbox[3])))
    } else if matches!(dst_crs, cogzilla_proj::CrsModel::Epsg3857) {
        let c = cogzilla_proj::mercator_cos_lat(0.5 * (bbox[1] + bbox[3]));
        Some((c, c))
    } else {
        None
    };
    // Shrinking convolution requests stay on the CPU, which widens the kernel like GDAL (the
    // shaders keep the fixed taps).
    let gpu_ctx = engine.gpu.as_ref().filter(|_| !widen_kernel).map(|g| {
        let asset_ids: Vec<u64> = cogs.iter().map(|c| c.id).collect();
        (Arc::clone(g), Arc::clone(&engine.stats), primary.id, asset_ids)
    });
    let render_cpu = move |coord_map: BboxCoordMap,
                           cog_tiles: Vec<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>>,
                           bands: &BandRequest,
                           custom_lut: Option<&CustomColormap>,
                           color_formula: Option<&ColorFormula>,
                           fused_stats: Option<(&StatsOptions, &str)>|
          -> BboxRenderOutput {
        let ifd_w_i = ifd_width as i32;
        let ifd_h_i = ifd_height as i32;
        // Same-CRS boxes and previews have separable maps: lazily initialize the 2-pass separable
        // convolution sampler only when CPU rendering actually runs (zero allocation on GPU hits).
        // For `CubicSpline` and `Lanczos` at `scale <= 1.0` (`!widen_kernel`), `with_grid` turns
        // per-pixel 2D 4x4/6x6 sampling into two 1D passes (~8x faster on 1024x1024 Lanczos).
        // If `with_grid` declines (`> WIDE_GRID_MAX_PIXELS`) when `!widen_kernel`, return `None`
        // rather than falling back to `new_uncached`.
        let wide_cell: std::cell::OnceCell<Option<cogzilla_kernel::WidenedSampler>> =
            std::cell::OnceCell::new();
        let ms_wide_cell: std::cell::OnceCell<Option<cogzilla_kernel::WidenedSampler>> =
            std::cell::OnceCell::new();
        let init_wide = |mode: ResampleMode| -> Option<cogzilla_kernel::WidenedSampler> {
            let use_sep = matches!(coord_map, BboxCoordMap::Separable { .. })
                && matches!(mode, ResampleMode::CubicSpline | ResampleMode::Lanczos);
            if !widen_kernel && !use_sep {
                return None;
            }
            let grid = match &coord_map {
                BboxCoordMap::Separable { u_cols, v_rows } => {
                    cogzilla_kernel::WidenedSampler::with_grid(
                        mode,
                        footprint_sx,
                        footprint_sy,
                        u_cols.clone(),
                        v_rows.clone(),
                    )
                }
                _ => None,
            };
            if grid.is_some() {
                grid
            } else if widen_kernel {
                Some(cogzilla_kernel::WidenedSampler::new_uncached(
                    mode,
                    footprint_sx,
                    footprint_sy,
                ))
            } else {
                None
            }
        };
        let get_wide_for = |mode: ResampleMode| -> Option<&cogzilla_kernel::WidenedSampler> {
            if mode == resample {
                wide_cell.get_or_init(|| init_wide(mode)).as_ref()
            } else {
                ms_wide_cell.get_or_init(|| init_wide(mode)).as_ref()
            }
        };
        let get_wide = || -> Option<&cogzilla_kernel::WidenedSampler> { get_wide_for(resample) };
        let sample_mode = |src: &BandSource<'_>, u: f32, v: f32, mode: ResampleMode| -> f32 {
            if !u.is_finite() || !v.is_finite() {
                return f32::NAN;
            }
            if src.is_complex() {
                return cogzilla_kernel::sample_complex_general_scaled(
                    src,
                    u,
                    v,
                    footprint_sx,
                    footprint_sy,
                    mode,
                    cogzilla_raster::ComplexMode::Amplitude,
                );
            }
            match mode {
                ResampleMode::Nearest => {
                    let xi = (u + 0.5).floor() as i32;
                    let yi = (v + 0.5).floor() as i32;
                    if xi >= 0
                        && yi >= 0
                        && xi < ifd_w_i
                        && yi < ifd_h_i
                        && src.nodata_override.is_none()
                    {
                        src.sample_inbounds(xi as u32, yi as u32)
                    } else {
                        src.sample_checked(xi, yi)
                    }
                }
                ResampleMode::Bilinear
                | ResampleMode::Cubic
                | ResampleMode::CubicSpline
                | ResampleMode::Lanczos
                    if get_wide_for(mode).is_some() =>
                {
                    get_wide_for(mode).map_or(f32::NAN, |w| w.sample(src, u, v))
                }
                ResampleMode::Cubic => cogzilla_kernel::sample_cubic(src, u, v),
                ResampleMode::Bilinear => {
                    let x0_f = u.floor();
                    let y0_f = v.floor();
                    let fx = u - x0_f;
                    let fy = v - y0_f;
                    let x0 = x0_f as i32;
                    let y0 = y0_f as i32;
                    let (v00, v10, v01, v11) = if x0 >= 0
                        && y0 >= 0
                        && (x0 + 1) < ifd_w_i
                        && (y0 + 1) < ifd_h_i
                        && src.nodata_override.is_none()
                    {
                        src.sample_quad_inbounds(x0 as u32, y0 as u32)
                    } else {
                        (
                            src.sample_checked(x0, y0),
                            src.sample_checked(x0 + 1, y0),
                            src.sample_checked(x0, y0 + 1),
                            src.sample_checked(x0 + 1, y0 + 1),
                        )
                    };
                    let omx = 1.0 - fx;
                    let omy = 1.0 - fy;
                    // Fast branchless path when all 4 corners are valid (99.9% of interior pixels)
                    if !(v00.is_nan() || v10.is_nan() || v01.is_nan() || v11.is_nan()) {
                        let top = v00 * omx + v10 * fx;
                        let bot = v01 * omx + v11 * fx;
                        return top * omy + bot * fy;
                    }
                    let w_lim = src.ifd_w;
                    let h_lim = src.ifd_h;
                    let (mut sum, mut wsum, mut wtot) = (0.0f32, 0.0f32, 0.0f32);
                    for (rx, ry, val, wt) in [
                        (x0, y0, v00, omx * omy),
                        (x0 + 1, y0, v10, fx * omy),
                        (x0, y0 + 1, v01, omx * fy),
                        (x0 + 1, y0 + 1, v11, fx * fy),
                    ] {
                        if rx >= 0 && rx < w_lim && ry >= 0 && ry < h_lim {
                            wtot += wt;
                            if !val.is_nan() {
                                sum += val * wt;
                                wsum += wt;
                            }
                        }
                    }
                    if wsum >= 0.5 * wtot && wsum > 1e-6 { sum / wsum } else { f32::NAN }
                }
                other => cogzilla_kernel::sample_general_unwidened(
                    src,
                    u,
                    v,
                    footprint_sx,
                    footprint_sy,
                    other,
                ),
            }
        };
        let sample = |src: &BandSource<'_>, u: f32, v: f32| -> f32 {
            sample_mode(src, u, v, resample)
        };
        // The widened plane of a band on separable maps (`None` otherwise: sample per pixel).
        let plane_of = |src: &BandSource<'_>| get_wide().and_then(|wd| wd.grid_plane(src));

        let apply_source_unscale = unscale
            && (crate::cog::needs_source_unscale(bands, format)
                || custom_lut.is_some_and(CustomColormap::uses_direct_lookup));

        // Helper to build BandSource for 1-based band index across single (chunky/planar) or multi-COG
        let get_band_refs = |b_1based: u16,
                             _asset_slot: usize|
         -> (Vec<Option<&cogzilla_codec::DecodedBand>>, (f32, f32)) {
            let slot = (b_1based.saturating_sub(1) as usize).min(num_cogs.saturating_sub(1));
            let so = if !apply_source_unscale {
                (1.0, 0.0)
            } else if num_cogs > 1 {
                band_scale_offsets
                    .get(slot)
                    .copied()
                    .unwrap_or((1.0, 0.0))
            } else {
                band_scale_offsets
                    .get(b_1based.saturating_sub(1) as usize)
                    .copied()
                    .unwrap_or((1.0, 0.0))
            };
            let refs = if num_cogs > 1 {
                cog_tiles[slot]
                    .iter()
                    .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                    .collect()
            } else if is_single_planar {
                let b0 = b_1based.saturating_sub(1);
                if let Some(pos) = planar_bands.iter().position(|&b| b == b0) {
                    let start = pos * grid_len;
                    let end = (start + grid_len).min(cog_tiles[0].len());
                    cog_tiles[0][start..end]
                        .iter()
                        .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                        .collect()
                } else {
                    vec![None; grid_len]
                }
            } else {
                let b0 = b_1based.saturating_sub(1) as usize;
                cog_tiles[0]
                    .iter()
                    .map(|o| o.as_ref().and_then(|t| t.bands.get(b0)))
                    .collect()
            };
            (refs, so)
        };

        macro_rules! make_src {
            ($refs:expr) => {{
                let (ref blocks, (sc, off)) = *$refs;
                BandSource::new(
                    ifd_width,
                    ifd_height,
                    ifd_tile_width,
                    ifd_tile_height,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    blocks,
                )
                .with_nodata_override(nodata_override)
                .with_scale_offset(sc, off)
            }};
        }

        // Preserve continuous 0..255 alpha from RGBA / Gray+Alpha COGs when any intersecting
        // block has intermediate translucency (1..254). Returns `None` in O(blocks) for opaque
        // or binary 0/255 alpha tiles.
        let continuous_alpha: Option<Vec<f32>> =
            alpha_band_info.and_then(|(alpha_b1, full_opaque)| {
                let (refs, _) = get_band_refs(alpha_b1, 0);
                let alpha_src = BandSource::new(
                    ifd_width,
                    ifd_height,
                    ifd_tile_width,
                    ifd_tile_height,
                    tx0,
                    ty0,
                    grid_w,
                    grid_h,
                    &refs,
                )
                .with_scale_offset(255.0 / full_opaque, 0.0);
                if !cogzilla_kernel::has_intermediate_alpha(&alpha_src, full_opaque) {
                    return None;
                }
                if let Some(p) = plane_of(&alpha_src) {
                    Some(p[..w * h].to_vec())
                } else {
                    let mut buf = vec![0.0f32; w * h];
                    coord_map.for_each_uv(w, h, |i, u, v| {
                        let val = sample(&alpha_src, u, v);
                        buf[i] = if val.is_finite() { val } else { 0.0 };
                    });
                    Some(buf)
                }
            });

        // A terrain algorithm over band math reads it block by block as one band (lazily on CPU
        // fallback only; when GPU is active, `DemFromExpr` / `TerrainFromExpr` evaluates it in VRAM).
        let dem_math_cell: std::cell::OnceCell<Vec<Option<cogzilla_codec::DecodedBand>>> =
            std::cell::OnceCell::new();
        let dem_math_prog: Option<&cogzilla_kernel::ExprProgram> = match bands {
            BandRequest::Dem { math: Some(prog), .. } | BandRequest::Terrain { math: Some(prog), .. } => {
                Some(prog)
            }
            _ => None,
        };
        let get_dem_math_refs = || -> Option<Vec<Option<&cogzilla_codec::DecodedBand>>> {
            let prog = dem_math_prog?;
            let blocks = dem_math_cell.get_or_init(|| {
                let reads: Vec<_> = prog.used_bands.iter().map(|&b| get_band_refs(b, 0)).collect();
                let inputs: Vec<_> = reads
                    .iter()
                    .map(|(refs, (sc, off))| {
                        (
                            &refs[..],
                            nodata_override,
                            (*sc != 1.0 || *off != 0.0).then_some((*sc, *off)),
                        )
                    })
                    .collect();
                cogzilla_kernel::band_math_blocks(prog, &inputs)
            });
            Some(blocks.iter().map(Option::as_ref).collect())
        };
        macro_rules! dem_src {
            ($refs:expr, $storage:ident) => {{
                $storage = get_dem_math_refs();
                match &$storage {
                    Some(blocks) => BandSource::new(
                        ifd_width,
                        ifd_height,
                        ifd_tile_width,
                        ifd_tile_height,
                        tx0,
                        ty0,
                        grid_w,
                        grid_h,
                        blocks,
                    ),
                    None => make_src!($refs),
                }
            }};
        }

        // Sample a (w + 2*halo) x (h + 2*halo) ring by linearly extrapolating (u, v) `halo` px past
        // each edge so spatial stencils (3x3 DEM, multi-scale TPI, and up to 15x15 SAR speckle / coherence)
        // stay seamless across adjacent tiles and non-square bboxes.
        fn sample_halo_ring_with(
            w: usize,
            h: usize,
            coord_map: &BboxCoordMap,
            halo: usize,
            mut eval: impl FnMut(f32, f32) -> f32,
        ) -> Vec<f32> {
            let rw = w + 2 * halo;
            let rh = h + 2 * halo;
            let mut ring = vec![f32::NAN; rw * rh];
            coord_map.for_each_uv(w, h, |i, u, v| {
                let py = i / w;
                let px = i % w;
                ring[(py + halo) * rw + px + halo] = eval(u, v);
            });
            for py in 0..h {
                let rrow = (py + halo) * rw;
                let (u0, v0) = coord_map.uv(0, py, w, h);
                let (du_l, dv_l) = if w >= 2 {
                    let (u1, v1) = coord_map.uv(1, py, w, h);
                    (u1 - u0, v1 - v0)
                } else {
                    (0.0, 0.0)
                };
                let (ur0, vr0) = coord_map.uv(w - 1, py, w, h);
                let (du_r, dv_r) = if w >= 2 {
                    let (ur1, vr1) = coord_map.uv(w - 2, py, w, h);
                    (ur0 - ur1, vr0 - vr1)
                } else {
                    (0.0, 0.0)
                };
                for k in 1..=halo {
                    let kf = k as f32;
                    ring[rrow + halo - k] = eval(u0 - kf * du_l, v0 - kf * dv_l);
                    ring[rrow + halo + w - 1 + k] = eval(ur0 + kf * du_r, vr0 + kf * dv_r);
                }
            }
            let extrap_col_uv = |rx: usize, src_y0: usize, src_y1: usize| -> (f32, f32, f32, f32) {
                let px_signed = rx as isize - halo as isize;
                if px_signed < 0 {
                    let kf = (-px_signed) as f32;
                    let (a0, b0) = coord_map.uv(0, src_y0, w, h);
                    let (a1, b1) = coord_map.uv(0, src_y1, w, h);
                    if w >= 2 {
                        let (c0, d0) = coord_map.uv(1, src_y0, w, h);
                        let (c1, d1) = coord_map.uv(1, src_y1, w, h);
                        (a0 - kf * (c0 - a0), b0 - kf * (d0 - b0), a1 - kf * (c1 - a1), b1 - kf * (d1 - b1))
                    } else {
                        (a0, b0, a1, b1)
                    }
                } else if (px_signed as usize) >= w {
                    let kf = (px_signed as usize - (w - 1)) as f32;
                    let (a0, b0) = coord_map.uv(w - 1, src_y0, w, h);
                    let (a1, b1) = coord_map.uv(w - 1, src_y1, w, h);
                    if w >= 2 {
                        let (c0, d0) = coord_map.uv(w - 2, src_y0, w, h);
                        let (c1, d1) = coord_map.uv(w - 2, src_y1, w, h);
                        (a0 + kf * (a0 - c0), b0 + kf * (b0 - d0), a1 + kf * (a1 - c1), b1 + kf * (b1 - d1))
                    } else {
                        (a0, b0, a1, b1)
                    }
                } else {
                    let p = px_signed as usize;
                    let (a0, b0) = coord_map.uv(p, src_y0, w, h);
                    let (a1, b1) = coord_map.uv(p, src_y1, w, h);
                    (a0, b0, a1, b1)
                }
            };
            for rx in 0..rw {
                let (ut0, vt0, ut1, vt1) = extrap_col_uv(rx, 0, 1.min(h.saturating_sub(1)));
                let (ub0, vb0, ub1, vb1) = extrap_col_uv(rx, h.saturating_sub(1), h.saturating_sub(2));
                for k in 1..=halo {
                    let kf = k as f32;
                    let (du_t, dv_t) = if h >= 2 { (ut1 - ut0, vt1 - vt0) } else { (0.0, 0.0) };
                    let (du_b, dv_b) = if h >= 2 { (ub0 - ub1, vb0 - vb1) } else { (0.0, 0.0) };
                    ring[(halo - k) * rw + rx] = eval(ut0 - kf * du_t, vt0 - kf * dv_t);
                    ring[(halo + h - 1 + k) * rw + rx] = eval(ub0 + kf * du_b, vb0 + kf * dv_b);
                }
            }
            ring
        }
        let sample_halo_ring = |src: &BandSource<'_>, coord_map: &BboxCoordMap, halo: usize| -> Vec<f32> {
            sample_halo_ring_with(w, h, coord_map, halo, |u, v| {
                if src.is_complex() {
                    cogzilla_kernel::sample_complex_general_scaled(
                        src,
                        u,
                        v,
                        footprint_sx,
                        footprint_sy,
                        resample,
                        cogzilla_raster::ComplexMode::Intensity,
                    )
                } else {
                    sample(src, u, v)
                }
            })
        };
        let eval_complex_plane =
            |band_1based: u16, mode: cogzilla_raster::ComplexMode| -> Vec<f32> {
                let refs = get_band_refs(band_1based, 0);
                let src = make_src!(&refs);
                let mut plane = vec![f32::NAN; w * h];
                coord_map.for_each_uv(w, h, |i, u, v| {
                    plane[i] = cogzilla_kernel::sample_complex_general_scaled(
                        &src,
                        u,
                        v,
                        footprint_sx,
                        footprint_sy,
                        resample,
                        mode,
                    );
                });
                plane
            };
        let eval_complex_coherence_plane =
            |bands_1based: [u16; 2], window: u8| -> Vec<f32> {
                let halo = usize::from(window) / 2;
                let r1 = get_band_refs(bands_1based[0], 0);
                let r2 = get_band_refs(bands_1based[1], 1);
                let s1 = make_src!(&r1);
                let s2 = make_src!(&r2);
                let sample_complex_ring = |src: &BandSource<'_>| -> (Vec<f32>, Vec<f32>) {
                    let re_only = sample_halo_ring_with(w, h, &coord_map, halo, |u, v| {
                        cogzilla_kernel::sample_complex_pair_scaled(
                            src,
                            u,
                            v,
                            footprint_sx,
                            footprint_sy,
                            resample,
                        )
                        .0
                    });
                    let im_only = sample_halo_ring_with(w, h, &coord_map, halo, |u, v| {
                        cogzilla_kernel::sample_complex_pair_scaled(
                            src,
                            u,
                            v,
                            footprint_sx,
                            footprint_sy,
                            resample,
                        )
                        .1
                    });
                    (re_only, im_only)
                };
                let (re1, im1) = sample_complex_ring(&s1);
                let (re2, im2) = sample_complex_ring(&s2);
                cogzilla_kernel::eval_coherence_plane(&re1, &im1, &re2, &im2, w, h, halo)
            };
        let eval_expr_halo_plane = |prog: &cogzilla_kernel::ExprProgram| -> Vec<f32> {
            let halo = prog.halo_pixels();
            let rw = w + 2 * halo;
            let rh = h + 2 * halo;
            let ref_vecs: Vec<_> = prog
                .used_bands
                .iter()
                .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                .collect();
            let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
            let rings: Vec<Vec<f32>> = srcs
                .iter()
                .map(|s| sample_halo_ring(s, &coord_map, halo))
                .collect();
            let plane_refs: Vec<&[f32]> = rings.iter().map(Vec::as_slice).collect();
            let mut out_plane = vec![f32::NAN; w * h];
            prog.eval_plane_with_halo(&plane_refs, rw, rh, &mut out_plane);
            coord_map.for_each_uv(w, h, |i, u, _| {
                if u.is_nan() {
                    out_plane[i] = f32::NAN;
                }
            });
            out_plane
        };
        let eval_speckle_planes =
            |bands_1based: &[u16],
             algorithm: cogzilla_kernel::SpeckleAlgorithm,
             post: Option<cogzilla_kernel::SpectralExpr>|
             -> Vec<Vec<f32>> {
                let halo = algorithm.halo_pixels();
                let filter_alg = if post.is_some() && algorithm.to_db() {
                    algorithm.with_to_db(false)
                } else {
                    algorithm
                };
                let filtered: Vec<Vec<f32>> = bands_1based
                    .iter()
                    .enumerate()
                    .map(|(slot, &b1)| {
                        let refs = get_band_refs(b1, slot);
                        let src = make_src!(&refs);
                        let ring = sample_halo_ring(&src, &coord_map, halo);
                        cogzilla_kernel::speckle_filter_plane(&ring, w, h, filter_alg)
                    })
                    .collect();
                match post {
                    Some(expr) => cogzilla_kernel::apply_speckle_post_planes(&filtered, expr, false),
                    None => filtered,
                }
            };
        let eval_hpm_pansharpen_planes =
            |bands_1based: &[u16; 5],
             band_count: u8,
             params: &cogzilla_kernel::PansharpenParams,
             ms_resample: ResampleMode|
             -> [Vec<f32>; 3] {
                let count = usize::from(band_count);
                let halo = params.hpm_halo();
                let r0 = get_band_refs(bands_1based[0], 0);
                let r1 = get_band_refs(bands_1based[1], 1);
                let r2 = get_band_refs(bands_1based[2], 2);
                let r3 = (count == 5).then(|| get_band_refs(bands_1based[3], 3));
                let r_pan = get_band_refs(bands_1based[count - 1], count - 1);
                let s0 = make_src!(&r0);
                let s1 = make_src!(&r1);
                let s2 = make_src!(&r2);
                let s3 = r3.as_ref().map(|r| make_src!(r));
                let s_pan = make_src!(&r_pan);
                let npix = w * h;
                let mut ms_r = vec![f32::NAN; npix];
                let mut ms_g = vec![f32::NAN; npix];
                let mut ms_b = vec![f32::NAN; npix];
                let mut ms_nir = s3.as_ref().map(|_| vec![f32::NAN; npix]);
                coord_map.for_each_uv(w, h, |i, u, v| {
                    ms_r[i] = sample_mode(&s0, u, v, ms_resample);
                    ms_g[i] = sample_mode(&s1, u, v, ms_resample);
                    ms_b[i] = sample_mode(&s2, u, v, ms_resample);
                    if let (Some(src3), Some(nir_buf)) = (&s3, &mut ms_nir) {
                        nir_buf[i] = sample_mode(src3, u, v, ms_resample);
                    }
                });
                let pan_pad = sample_halo_ring(&s_pan, &coord_map, halo);
                let mut out_r = vec![f32::NAN; npix];
                let mut out_g = vec![f32::NAN; npix];
                let mut out_b = vec![f32::NAN; npix];
                cogzilla_kernel::pansharpen_hpm_strip(
                    &ms_r,
                    &ms_g,
                    &ms_b,
                    ms_nir.as_deref(),
                    &pan_pad,
                    w,
                    h,
                    halo,
                    params,
                    &mut out_r,
                    &mut out_g,
                    &mut out_b,
                );
                [out_r, out_g, out_b]
            };

        // The DEM grid's pixel size in its own system's units (degrees on a grid in degrees),
        // as TiTiler's slope divides by the transform's pixel size. For physical-metre algorithms
        // (`uses_ground_meters()`), geographic degrees convert to WGS84 ellipsoidal metres and
        // `EPSG:3857` Web Mercator metres scale by `cos(lat)`.
        let dem_dxy = |alg: cogzilla_kernel::DemAlgorithm| -> (f32, f32) {
            let (dx, dy) = native_dem_dxy
                .unwrap_or(((dlx.abs()).max(1e-9) as f32, (dly.abs()).max(1e-9) as f32));
            if alg.uses_ground_meters()
                && let Some((mx, my)) = ground_meters_scale
            {
                return ((dx as f64 * mx).max(1e-6) as f32, (dy as f64 * my).max(1e-6) as f32);
            }
            (dx, dy)
        };

        // Real RawF32 / Npy output for single-band / expression / DEM / Terrain / RGB requests
        if matches!(format, OutputFormat::RawF32 | OutputFormat::Npy) {
            if let Some((ref gpu, ref stats, primary_id, ref asset_ids)) = gpu_ctx {
                let single_band_key = |b1: u16| -> (u64, u16) {
                    if num_cogs > 1 {
                        let slot = (b1.saturating_sub(1) as usize).min(asset_ids.len().saturating_sub(1));
                        (asset_ids[slot], 0)
                    } else {
                        (primary_id, b1.saturating_sub(1))
                    }
                };
                let mb_key = |b1s: &[u16], srcs: &[BandSource<'_>]| {
                    (num_cogs == 1)
                        .then(|| {
                            crate::gpu::GpuBackend::multiband_key(
                                primary_id, gpu_ifd_idx, b1s, srcs,
                            )
                        })
                        .flatten()
                };
                let coords = coord_map.as_gpu_source(w, h);
                if format == OutputFormat::RawF32
                    && let Some((sopts, desc)) = fused_stats
                    && !sopts.categorical
                    && sopts.histogram_edges.is_none()
                {
                    use crate::gpu::{GpuBboxBands, GpuBboxOutput, GpuBboxResult};
                    let hist_bins = sopts.histogram_bins.clamp(1, 1000);
                    let stats_out = GpuBboxOutput::Stats {
                        resample,
                        num_bins: hist_bins,
                        hist_range: sopts.histogram_range,
                        percentiles: &sopts.percentiles,
                    };
                    let dispatch_spectral_stats = |expr, b1s: &[u16]| {
                        let ref_vecs: Vec<_> = b1s
                            .iter()
                            .enumerate()
                            .map(|(slot, &b)| get_band_refs(b, slot))
                            .collect();
                        let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                        gpu.try_render_bbox(
                            coords,
                            &GpuBboxBands::Spectral {
                                cache_key: mb_key(b1s, &srcs),
                                srcs: &srcs,
                                expr,
                            },
                            &stats_out,
                        )
                        .and_then(GpuBboxResult::into_stats)
                    };
                    let gpu_stats: Option<crate::gpu::GpuBandStats> = match bands {
                        BandRequest::Single { band_1based, .. } => {
                            let refs = get_band_refs(*band_1based, 0);
                            let src = make_src!(&refs);
                            let (cid, b0) = single_band_key(*band_1based);
                            gpu.try_render_bbox(
                                coords,
                                &GpuBboxBands::Single {
                                    cache_key: crate::gpu::GpuBackend::cog_slab_key(
                                        cid, ifd_idx, b0, &src,
                                    ),
                                    src: &src,
                                },
                                &stats_out,
                            )
                            .and_then(GpuBboxResult::into_stats)
                        }
                        BandRequest::CustomExpr { prog, .. } => {
                            let ref_vecs: Vec<_> = prog
                                .used_bands
                                .iter()
                                .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                .collect();
                            let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                            gpu.try_render_bbox(
                                coords,
                                &GpuBboxBands::Expr {
                                    cache_key: mb_key(&prog.used_bands, &srcs),
                                    srcs: &srcs,
                                    prog,
                                },
                                &stats_out,
                            )
                            .and_then(GpuBboxResult::into_stats)
                        }
                        BandRequest::Dem {
                            band_1based,
                            algorithm,
                            math,
                            ..
                        } => {
                            let (dx_m, dy_m) = dem_dxy(*algorithm);
                            let resolved_alg =
                                algorithm.resolve_for_pixel_size(0.5 * (dx_m + dy_m) as f64);
                            match math {
                                None => {
                                    let refs = get_band_refs(*band_1based, 0);
                                    let src = make_src!(&refs);
                                    let (cid, b0) = single_band_key(*band_1based);
                                    gpu.try_render_bbox(
                                        coords,
                                        &GpuBboxBands::Dem {
                                            cache_key: crate::gpu::GpuBackend::cog_slab_key(cid, ifd_idx, b0, &src),
                                            src: &src,
                                            algorithm: resolved_alg,
                                            dx_m,
                                            dy_m,
                                        },
                                        &stats_out,
                                    )
                                    .and_then(GpuBboxResult::into_stats)
                                }
                                Some(prog) => {
                                    let ref_vecs: Vec<_> = prog
                                        .used_bands
                                        .iter()
                                        .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                        .collect();
                                    let srcs: Vec<_> =
                                        ref_vecs.iter().map(|r| make_src!(r)).collect();
                                    gpu.try_render_bbox(
                                        coords,
                                        &GpuBboxBands::DemFromExpr {
                                            cache_key: mb_key(&prog.used_bands, &srcs),
                                            srcs: &srcs,
                                            prog,
                                            algorithm: resolved_alg,
                                            dx_m,
                                            dy_m,
                                        },
                                        &stats_out,
                                    )
                                    .and_then(GpuBboxResult::into_stats)
                                }
                            }
                        }
                        BandRequest::Spectral {
                            expr, bands_1based, ..
                        } => dispatch_spectral_stats(*expr, &bands_1based[..expr.required_bands()]),
                        BandRequest::Speckle {
                            bands_1based,
                            algorithm,
                            post,
                            ..
                        } if bands_1based.len() <= 8
                            && (!matches!(post, Some(cogzilla_kernel::SpectralExpr::SarRgb))
                                && (post.is_some() || bands_1based.len() == 1)) =>
                        {
                            let ref_vecs: Vec<_> = bands_1based
                                .iter()
                                .enumerate()
                                .map(|(slot, &b)| get_band_refs(b, slot))
                                .collect();
                            let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                            gpu.try_render_bbox(
                                coords,
                                &GpuBboxBands::Speckle {
                                    cache_key: mb_key(bands_1based, &srcs),
                                    srcs: &srcs,
                                    algorithm: *algorithm,
                                    post: *post,
                                },
                                &stats_out,
                            )
                            .and_then(GpuBboxResult::into_stats)
                        }
                        _ => None,
                    };
                    if let Some(gs) = gpu_stats {
                        stats
                            .gpu_dispatches
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return BboxRenderOutput::Stats(gpu_band_stats_to_json(
                            &gs,
                            w * h,
                            desc,
                            sopts,
                            sopts.hist_dtype.unwrap_or(HistDtype::Float32),
                            None,
                        ));
                    }
                }
                let f32_out = crate::gpu::GpuBboxOutput::F32 { resample };
                let dispatch_spectral_f32 = |expr, b1s: &[u16]| {
                    let ref_vecs: Vec<_> = b1s
                        .iter()
                        .enumerate()
                        .map(|(slot, &b)| get_band_refs(b, slot))
                        .collect();
                    let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                    gpu.try_render_bbox(
                        coords,
                        &crate::gpu::GpuBboxBands::Spectral {
                            cache_key: mb_key(b1s, &srcs),
                            srcs: &srcs,
                            expr,
                        },
                        &f32_out,
                    )
                    .and_then(crate::gpu::GpuBboxResult::into_bytes)
                };
                let gpu_raw: Option<Bytes> = match bands {
                    BandRequest::Single { band_1based, .. } => {
                        let refs = get_band_refs(*band_1based, 0);
                        let src = make_src!(&refs);
                        let (cid, b0) = single_band_key(*band_1based);
                        gpu.try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::Single {
                                cache_key: crate::gpu::GpuBackend::cog_slab_key(
                                    cid, ifd_idx, b0, &src,
                                ),
                                src: &src,
                            },
                            &f32_out,
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                    }
                    BandRequest::Dem {
                        band_1based,
                        algorithm,
                        rescale,
                        colormap,
                        math,
                    } => {
                        let (dx_m, dy_m) = dem_dxy(*algorithm);
                        let resolved_alg =
                            algorithm.resolve_for_pixel_size(0.5 * (dx_m + dy_m) as f64);
                        if resolved_alg.is_colorized_rgba() {
                            crate::gpu::GpuBackend::resolve_styled_rgb_lut(
                                *colormap,
                                custom_lut,
                                None,
                            )
                            .and_then(|rgb_lut| {
                                let style = cogzilla_kernel::SingleBandStyle {
                                    rescale_min: rescale.0,
                                    rescale_max: rescale.1,
                                    colormap: *colormap,
                                    resample,
                                    format,
                                };
                                let sr_out = crate::gpu::GpuBboxOutput::ShadedReliefF32 {
                                    style: &style,
                                    rgb_lut: &rgb_lut,
                                };
                                match math {
                                    None => {
                                        let refs = get_band_refs(*band_1based, 0);
                                        let src = make_src!(&refs);
                                        let (cid, b0) = single_band_key(*band_1based);
                                        gpu.try_render_bbox(
                                            coords,
                                            &crate::gpu::GpuBboxBands::Dem {
                                                cache_key: crate::gpu::GpuBackend::cog_slab_key(cid, ifd_idx, b0, &src),
                                                src: &src,
                                                algorithm: resolved_alg,
                                                dx_m,
                                                dy_m,
                                            },
                                            &sr_out,
                                        )
                                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                                    }
                                    Some(prog) => {
                                        let ref_vecs: Vec<_> = prog
                                            .used_bands
                                            .iter()
                                            .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                            .collect();
                                        let srcs: Vec<_> =
                                            ref_vecs.iter().map(|r| make_src!(r)).collect();
                                        gpu.try_render_bbox(
                                            coords,
                                            &crate::gpu::GpuBboxBands::DemFromExpr {
                                                cache_key: mb_key(&prog.used_bands, &srcs),
                                                srcs: &srcs,
                                                prog,
                                                algorithm: resolved_alg,
                                                dx_m,
                                                dy_m,
                                            },
                                            &sr_out,
                                        )
                                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                                    }
                                }
                            })
                        } else {
                            match math {
                                None => {
                                    let refs = get_band_refs(*band_1based, 0);
                                    let src = make_src!(&refs);
                                    let (cid, b0) = single_band_key(*band_1based);
                                    gpu.try_render_bbox(
                                        coords,
                                        &crate::gpu::GpuBboxBands::Dem {
                                            cache_key: crate::gpu::GpuBackend::cog_slab_key(cid, ifd_idx, b0, &src),
                                            src: &src,
                                            algorithm: resolved_alg,
                                            dx_m,
                                            dy_m,
                                        },
                                        &f32_out,
                                    )
                                    .and_then(crate::gpu::GpuBboxResult::into_bytes)
                                }
                                Some(prog) => {
                                    let ref_vecs: Vec<_> = prog
                                        .used_bands
                                        .iter()
                                        .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                        .collect();
                                    let srcs: Vec<_> =
                                        ref_vecs.iter().map(|r| make_src!(r)).collect();
                                    gpu.try_render_bbox(
                                        coords,
                                        &crate::gpu::GpuBboxBands::DemFromExpr {
                                            cache_key: mb_key(&prog.used_bands, &srcs),
                                            srcs: &srcs,
                                            prog,
                                            algorithm: resolved_alg,
                                            dx_m,
                                            dy_m,
                                        },
                                        &f32_out,
                                    )
                                    .and_then(crate::gpu::GpuBboxResult::into_bytes)
                                }
                            }
                        }
                    }
                    BandRequest::Terrain {
                        band_1based,
                        algorithm,
                        math,
                    } if custom_lut.is_none() && color_formula.is_none() => match math {
                        None => {
                            let refs = get_band_refs(*band_1based, 0);
                            let src = make_src!(&refs);
                            let (cid, b0) = single_band_key(*band_1based);
                            gpu.try_render_bbox(
                                coords,
                                &crate::gpu::GpuBboxBands::Terrain {
                                    cache_key: crate::gpu::GpuBackend::cog_slab_key(cid, ifd_idx, b0, &src),
                                    src: &src,
                                    algorithm: *algorithm,
                                },
                                &f32_out,
                            )
                            .and_then(crate::gpu::GpuBboxResult::into_bytes)
                        }
                        Some(prog) => {
                            let ref_vecs: Vec<_> = prog
                                .used_bands
                                .iter()
                                .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                .collect();
                            let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                            gpu.try_render_bbox(
                                coords,
                                &crate::gpu::GpuBboxBands::TerrainFromExpr {
                                    cache_key: mb_key(&prog.used_bands, &srcs),
                                    srcs: &srcs,
                                    prog,
                                    algorithm: *algorithm,
                                },
                                &f32_out,
                            )
                            .and_then(crate::gpu::GpuBboxResult::into_bytes)
                        }
                    },
                    BandRequest::CustomExpr { prog, .. } => {
                        let ref_vecs: Vec<_> = prog
                            .used_bands
                            .iter()
                            .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                            .collect();
                        let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                        gpu.try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::Expr {
                                cache_key: mb_key(&prog.used_bands, &srcs),
                                srcs: &srcs,
                                prog,
                            },
                            &f32_out,
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                    }
                    BandRequest::Spectral {
                        expr, bands_1based, ..
                    } => dispatch_spectral_f32(*expr, &bands_1based[..expr.required_bands()]),
                    BandRequest::Rgb { bands_1based, .. } => {
                        let r0 = get_band_refs(bands_1based[0], 0);
                        let r1 = get_band_refs(bands_1based[1], 1);
                        let r2 = get_band_refs(bands_1based[2], 2);
                        let srcs = [make_src!(&r0), make_src!(&r1), make_src!(&r2)];
                        gpu.try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::MultiBand {
                                cache_key: mb_key(bands_1based, &srcs),
                                srcs: &srcs,
                            },
                            &f32_out,
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                    }
                    BandRequest::LuptonRgb {
                        bands_1based,
                        params,
                    } if custom_lut.is_none() => {
                        let r0 = get_band_refs(bands_1based[0], 0);
                        let r1 = get_band_refs(bands_1based[1], 1);
                        let r2 = get_band_refs(bands_1based[2], 2);
                        let srcs = [make_src!(&r0), make_src!(&r1), make_src!(&r2)];
                        gpu.try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::Rgb {
                                cache_key: mb_key(bands_1based, &srcs),
                                srcs: &srcs,
                            },
                            &crate::gpu::GpuBboxOutput::LuptonF32 { params, resample },
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                    }
                    BandRequest::MultiBand { bands_1based } => {
                        if bands_1based.is_empty() || bands_1based.len() > 8 {
                            None
                        } else {
                            let ref_vecs: Vec<_> = bands_1based
                                .iter()
                                .enumerate()
                                .map(|(slot, &b)| get_band_refs(b, slot))
                                .collect();
                            let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                            gpu.try_render_bbox(
                                coords,
                                &crate::gpu::GpuBboxBands::MultiBand {
                                    cache_key: mb_key(bands_1based, &srcs),
                                    srcs: &srcs,
                                },
                                &f32_out,
                            )
                            .and_then(crate::gpu::GpuBboxResult::into_bytes)
                        }
                    }
                    BandRequest::CustomExprRgb { progs, .. } => {
                        let mut unique_bands: Vec<u16> = Vec::new();
                        for prog in progs {
                            for &b in &prog.used_bands {
                                if !unique_bands.contains(&b) {
                                    unique_bands.push(b);
                                }
                            }
                        }
                        if unique_bands.is_empty() || unique_bands.len() > 8 {
                            None
                        } else {
                            let ref_vecs: Vec<_> = unique_bands
                                .iter()
                                .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                .collect();
                            let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                            gpu.try_render_bbox(
                                coords,
                                &crate::gpu::GpuBboxBands::ExprRgb {
                                    cache_key: mb_key(&unique_bands, &srcs),
                                    unique_bands: &unique_bands,
                                    srcs: &srcs,
                                    progs,
                                },
                                &f32_out,
                            )
                            .and_then(crate::gpu::GpuBboxResult::into_bytes)
                        }
                    }
                    BandRequest::Speckle {
                        bands_1based,
                        algorithm,
                        post,
                        ..
                    } if !bands_1based.is_empty() && bands_1based.len() <= 8 => {
                        let ref_vecs: Vec<_> = bands_1based
                            .iter()
                            .enumerate()
                            .map(|(slot, &b)| get_band_refs(b, slot))
                            .collect();
                        let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                        gpu.try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::Speckle {
                                cache_key: mb_key(bands_1based, &srcs),
                                srcs: &srcs,
                                algorithm: *algorithm,
                                post: *post,
                            },
                            &f32_out,
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                    }
                    BandRequest::Pansharpen {
                        bands_1based,
                        band_count,
                        params,
                        ms_resample,
                        ..
                    } => {
                        let count = usize::from(*band_count);
                        let ms_count = count.saturating_sub(1);
                        let ms_refs: Vec<_> = bands_1based[..ms_count]
                            .iter()
                            .enumerate()
                            .map(|(slot, &b)| get_band_refs(b, slot))
                            .collect();
                        let ms_srcs: Vec<_> = ms_refs.iter().map(|r| make_src!(r)).collect();
                        let pan_refs = get_band_refs(bands_1based[count - 1], count - 1);
                        let pan_src = make_src!(&pan_refs);
                        let (pan_cid, pan_b0) = single_band_key(bands_1based[count - 1]);
                        gpu.try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::Pansharpen {
                                ms_cache_key: mb_key(&bands_1based[..ms_count], &ms_srcs),
                                ms_srcs: &ms_srcs,
                                pan_cog_id: pan_cid,
                                pan_ifd_idx: gpu_ifd_idx,
                                pan_band0: pan_b0,
                                pan_src: &pan_src,
                            },
                            &crate::gpu::GpuBboxOutput::PansharpenF32 {
                                params,
                                ms_resample: *ms_resample,
                                pan_resample: resample,
                            },
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                    }
                    _ => None,
                };
                if let Some(raw) = gpu_raw {
                    stats
                        .gpu_dispatches
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if format == OutputFormat::Npy {
                        let nb = bands.output_bands();
                        return BboxRenderOutput::Bytes(
                            cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
                                raw,
                                nb,
                                h as u32,
                                w as u32,
                                continuous_alpha.as_deref(),
                                return_mask,
                            ),
                        );
                    }
                    return BboxRenderOutput::Bytes(raw);
                }
            }

            let mut out = BytesMut::with_capacity(w * h * 4);
            match bands {
                BandRequest::Dem {
                    band_1based,
                    algorithm,
                    rescale,
                    colormap,
                    ..
                } => {
                    let refs = get_band_refs(*band_1based, 0);
                    let dem_refs_storage;
                    let src = dem_src!(&refs, dem_refs_storage);
                    if algorithm.is_colorized_rgba() {
                        let halo = algorithm.halo_pixels().max(1) as usize;
                        let ring = sample_halo_ring(&src, &coord_map, halo);
                        let rw = w + 2 * halo;
                        let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                        let lut_rgb = &colormap.lut().rgb;
                        let horizon_rgba = if algorithm.uses_horizon_lighting() {
                            let (dx_m, dy_m) = dem_dxy(*algorithm);
                            let all_fin = ring.iter().all(|v| v.is_finite());
                            Some(cogzilla_kernel::eval_shaded_relief_horizon_plane(
                                &ring,
                                w,
                                h,
                                halo,
                                dx_m,
                                dy_m,
                                rescale.0,
                                inv,
                                lut_rgb,
                                custom_lut,
                                *algorithm,
                                all_fin,
                            ))
                        } else {
                            None
                        };
                        let mut g_plane = Vec::with_capacity(w * h * 4);
                        let mut b_plane = Vec::with_capacity(w * h * 4);
                        for py in 0..h {
                            let r0 = (py + halo - 1) * rw;
                            let r1 = (py + halo) * rw;
                            let r2 = (py + halo + 1) * rw;
                            for px in 0..w {
                                let [r, g, b, a] = if let Some(ref h_rgba) = horizon_rgba {
                                    h_rgba[py * w + px]
                                } else {
                                    let c = px + halo;
                                    cogzilla_kernel::eval_shaded_relief_pixel(
                                        ring[r0 + c],
                                        ring[r1 + c - 1],
                                        ring[r1 + c],
                                        ring[r1 + c + 1],
                                        ring[r2 + c],
                                        rescale.0,
                                        inv,
                                        lut_rgb,
                                        custom_lut,
                                        *algorithm,
                                    )
                                };
                                if a == 0 {
                                    out.put_slice(&f32::NAN.to_le_bytes());
                                    g_plane.extend_from_slice(&f32::NAN.to_le_bytes());
                                    b_plane.extend_from_slice(&f32::NAN.to_le_bytes());
                                } else {
                                    out.put_slice(&(r as f32).to_le_bytes());
                                    g_plane.extend_from_slice(&(g as f32).to_le_bytes());
                                    b_plane.extend_from_slice(&(b as f32).to_le_bytes());
                                }
                            }
                        }
                        out.put_slice(&g_plane);
                        out.put_slice(&b_plane);
                    } else if algorithm.is_horizon() {
                        let halo = algorithm.halo_pixels().max(1) as usize;
                        let ring = sample_halo_ring(&src, &coord_map, halo);
                        let (dx_m, dy_m) = dem_dxy(*algorithm);
                        for val in cogzilla_kernel::eval_horizon_plane(
                            &ring, w, h, halo, dx_m, dy_m, *algorithm,
                        ) {
                            out.put_slice(&val.to_le_bytes());
                        }
                    } else if let cogzilla_raster::DemAlgorithm::Tpi { radius, normalize, .. } =
                        algorithm.resolve_for_pixel_size(dem_dxy(*algorithm).0 as f64)
                        && radius > 1
                    {
                        let halo = usize::from(radius);
                        let ring = sample_halo_ring(&src, &coord_map, halo);
                        let (dx_m, dy_m) = dem_dxy(*algorithm);
                        let inv_r = if normalize {
                            1.0 / ((radius as f32) * (0.5 * (dx_m + dy_m)).max(1e-9))
                        } else {
                            1.0
                        };
                        for val in cogzilla_kernel::eval_tpi_windowed(&ring, w, h, halo) {
                            out.put_slice(&(val * inv_r).to_le_bytes());
                        }
                    } else {
                        let ring = sample_halo_ring(&src, &coord_map, 1);
                        let rw = w + 2;
                        let (dx_m, dy_m) = dem_dxy(*algorithm);
                        let resolved = algorithm.resolve_for_pixel_size(0.5 * (dx_m + dy_m) as f64);
                        let (inv_dx, inv_dy) = (1.0 / dx_m, 1.0 / dy_m);
                        for py in 0..h {
                            let r0 = py * rw;
                            let r1 = (py + 1) * rw;
                            let r2 = (py + 2) * rw;
                            for px in 0..w {
                                let val = cogzilla_kernel::eval_dem_stencil(
                                    cogzilla_kernel::DemStencil3x3::from_ring(&ring, r0, r1, r2, px + 1),
                                    inv_dx,
                                    inv_dy,
                                    resolved,
                                );
                                out.put_slice(&val.to_le_bytes());
                            }
                        }
                    }
                }
                BandRequest::Single { band_1based, .. } => {
                    let refs = get_band_refs(*band_1based, 0);
                    let src = make_src!(&refs);
                    if let Some(p) = plane_of(&src) {
                        for v in &p[..w * h] {
                            out.put_slice(&v.to_le_bytes());
                        }
                    } else {
                        coord_map.for_each_uv(w, h, |_, u, v| {
                            out.put_slice(&sample(&src, u, v).to_le_bytes());
                        });
                    }
                }
                BandRequest::Terrain {
                    band_1based,
                    algorithm,
                    ..
                } => {
                    let refs = get_band_refs(*band_1based, 0);
                    let dem_refs_storage;
                    let src = dem_src!(&refs, dem_refs_storage);
                    let mut g_plane = Vec::with_capacity(w * h * 4);
                    let mut b_plane = Vec::with_capacity(w * h * 4);
                    coord_map.for_each_uv(w, h, |_, u, v| {
                        let elev = sample(&src, u, v);
                        if elev.is_nan() {
                            out.put_slice(&f32::NAN.to_le_bytes());
                            g_plane.extend_from_slice(&f32::NAN.to_le_bytes());
                            b_plane.extend_from_slice(&f32::NAN.to_le_bytes());
                        } else {
                            let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(*algorithm, elev);
                            out.put_slice(&(r as f32).to_le_bytes());
                            g_plane.extend_from_slice(&(g as f32).to_le_bytes());
                            b_plane.extend_from_slice(&(b as f32).to_le_bytes());
                        }
                    });
                    out.put_slice(&g_plane);
                    out.put_slice(&b_plane);
                }
                BandRequest::CustomExpr { prog, .. } => {
                    if prog.halo_pixels() > 0 {
                        let plane = eval_expr_halo_plane(prog);
                        for v in plane {
                            out.put_slice(&v.to_le_bytes());
                        }
                    } else {
                        let ref_vecs: Vec<_> = prog
                            .used_bands
                            .iter()
                            .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                            .collect();
                        let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                        let mut vals = [0.0f32; 16];
                        let nb = srcs.len().min(16);
                        coord_map.for_each_uv(w, h, |_, u, v| {
                            if u.is_nan() {
                                out.put_slice(&f32::NAN.to_le_bytes());
                                return;
                            }
                            for k in 0..nb {
                                vals[k] = sample(&srcs[k], u, v);
                            }
                            out.put_slice(&prog.eval(&vals[..nb]).to_le_bytes());
                        });
                    }
                }
                BandRequest::CustomExprRgb { progs, .. } => {
                    for prog in progs {
                        if prog.halo_pixels() > 0 {
                            let plane = eval_expr_halo_plane(prog);
                            for v in plane {
                                out.put_slice(&v.to_le_bytes());
                            }
                        } else {
                            let ref_vecs: Vec<_> = prog
                                .used_bands
                                .iter()
                                .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                .collect();
                            let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                            let mut vals = [0.0f32; 16];
                            let nb = srcs.len().min(16);
                            coord_map.for_each_uv(w, h, |_, u, v| {
                                if u.is_nan() {
                                    out.put_slice(&f32::NAN.to_le_bytes());
                                    return;
                                }
                                for k in 0..nb {
                                    vals[k] = sample(&srcs[k], u, v);
                                }
                                out.put_slice(&prog.eval(&vals[..nb]).to_le_bytes());
                            });
                        }
                    }
                }
                BandRequest::Spectral {
                    expr, bands_1based, ..
                } => {
                    let nb = expr.required_bands();
                    let ref_vecs: Vec<_> = bands_1based[..nb]
                        .iter()
                        .enumerate()
                        .map(|(slot, &b)| get_band_refs(b, slot))
                        .collect();
                    let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                    let mut vals = [0.0f32; 4];
                    coord_map.for_each_uv(w, h, |_, u, v| {
                        let mut nan = false;
                        for (slot, s) in srcs.iter().enumerate() {
                            let val = sample(s, u, v);
                            if val.is_nan() {
                                nan = true;
                                break;
                            }
                            vals[slot] = val;
                        }
                        let out_v = if nan { f32::NAN } else { expr.eval_slice(&vals[..nb]) };
                        out.put_slice(&out_v.to_le_bytes());
                    });
                }
                BandRequest::LuptonRgb {
                    bands_1based,
                    params,
                } => {
                    let r0 = get_band_refs(bands_1based[0], 0);
                    let r1 = get_band_refs(bands_1based[1], 1);
                    let r2 = get_band_refs(bands_1based[2], 2);
                    let s0 = make_src!(&r0);
                    let s1 = make_src!(&r1);
                    let s2 = make_src!(&r2);
                    let mut g_plane = Vec::with_capacity(w * h * 4);
                    let mut b_plane = Vec::with_capacity(w * h * 4);
                    out.reserve(w * h * 8);
                    coord_map.for_each_uv(w, h, |_, u, v| {
                        let r = sample(&s0, u, v);
                        let g = sample(&s1, u, v);
                        let b = sample(&s2, u, v);
                        if !r.is_finite() && !g.is_finite() && !b.is_finite() {
                            out.put_slice(&f32::NAN.to_le_bytes());
                            g_plane.extend_from_slice(&f32::NAN.to_le_bytes());
                            b_plane.extend_from_slice(&f32::NAN.to_le_bytes());
                        } else {
                            let [rf, gf, bf] = cogzilla_kernel::lupton_rgb_f32(
                                if r.is_finite() { r } else { s0.nodata_fill() },
                                if g.is_finite() { g } else { s1.nodata_fill() },
                                if b.is_finite() { b } else { s2.nodata_fill() },
                                params,
                            );
                            out.put_slice(&rf.to_le_bytes());
                            g_plane.extend_from_slice(&gf.to_le_bytes());
                            b_plane.extend_from_slice(&bf.to_le_bytes());
                        }
                    });
                    out.put_slice(&g_plane);
                    out.put_slice(&b_plane);
                }
                BandRequest::Rgb { bands_1based, .. } => {
                    let r0 = get_band_refs(bands_1based[0], 0);
                    let r1 = get_band_refs(bands_1based[1], 1);
                    let r2 = get_band_refs(bands_1based[2], 2);
                    let srcs = [make_src!(&r0), make_src!(&r1), make_src!(&r2)];
                    out.reserve(w * h * 8);
                    for s in &srcs {
                        if let Some(p) = plane_of(s) {
                            for v in &p[..w * h] {
                                out.put_slice(&v.to_le_bytes());
                            }
                            continue;
                        }
                        coord_map.for_each_uv(w, h, |_, u, v| {
                            out.put_slice(&sample(s, u, v).to_le_bytes());
                        });
                    }
                }
                BandRequest::SarRgb { bands_1based, .. } => {
                    let r0 = get_band_refs(bands_1based[0], 0);
                    let r1 = get_band_refs(bands_1based[1], 1);
                    let s0 = make_src!(&r0);
                    let s1 = make_src!(&r1);
                    let mut vh_plane = Vec::with_capacity(w * h * 4);
                    let mut diff_plane = Vec::with_capacity(w * h * 4);
                    out.reserve(w * h * 8);
                    coord_map.for_each_uv(w, h, |_, u, v| {
                        let vv = fast_db_from_power(sample(&s0, u, v));
                        let vh = fast_db_from_power(sample(&s1, u, v));
                        out.put_slice(&vv.to_le_bytes());
                        vh_plane.extend_from_slice(&vh.to_le_bytes());
                        diff_plane.extend_from_slice(&(vv - vh).to_le_bytes());
                    });
                    out.put_slice(&vh_plane);
                    out.put_slice(&diff_plane);
                }
                BandRequest::CustomExprMulti { progs } => {
                    out.reserve(w * h * 4 * progs.len().saturating_sub(1));
                    for prog in progs {
                        if prog.halo_pixels() > 0 {
                            let plane = eval_expr_halo_plane(prog);
                            for v in plane {
                                out.put_slice(&v.to_le_bytes());
                            }
                        } else {
                            let ref_vecs: Vec<_> = prog
                                .used_bands
                                .iter()
                                .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                .collect();
                            let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                            let mut vals = [0.0f32; 16];
                            let nb = srcs.len().min(16);
                            coord_map.for_each_uv(w, h, |_, u, v| {
                                if u.is_nan() {
                                    out.put_slice(&f32::NAN.to_le_bytes());
                                    return;
                                }
                                for k in 0..nb {
                                    vals[k] = sample(&srcs[k], u, v);
                                }
                                out.put_slice(&prog.eval(&vals[..nb]).to_le_bytes());
                            });
                        }
                    }
                }
                BandRequest::MultiBand { bands_1based } => {
                    out.reserve(w * h * 4 * bands_1based.len().saturating_sub(1));
                    for (slot, &b1) in bands_1based.iter().enumerate() {
                        let r = get_band_refs(b1, slot);
                        let s = make_src!(&r);
                        if let Some(p) = plane_of(&s) {
                            for v in &p[..w * h] {
                                out.put_slice(&v.to_le_bytes());
                            }
                        } else {
                            coord_map.for_each_uv(w, h, |_, u, v| {
                                out.put_slice(&sample(&s, u, v).to_le_bytes());
                            });
                        }
                    }
                }
                BandRequest::Speckle {
                    bands_1based,
                    algorithm,
                    post,
                    ..
                } => {
                    let planes = eval_speckle_planes(bands_1based, *algorithm, *post);
                    out.reserve(w * h * 4 * planes.len().saturating_sub(1));
                    for plane in &planes {
                        for &v in &plane[..w * h] {
                            out.put_slice(&v.to_le_bytes());
                        }
                    }
                }
                BandRequest::Pansharpen {
                    bands_1based,
                    band_count,
                    params,
                    ms_resample,
                    ..
                } => {
                    if params.method == cogzilla_kernel::PansharpenMethod::Hpm {
                        let [r_plane, g_plane, b_plane] =
                            eval_hpm_pansharpen_planes(bands_1based, *band_count, params, *ms_resample);
                        out.reserve(w * h * 8);
                        for v in r_plane {
                            out.put_slice(&v.to_le_bytes());
                        }
                        for v in g_plane {
                            out.put_slice(&v.to_le_bytes());
                        }
                        for v in b_plane {
                            out.put_slice(&v.to_le_bytes());
                        }
                    } else {
                        let count = usize::from(*band_count);
                        let r0 = get_band_refs(bands_1based[0], 0);
                        let r1 = get_band_refs(bands_1based[1], 1);
                        let r2 = get_band_refs(bands_1based[2], 2);
                        let r3 = (count == 5).then(|| get_band_refs(bands_1based[3], 3));
                        let r_pan = get_band_refs(bands_1based[count - 1], count - 1);
                        let s0 = make_src!(&r0);
                        let s1 = make_src!(&r1);
                        let s2 = make_src!(&r2);
                        let s3 = r3.as_ref().map(|r| make_src!(r));
                        let s_pan = make_src!(&r_pan);
                        let mut g_plane = Vec::with_capacity(w * h * 4);
                        let mut b_plane = Vec::with_capacity(w * h * 4);
                        out.reserve(w * h * 8);
                        coord_map.for_each_uv(w, h, |_, u, v| {
                            let [ro, go, bo] = cogzilla_kernel::pansharpen_pixel(
                                sample_mode(&s0, u, v, *ms_resample),
                                sample_mode(&s1, u, v, *ms_resample),
                                sample_mode(&s2, u, v, *ms_resample),
                                s3.as_ref().map(|s| sample_mode(s, u, v, *ms_resample)),
                                sample(&s_pan, u, v),
                                params,
                            );
                            out.put_slice(&ro.to_le_bytes());
                            g_plane.extend_from_slice(&go.to_le_bytes());
                            b_plane.extend_from_slice(&bo.to_le_bytes());
                        });
                        out.put_slice(&g_plane);
                        out.put_slice(&b_plane);
                    }
                }
                BandRequest::Complex {
                    band_1based,
                    mode,
                    ..
                } => {
                    let plane = eval_complex_plane(*band_1based, *mode);
                    for &v in &plane[..w * h] {
                        out.put_slice(&v.to_le_bytes());
                    }
                }
                BandRequest::ComplexCoherence {
                    bands_1based,
                    window,
                    ..
                } => {
                    let plane = eval_complex_coherence_plane(*bands_1based, *window);
                    for &v in &plane[..w * h] {
                        out.put_slice(&v.to_le_bytes());
                    }
                }
            }
            let raw = out.freeze();
            if format == OutputFormat::Npy {
                let nb = bands.output_bands();
                return BboxRenderOutput::Bytes(
                    cogzilla_kernel::wrap_raw_f32_as_npy_with_alpha_mask(
                        raw,
                        nb,
                        h as u32,
                        w as u32,
                        continuous_alpha.as_deref(),
                        return_mask,
                    ),
                );
            }
            return BboxRenderOutput::Bytes(raw);
        }

        let cf_single_lut: Option<[u8; 256]> = if custom_lut.is_none()
            && (matches!(
                bands,
                BandRequest::Single { .. }
                    | BandRequest::Complex { .. }
                    | BandRequest::ComplexCoherence { .. }
                    | BandRequest::CustomExpr { .. }
                    | BandRequest::Spectral { .. }
                    | BandRequest::Speckle { .. }
            ) || matches!(bands, BandRequest::Dem { algorithm, .. } if !algorithm.is_colorized_rgba()))
        {
            color_formula.map(|cf| {
                let mut t = [0u8; 256];
                for i in 0..256 {
                    let mut px = [i as u8, i as u8, i as u8, 255];
                    cf.apply_buffer_in_place(&mut px, 4);
                    t[i] = px[0];
                }
                t
            })
        } else {
            None
        };
        let map_color = |v: f32, rmin: f32, inv: f32, default_cmap: ColormapName| -> [u8; 4] {
            if let Some(cmap) = custom_lut {
                cmap.lookup(v, rmin, inv)
            } else {
                let mut idx = ((v - rmin) * inv).clamp(0.0, 255.0) as usize;
                if let Some(ref cf_lut) = cf_single_lut {
                    idx = cf_lut[idx] as usize;
                }
                default_cmap.lut().rgba_u32[idx].to_le_bytes()
            }
        };

        if continuous_alpha.is_none()
            && matches!(
                format,
                OutputFormat::Png
                    | OutputFormat::Webp { .. }
                    | OutputFormat::Jpeg { .. }
                    | OutputFormat::RawRgba
            )
            && let Some((ref gpu, ref stats, primary_id, ref asset_ids)) = gpu_ctx
        {
            let single_band_key = |b1: u16| -> (u64, u16) {
                if num_cogs > 1 {
                    let slot = (b1.saturating_sub(1) as usize).min(asset_ids.len().saturating_sub(1));
                    (asset_ids[slot], 0)
                } else {
                    (primary_id, b1.saturating_sub(1))
                }
            };
            let mb_key = |b1s: &[u16], srcs: &[BandSource<'_>]| {
                (num_cogs == 1)
                    .then(|| {
                        crate::gpu::GpuBackend::multiband_key(
                            primary_id, gpu_ifd_idx, b1s, srcs,
                        )
                    })
                    .flatten()
            };
            let coords = coord_map.as_gpu_source(w, h);
            let dispatch_spectral_rgba = |expr, b1s: &[u16], rescale: (f32, f32), colormap| {
                crate::gpu::GpuBackend::resolve_styled_rgb_lut(
                    colormap,
                    custom_lut,
                    color_formula,
                )
                .and_then(|rgb_lut| {
                    let ref_vecs: Vec<_> = b1s
                        .iter()
                        .enumerate()
                        .map(|(slot, &b)| get_band_refs(b, slot))
                        .collect();
                    let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                    let style = cogzilla_kernel::SingleBandStyle {
                        rescale_min: rescale.0,
                        rescale_max: rescale.1,
                        colormap,
                        resample,
                        format,
                    };
                    gpu.try_render_bbox(
                        coords,
                        &crate::gpu::GpuBboxBands::Spectral {
                            cache_key: mb_key(b1s, &srcs),
                            srcs: &srcs,
                            expr,
                        },
                        &crate::gpu::GpuBboxOutput::StyledLut {
                            style: &style,
                            rgb_lut: &rgb_lut,
                            return_mask,
                        },
                    )
                    .and_then(crate::gpu::GpuBboxResult::into_bytes)
                })
            };
            let gpu_out: Option<Bytes> = match bands {
                BandRequest::Single {
                    band_1based,
                    rescale,
                    colormap,
                } => crate::gpu::GpuBackend::resolve_styled_rgb_lut(
                    *colormap,
                    custom_lut,
                    color_formula,
                )
                .and_then(|rgb_lut| {
                    let refs = get_band_refs(*band_1based, 0);
                    let src = make_src!(&refs);
                    let style = cogzilla_kernel::SingleBandStyle {
                        rescale_min: rescale.0,
                        rescale_max: rescale.1,
                        colormap: *colormap,
                        resample,
                        format,
                    };
                    let (cid, b0) = single_band_key(*band_1based);
                    gpu.try_render_bbox(
                        coords,
                        &crate::gpu::GpuBboxBands::Single {
                            cache_key: crate::gpu::GpuBackend::cog_slab_key(
                                cid, ifd_idx, b0, &src,
                            ),
                            src: &src,
                        },
                        &crate::gpu::GpuBboxOutput::StyledLut {
                            style: &style,
                            rgb_lut: &rgb_lut,
                            return_mask,
                        },
                    )
                    .and_then(crate::gpu::GpuBboxResult::into_bytes)
                }),
                BandRequest::Dem {
                    band_1based,
                    algorithm,
                    rescale,
                    colormap,
                    math,
                } => {
                    let (dx_m, dy_m) = dem_dxy(*algorithm);
                    let resolved_alg =
                        algorithm.resolve_for_pixel_size(0.5 * (dx_m + dy_m) as f64);
                    let lut_cf = if resolved_alg.is_colorized_rgba() {
                        None
                    } else {
                        color_formula
                    };
                    crate::gpu::GpuBackend::resolve_styled_rgb_lut(
                        *colormap,
                        custom_lut,
                        lut_cf,
                    )
                    .and_then(|rgb_lut| {
                        let style = cogzilla_kernel::SingleBandStyle {
                            rescale_min: rescale.0,
                            rescale_max: rescale.1,
                            colormap: *colormap,
                            resample,
                            format,
                        };
                        let out_spec = if resolved_alg.is_colorized_rgba() {
                            crate::gpu::GpuBboxOutput::StyledShadedRelief {
                                style: &style,
                                rgb_lut: &rgb_lut,
                                color_formula,
                                return_mask,
                            }
                        } else {
                            crate::gpu::GpuBboxOutput::StyledLut {
                                style: &style,
                                rgb_lut: &rgb_lut,
                                return_mask,
                            }
                        };
                        match math {
                            None => {
                                let refs = get_band_refs(*band_1based, 0);
                                let src = make_src!(&refs);
                                let (cid, b0) = single_band_key(*band_1based);
                                gpu.try_render_bbox(
                                    coords,
                                    &crate::gpu::GpuBboxBands::Dem {
                                        cache_key: crate::gpu::GpuBackend::cog_slab_key(cid, ifd_idx, b0, &src),
                                        src: &src,
                                        algorithm: resolved_alg,
                                        dx_m,
                                        dy_m,
                                    },
                                    &out_spec,
                                )
                                .and_then(crate::gpu::GpuBboxResult::into_bytes)
                            }
                            Some(prog) => {
                                let ref_vecs: Vec<_> = prog
                                    .used_bands
                                    .iter()
                                    .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                    .collect();
                                let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                                gpu.try_render_bbox(
                                    coords,
                                    &crate::gpu::GpuBboxBands::DemFromExpr {
                                        cache_key: mb_key(&prog.used_bands, &srcs),
                                        srcs: &srcs,
                                        prog,
                                        algorithm: resolved_alg,
                                        dx_m,
                                        dy_m,
                                    },
                                    &out_spec,
                                )
                                .and_then(crate::gpu::GpuBboxResult::into_bytes)
                            }
                        }
                    })
                }
                BandRequest::Terrain {
                    band_1based,
                    algorithm,
                    math,
                } if custom_lut.is_none() && color_formula.is_none() => match math {
                    None => {
                        let refs = get_band_refs(*band_1based, 0);
                        let src = make_src!(&refs);
                        let (cid, b0) = single_band_key(*band_1based);
                        gpu.try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::Terrain {
                                cache_key: crate::gpu::GpuBackend::cog_slab_key(cid, ifd_idx, b0, &src),
                                src: &src,
                                algorithm: *algorithm,
                            },
                            &crate::gpu::GpuBboxOutput::StyledTerrain {
                                resample,
                                format,
                                return_mask,
                            },
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                    }
                    Some(prog) => {
                        let ref_vecs: Vec<_> = prog
                            .used_bands
                            .iter()
                            .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                            .collect();
                        let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                        gpu.try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::TerrainFromExpr {
                                cache_key: mb_key(&prog.used_bands, &srcs),
                                srcs: &srcs,
                                prog,
                                algorithm: *algorithm,
                            },
                            &crate::gpu::GpuBboxOutput::StyledTerrain {
                                resample,
                                format,
                                return_mask,
                            },
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                    }
                },
                BandRequest::CustomExpr {
                    prog,
                    rescale,
                    colormap,
                } => crate::gpu::GpuBackend::resolve_styled_rgb_lut(
                    *colormap,
                    custom_lut,
                    color_formula,
                )
                .and_then(|rgb_lut| {
                    let ref_vecs: Vec<_> = prog
                        .used_bands
                        .iter()
                        .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                        .collect();
                    let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                    let style = cogzilla_kernel::SingleBandStyle {
                        rescale_min: rescale.0,
                        rescale_max: rescale.1,
                        colormap: *colormap,
                        resample,
                        format,
                    };
                    gpu.try_render_bbox(
                        coords,
                        &crate::gpu::GpuBboxBands::Expr {
                            cache_key: mb_key(&prog.used_bands, &srcs),
                            srcs: &srcs,
                            prog,
                        },
                        &crate::gpu::GpuBboxOutput::StyledLut {
                            style: &style,
                            rgb_lut: &rgb_lut,
                            return_mask,
                        },
                    )
                    .and_then(crate::gpu::GpuBboxResult::into_bytes)
                }),
                BandRequest::CustomExprRgb {
                    progs,
                    rescale_min,
                    rescale_max,
                } if custom_lut.is_none() => {
                    let mut unique_bands: Vec<u16> = Vec::new();
                    for prog in progs {
                        for &b in &prog.used_bands {
                            if !unique_bands.contains(&b) {
                                unique_bands.push(b);
                            }
                        }
                    }
                    if unique_bands.is_empty() || unique_bands.len() > 8 {
                        None
                    } else {
                        let ref_vecs: Vec<_> = unique_bands
                            .iter()
                            .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                            .collect();
                        let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                        let style = cogzilla_kernel::RgbStyle {
                            rescale_min: *rescale_min,
                            rescale_max: *rescale_max,
                            resample,
                            format,
                        };
                        gpu.try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::ExprRgb {
                                cache_key: mb_key(&unique_bands, &srcs),
                                unique_bands: &unique_bands,
                                srcs: &srcs,
                                progs,
                            },
                            &crate::gpu::GpuBboxOutput::StyledRgb {
                                style: &style,
                                color_formula,
                                return_mask,
                            },
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                    }
                }
                BandRequest::Rgb {
                    bands_1based,
                    rescale_min,
                    rescale_max,
                } if custom_lut.is_none() => {
                    let r0 = get_band_refs(bands_1based[0], 0);
                    let r1 = get_band_refs(bands_1based[1], 1);
                    let r2 = get_band_refs(bands_1based[2], 2);
                    let srcs = [make_src!(&r0), make_src!(&r1), make_src!(&r2)];
                    let style = cogzilla_kernel::RgbStyle {
                        rescale_min: *rescale_min,
                        rescale_max: *rescale_max,
                        resample,
                        format,
                    };
                    gpu.try_render_bbox(
                        coords,
                        &crate::gpu::GpuBboxBands::Rgb {
                            cache_key: mb_key(bands_1based, &srcs),
                            srcs: &srcs,
                        },
                        &crate::gpu::GpuBboxOutput::StyledRgb {
                            style: &style,
                            color_formula,
                            return_mask,
                        },
                    )
                    .and_then(crate::gpu::GpuBboxResult::into_bytes)
                }
                BandRequest::SarRgb {
                    bands_1based,
                    rescale_min,
                    rescale_max,
                } if custom_lut.is_none() => {
                    let r0 = get_band_refs(bands_1based[0], 0);
                    let r1 = get_band_refs(bands_1based[1], 1);
                    let srcs = [make_src!(&r0), make_src!(&r1)];
                    let style = cogzilla_kernel::RgbStyle {
                        rescale_min: *rescale_min,
                        rescale_max: *rescale_max,
                        resample,
                        format,
                    };
                    gpu.try_render_bbox(
                        coords,
                        &crate::gpu::GpuBboxBands::SarRgb {
                            cache_key: mb_key(bands_1based, &srcs),
                            srcs: &srcs,
                        },
                        &crate::gpu::GpuBboxOutput::StyledRgb {
                            style: &style,
                            color_formula,
                            return_mask,
                        },
                    )
                    .and_then(crate::gpu::GpuBboxResult::into_bytes)
                }
                BandRequest::LuptonRgb {
                    bands_1based,
                    params,
                } if custom_lut.is_none() => {
                    let r0 = get_band_refs(bands_1based[0], 0);
                    let r1 = get_band_refs(bands_1based[1], 1);
                    let r2 = get_band_refs(bands_1based[2], 2);
                    let srcs = [make_src!(&r0), make_src!(&r1), make_src!(&r2)];
                    gpu.try_render_bbox(
                        coords,
                        &crate::gpu::GpuBboxBands::Rgb {
                            cache_key: mb_key(bands_1based, &srcs),
                            srcs: &srcs,
                        },
                        &crate::gpu::GpuBboxOutput::StyledLuptonRgb {
                            params,
                            resample,
                            format,
                            color_formula,
                            return_mask,
                        },
                    )
                    .and_then(crate::gpu::GpuBboxResult::into_bytes)
                }
                BandRequest::Spectral {
                    expr,
                    bands_1based,
                    rescale,
                    colormap,
                } => dispatch_spectral_rgba(
                    *expr,
                    &bands_1based[..expr.required_bands()],
                    *rescale,
                    *colormap,
                ),
                BandRequest::Speckle {
                    bands_1based,
                    algorithm,
                    post,
                    rescale_min,
                    rescale_max,
                    colormap,
                } if !bands_1based.is_empty() && bands_1based.len() <= 8 => {
                    let out_3 = matches!(post, Some(cogzilla_kernel::SpectralExpr::SarRgb))
                        || (post.is_none() && bands_1based.len() >= 3);
                    let out_1 = post.is_some() && !out_3 || (post.is_none() && bands_1based.len() == 1);
                    if out_1 {
                        let style = cogzilla_kernel::SingleBandStyle {
                            rescale_min: rescale_min[0],
                            rescale_max: rescale_max[0],
                            colormap: *colormap,
                            resample,
                            format,
                        };
                        if let Some(lut) = crate::gpu::GpuBackend::resolve_styled_rgb_lut(
                            *colormap,
                            custom_lut,
                            color_formula,
                        ) {
                            let ref_vecs: Vec<_> = bands_1based
                                .iter()
                                .enumerate()
                                .map(|(slot, &b)| get_band_refs(b, slot))
                                .collect();
                            let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                            gpu.try_render_bbox(
                                coords,
                                &crate::gpu::GpuBboxBands::Speckle {
                                    cache_key: mb_key(bands_1based, &srcs),
                                    srcs: &srcs,
                                    algorithm: *algorithm,
                                    post: *post,
                                },
                                &crate::gpu::GpuBboxOutput::StyledLut {
                                    style: &style,
                                    rgb_lut: &lut,
                                    return_mask,
                                },
                            )
                            .and_then(crate::gpu::GpuBboxResult::into_bytes)
                        } else {
                            None
                        }
                    } else if out_3 && custom_lut.is_none() {
                        let style = cogzilla_kernel::RgbStyle {
                            rescale_min: *rescale_min,
                            rescale_max: *rescale_max,
                            resample,
                            format,
                        };
                        let ref_vecs: Vec<_> = bands_1based
                            .iter()
                            .enumerate()
                            .map(|(slot, &b)| get_band_refs(b, slot))
                            .collect();
                        let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                        gpu.try_render_bbox(
                            coords,
                            &crate::gpu::GpuBboxBands::Speckle {
                                cache_key: mb_key(bands_1based, &srcs),
                                srcs: &srcs,
                                algorithm: *algorithm,
                                post: *post,
                            },
                            &crate::gpu::GpuBboxOutput::StyledRgb {
                                style: &style,
                                color_formula,
                                return_mask,
                            },
                        )
                        .and_then(crate::gpu::GpuBboxResult::into_bytes)
                    } else {
                        None
                    }
                }
                BandRequest::Pansharpen {
                    bands_1based,
                    band_count,
                    params,
                    ms_resample,
                    rescale_min,
                    rescale_max,
                } if custom_lut.is_none() => {
                    let count = usize::from(*band_count);
                    let ms_count = count.saturating_sub(1);
                    let ms_refs: Vec<_> = bands_1based[..ms_count]
                        .iter()
                        .enumerate()
                        .map(|(slot, &b)| get_band_refs(b, slot))
                        .collect();
                    let ms_srcs: Vec<_> = ms_refs.iter().map(|r| make_src!(r)).collect();
                    let pan_refs = get_band_refs(bands_1based[count - 1], count - 1);
                    let pan_src = make_src!(&pan_refs);
                    let (pan_cid, pan_b0) = single_band_key(bands_1based[count - 1]);
                    gpu.try_render_bbox(
                        coords,
                        &crate::gpu::GpuBboxBands::Pansharpen {
                            ms_cache_key: mb_key(&bands_1based[..ms_count], &ms_srcs),
                            ms_srcs: &ms_srcs,
                            pan_cog_id: pan_cid,
                            pan_ifd_idx: gpu_ifd_idx,
                            pan_band0: pan_b0,
                            pan_src: &pan_src,
                        },
                        &crate::gpu::GpuBboxOutput::StyledPansharpen {
                            params,
                            ms_resample: *ms_resample,
                            pan_resample: resample,
                            rescale_min: *rescale_min,
                            rescale_max: *rescale_max,
                            format,
                            color_formula,
                            return_mask,
                        },
                    )
                    .and_then(crate::gpu::GpuBboxResult::into_bytes)
                }
                _ => None,
            };
            if let Some(bytes) = gpu_out {
                stats
                    .gpu_dispatches
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return BboxRenderOutput::Bytes(bytes);
            }
        }

        let mut rgba = vec![0u8; w * h * 4];
        match bands {
            BandRequest::Single {
                band_1based,
                rescale,
                colormap,
            } => {
                let refs = get_band_refs(*band_1based, 0);
                let src = make_src!(&refs);
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                if let Some(p) = plane_of(&src) {
                    for (i, &v) in p[..w * h].iter().enumerate() {
                        if !v.is_nan() {
                            let [r, g, b, a] = map_color(v, rescale.0, inv, *colormap);
                            rgba[i * 4] = r;
                            rgba[i * 4 + 1] = g;
                            rgba[i * 4 + 2] = b;
                            rgba[i * 4 + 3] = a;
                        }
                    }
                } else {
                    coord_map.for_each_uv(w, h, |i, u, v| {
                        let val = sample(&src, u, v);
                        if !val.is_nan() {
                            let [r, g, b, a] = map_color(val, rescale.0, inv, *colormap);
                            rgba[i * 4] = r;
                            rgba[i * 4 + 1] = g;
                            rgba[i * 4 + 2] = b;
                            rgba[i * 4 + 3] = a;
                        }
                    });
                }
            }
            BandRequest::Terrain {
                band_1based,
                algorithm,
                ..
            } => {
                let refs = get_band_refs(*band_1based, 0);
                let dem_refs_storage;
                let src = dem_src!(&refs, dem_refs_storage);
                coord_map.for_each_uv(w, h, |i, u, v| {
                    let val = sample(&src, u, v);
                    if !val.is_nan() {
                        let [r, g, b] = cogzilla_kernel::encode_terrain_pixel(*algorithm, val);
                        rgba[i * 4] = r;
                        rgba[i * 4 + 1] = g;
                        rgba[i * 4 + 2] = b;
                        rgba[i * 4 + 3] = 255;
                    }
                });
            }
            BandRequest::Dem {
                band_1based,
                algorithm,
                rescale,
                colormap,
                ..
            } => {
                let refs = get_band_refs(*band_1based, 0);
                let dem_refs_storage;
                let src = dem_src!(&refs, dem_refs_storage);
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                if algorithm.is_colorized_rgba() {
                    let halo = algorithm.halo_pixels().max(1) as usize;
                    let ring = sample_halo_ring(&src, &coord_map, halo);
                    let rw = w + 2 * halo;
                    let lut_rgb = &colormap.lut().rgb;
                    if algorithm.uses_horizon_lighting() {
                        let (dx_m, dy_m) = dem_dxy(*algorithm);
                        let all_fin = ring.iter().all(|v| v.is_finite());
                        let h_rgba = cogzilla_kernel::eval_shaded_relief_horizon_plane(
                            &ring,
                            w,
                            h,
                            halo,
                            dx_m,
                            dy_m,
                            rescale.0,
                            inv,
                            lut_rgb,
                            custom_lut,
                            *algorithm,
                            all_fin,
                        );
                        for (i, c) in h_rgba.iter().enumerate() {
                            rgba[i * 4..i * 4 + 4].copy_from_slice(c);
                        }
                    } else {
                        for py in 0..h {
                            let r0 = (py + halo - 1) * rw;
                            let r1 = (py + halo) * rw;
                            let r2 = (py + halo + 1) * rw;
                            for px in 0..w {
                                let cx = px + halo;
                                let c = cogzilla_kernel::eval_shaded_relief_pixel(
                                    ring[r0 + cx],
                                    ring[r1 + cx - 1],
                                    ring[r1 + cx],
                                    ring[r1 + cx + 1],
                                    ring[r2 + cx],
                                    rescale.0,
                                    inv,
                                    lut_rgb,
                                    custom_lut,
                                    *algorithm,
                                );
                                let i = py * w + px;
                                rgba[i * 4..i * 4 + 4].copy_from_slice(&c);
                            }
                        }
                    }
                } else if algorithm.is_horizon() {
                    let halo = algorithm.halo_pixels().max(1) as usize;
                    let ring = sample_halo_ring(&src, &coord_map, halo);
                    let (dx_m, dy_m) = dem_dxy(*algorithm);
                    let plane = cogzilla_kernel::eval_horizon_plane(
                        &ring, w, h, halo, dx_m, dy_m, *algorithm,
                    );
                    for (i, v) in plane.into_iter().enumerate() {
                        if !v.is_nan() {
                            let [r, g, b, a] = map_color(v, rescale.0, inv, *colormap);
                            rgba[i * 4] = r;
                            rgba[i * 4 + 1] = g;
                            rgba[i * 4 + 2] = b;
                            rgba[i * 4 + 3] = a;
                        }
                    }
                } else if let cogzilla_raster::DemAlgorithm::Tpi { radius, normalize, .. } =
                    algorithm.resolve_for_pixel_size(dem_dxy(*algorithm).0 as f64)
                    && radius > 1
                {
                    let halo = usize::from(radius);
                    let ring = sample_halo_ring(&src, &coord_map, halo);
                    let (dx_m, dy_m) = dem_dxy(*algorithm);
                    let inv_r = if normalize {
                        1.0 / ((radius as f32) * (0.5 * (dx_m + dy_m)).max(1e-9))
                    } else {
                        1.0
                    };
                    let plane = cogzilla_kernel::eval_tpi_windowed(&ring, w, h, halo);
                    for (i, v) in plane.into_iter().enumerate() {
                        if !v.is_nan() {
                            let [r, g, b, a] = map_color(v * inv_r, rescale.0, inv, *colormap);
                            rgba[i * 4] = r;
                            rgba[i * 4 + 1] = g;
                            rgba[i * 4 + 2] = b;
                            rgba[i * 4 + 3] = a;
                        }
                    }
                } else {
                    let ring = sample_halo_ring(&src, &coord_map, 1);
                    let rw = w + 2;
                    let (dx_m, dy_m) = dem_dxy(*algorithm);
                    let resolved = algorithm.resolve_for_pixel_size(0.5 * (dx_m + dy_m) as f64);
                    let (inv_dx, inv_dy) = (1.0 / dx_m, 1.0 / dy_m);
                    for py in 0..h {
                        let r0 = py * rw;
                        let r1 = (py + 1) * rw;
                        let r2 = (py + 2) * rw;
                        for px in 0..w {
                            let v = cogzilla_kernel::eval_dem_stencil(
                                cogzilla_kernel::DemStencil3x3::from_ring(&ring, r0, r1, r2, px + 1),
                                inv_dx,
                                inv_dy,
                                resolved,
                            );
                            if !v.is_nan() {
                                let i = py * w + px;
                                let [r, g, b, a] = map_color(v, rescale.0, inv, *colormap);
                                rgba[i * 4] = r;
                                rgba[i * 4 + 1] = g;
                                rgba[i * 4 + 2] = b;
                                rgba[i * 4 + 3] = a;
                            }
                        }
                    }
                }
            }
            BandRequest::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                let r0 = get_band_refs(bands_1based[0], 0);
                let r1 = get_band_refs(bands_1based[1], 1);
                let r2 = get_band_refs(bands_1based[2], 2);
                let s0 = make_src!(&r0);
                let s1 = make_src!(&r1);
                let s2 = make_src!(&r2);
                let inv = [
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
                ];
                let fill = [s0.nodata_fill(), s1.nodata_fill(), s2.nodata_fill()];
                if let (Some(p0), Some(p1), Some(p2)) = (plane_of(&s0), plane_of(&s1), plane_of(&s2)) {
                    let n = w * h;
                    let px = rgba[..n * 4].chunks_exact_mut(4);
                    for (((o, &r), &g), &b) in px.zip(&p0[..n]).zip(&p1[..n]).zip(&p2[..n]) {
                        if !(r.is_nan() && g.is_nan() && b.is_nan()) {
                            let r = if r.is_nan() { fill[0] } else { r };
                            let g = if g.is_nan() { fill[1] } else { g };
                            let b = if b.is_nan() { fill[2] } else { b };
                            o[0] = ((r - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                            o[1] = ((g - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                            o[2] = ((b - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                            o[3] = 255;
                        }
                    }
                } else {
                    coord_map.for_each_uv(w, h, |i, u, v| {
                        let r = sample(&s0, u, v);
                        let g = sample(&s1, u, v);
                        let b = sample(&s2, u, v);
                        if !(r.is_nan() && g.is_nan() && b.is_nan()) {
                            let r = if r.is_nan() { fill[0] } else { r };
                            let g = if g.is_nan() { fill[1] } else { g };
                            let b = if b.is_nan() { fill[2] } else { b };
                            rgba[i * 4] = ((r - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                            rgba[i * 4 + 1] = ((g - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                            rgba[i * 4 + 2] = ((b - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                            rgba[i * 4 + 3] = 255;
                        }
                    });
                }
            }
            BandRequest::SarRgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => {
                let r0 = get_band_refs(bands_1based[0], 0);
                let r1 = get_band_refs(bands_1based[1], 1);
                let s0 = make_src!(&r0);
                let s1 = make_src!(&r1);
                let inv = [
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
                ];
                coord_map.for_each_uv(w, h, |i, u, v| {
                    let vv = fast_db_from_power(sample(&s0, u, v));
                    let vh = fast_db_from_power(sample(&s1, u, v));
                    if !vv.is_nan() && !vh.is_nan() {
                        rgba[i * 4] = ((vv - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 1] = ((vh - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 2] =
                            (((vv - vh) - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 3] = 255;
                    }
                });
            }
            BandRequest::CustomExpr {
                prog,
                rescale,
                colormap,
            } => {
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                if prog.halo_pixels() > 0 {
                    let plane = eval_expr_halo_plane(prog);
                    for (i, &val) in plane.iter().enumerate() {
                        if !val.is_nan() {
                            let [r, g, b, a] = map_color(val, rescale.0, inv, *colormap);
                            rgba[i * 4] = r;
                            rgba[i * 4 + 1] = g;
                            rgba[i * 4 + 2] = b;
                            rgba[i * 4 + 3] = a;
                        }
                    }
                } else {
                    let ref_vecs: Vec<_> = prog
                        .used_bands
                        .iter()
                        .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                        .collect();
                    let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                    let mut vals = [0.0f32; 16];
                    let nb = srcs.len().min(16);
                    coord_map.for_each_uv(w, h, |i, u, v| {
                        if u.is_nan() {
                            return;
                        }
                        for k in 0..nb {
                            vals[k] = sample(&srcs[k], u, v);
                        }
                        let val = prog.eval(&vals[..nb]);
                        if !val.is_nan() {
                            let [r, g, b, a] = map_color(val, rescale.0, inv, *colormap);
                            rgba[i * 4] = r;
                            rgba[i * 4 + 1] = g;
                            rgba[i * 4 + 2] = b;
                            rgba[i * 4 + 3] = a;
                        }
                    });
                }
            }
            BandRequest::CustomExprRgb {
                progs,
                rescale_min,
                rescale_max,
            } => {
                let inv = [
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
                ];
                if progs.iter().any(|p| p.halo_pixels() > 0) {
                    let ch_planes: [Vec<f32>; 3] = std::array::from_fn(|c| {
                        if progs[c].halo_pixels() > 0 {
                            eval_expr_halo_plane(&progs[c])
                        } else {
                            let ref_vecs: Vec<_> = progs[c]
                                .used_bands
                                .iter()
                                .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                .collect();
                            let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                            let mut plane = vec![f32::NAN; w * h];
                            let mut vals = [0.0f32; 16];
                            let nb = srcs.len().min(16);
                            coord_map.for_each_uv(w, h, |i, u, v| {
                                if u.is_nan() {
                                    return;
                                }
                                for k in 0..nb {
                                    vals[k] = sample(&srcs[k], u, v);
                                }
                                plane[i] = progs[c].eval(&vals[..nb]);
                            });
                            plane
                        }
                    });
                    for i in 0..(w * h) {
                        let r = ch_planes[0][i];
                        let g = ch_planes[1][i];
                        let b = ch_planes[2][i];
                        if r.is_nan() || g.is_nan() || b.is_nan() {
                            continue;
                        }
                        rgba[i * 4] = ((r - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 1] = ((g - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 2] = ((b - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                        rgba[i * 4 + 3] = 255;
                    }
                } else {
                    let all_refs: Vec<Vec<_>> = progs
                        .iter()
                        .map(|prog| {
                            prog.used_bands
                                .iter()
                                .map(|&b| get_band_refs(b, b.saturating_sub(1) as usize))
                                .collect()
                        })
                        .collect();
                    let all_srcs: Vec<Vec<_>> = all_refs
                        .iter()
                        .map(|rvec| rvec.iter().map(|r| make_src!(r)).collect())
                        .collect();
                    paint_rgb_band_math(
                        progs,
                        &all_srcs,
                        &sample,
                        &coord_map,
                        w,
                        h,
                        *rescale_min,
                        inv,
                        &mut rgba,
                    );
                }
            }
            BandRequest::Spectral {
                expr,
                bands_1based,
                rescale,
                colormap,
            } => {
                let nb = expr.required_bands();
                let ref_vecs: Vec<_> = bands_1based[..nb]
                    .iter()
                    .enumerate()
                    .map(|(slot, &b)| get_band_refs(b, slot))
                    .collect();
                let srcs: Vec<_> = ref_vecs.iter().map(|r| make_src!(r)).collect();
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                let mut vals = [0.0f32; 4];
                coord_map.for_each_uv(w, h, |i, u, v| {
                    let mut nan = false;
                    for (slot, s) in srcs.iter().enumerate() {
                        let val = sample(s, u, v);
                        if val.is_nan() {
                            nan = true;
                            break;
                        }
                        vals[slot] = val;
                    }
                    if !nan {
                        let out_v = expr.eval_slice(&vals[..nb]);
                        if !out_v.is_nan() {
                            let [r, g, b, al] = map_color(out_v, rescale.0, inv, *colormap);
                            rgba[i * 4] = r;
                            rgba[i * 4 + 1] = g;
                            rgba[i * 4 + 2] = b;
                            rgba[i * 4 + 3] = al;
                        }
                    }
                });
            }
            BandRequest::LuptonRgb {
                bands_1based,
                params,
            } => {
                let r0 = get_band_refs(bands_1based[0], 0);
                let r1 = get_band_refs(bands_1based[1], 1);
                let r2 = get_band_refs(bands_1based[2], 2);
                let s0 = make_src!(&r0);
                let s1 = make_src!(&r1);
                let s2 = make_src!(&r2);
                let fill = [s0.nodata_fill(), s1.nodata_fill(), s2.nodata_fill()];
                coord_map.for_each_uv(w, h, |i, u, v| {
                    let r = sample(&s0, u, v);
                    let g = sample(&s1, u, v);
                    let b = sample(&s2, u, v);
                    if r.is_finite() || g.is_finite() || b.is_finite() {
                        let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(
                            if r.is_finite() { r } else { fill[0] },
                            if g.is_finite() { g } else { fill[1] },
                            if b.is_finite() { b } else { fill[2] },
                            params,
                        );
                        rgba[i * 4] = ru;
                        rgba[i * 4 + 1] = gu;
                        rgba[i * 4 + 2] = bu;
                        rgba[i * 4 + 3] = 255;
                    }
                });
            }
            BandRequest::Pansharpen {
                bands_1based,
                band_count,
                params,
                ms_resample,
                rescale_min,
                rescale_max,
            } => {
                let inv = [
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                    255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
                ];
                if params.method == cogzilla_kernel::PansharpenMethod::Hpm {
                    let [r_plane, g_plane, b_plane] =
                        eval_hpm_pansharpen_planes(bands_1based, *band_count, params, *ms_resample);
                    for i in 0..(w * h) {
                        let (ro, go, bo) = (r_plane[i], g_plane[i], b_plane[i]);
                        if !(ro.is_nan() || go.is_nan() || bo.is_nan()) {
                            rgba[i * 4] = ((ro - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                            rgba[i * 4 + 1] =
                                ((go - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                            rgba[i * 4 + 2] =
                                ((bo - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                            rgba[i * 4 + 3] = 255;
                        }
                    }
                } else {
                    let count = usize::from(*band_count);
                    let r0 = get_band_refs(bands_1based[0], 0);
                    let r1 = get_band_refs(bands_1based[1], 1);
                    let r2 = get_band_refs(bands_1based[2], 2);
                    let r3 = (count == 5).then(|| get_band_refs(bands_1based[3], 3));
                    let r_pan = get_band_refs(bands_1based[count - 1], count - 1);
                    let s0 = make_src!(&r0);
                    let s1 = make_src!(&r1);
                    let s2 = make_src!(&r2);
                    let s3 = r3.as_ref().map(|r| make_src!(r));
                    let s_pan = make_src!(&r_pan);
                    coord_map.for_each_uv(w, h, |i, u, v| {
                        let [ro, go, bo] = cogzilla_kernel::pansharpen_pixel(
                            sample_mode(&s0, u, v, *ms_resample),
                            sample_mode(&s1, u, v, *ms_resample),
                            sample_mode(&s2, u, v, *ms_resample),
                            s3.as_ref().map(|s| sample_mode(s, u, v, *ms_resample)),
                            sample(&s_pan, u, v),
                            params,
                        );
                        if !(ro.is_nan() || go.is_nan() || bo.is_nan()) {
                            rgba[i * 4] = ((ro - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8;
                            rgba[i * 4 + 1] =
                                ((go - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8;
                            rgba[i * 4 + 2] =
                                ((bo - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8;
                            rgba[i * 4 + 3] = 255;
                        }
                    });
                }
            }
            BandRequest::MultiBand { .. } | BandRequest::CustomExprMulti { .. } => {}
            BandRequest::Speckle {
                bands_1based,
                algorithm,
                post,
                rescale_min,
                rescale_max,
                colormap,
            } => {
                let planes = eval_speckle_planes(bands_1based, *algorithm, *post);
                if planes.len() == 1 {
                    let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]);
                    for (i, &v) in planes[0][..w * h].iter().enumerate() {
                        if !v.is_nan() {
                            let [r, g, b, a] = map_color(v, rescale_min[0], inv, *colormap);
                            rgba[i * 4] = r;
                            rgba[i * 4 + 1] = g;
                            rgba[i * 4 + 2] = b;
                            rgba[i * 4 + 3] = a;
                        }
                    }
                } else if planes.len() >= 3 {
                    let inv = [
                        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[0], rescale_max[0]),
                        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[1], rescale_max[1]),
                        255.0 / cogzilla_kernel::safe_rescale_denom(rescale_min[2], rescale_max[2]),
                    ];
                    for i in 0..w * h {
                        let (r, g, b) = (planes[0][i], planes[1][i], planes[2][i]);
                        if !(r.is_nan() && g.is_nan() && b.is_nan()) {
                            rgba[i * 4] = if r.is_nan() { 0 } else { ((r - rescale_min[0]) * inv[0]).clamp(0.0, 255.0) as u8 };
                            rgba[i * 4 + 1] = if g.is_nan() { 0 } else { ((g - rescale_min[1]) * inv[1]).clamp(0.0, 255.0) as u8 };
                            rgba[i * 4 + 2] = if b.is_nan() { 0 } else { ((b - rescale_min[2]) * inv[2]).clamp(0.0, 255.0) as u8 };
                            rgba[i * 4 + 3] = 255;
                        }
                    }
                }
            }
            BandRequest::Complex {
                band_1based,
                mode,
                rescale,
                colormap,
            } => {
                let plane = eval_complex_plane(*band_1based, *mode);
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                for (i, &v) in plane[..w * h].iter().enumerate() {
                    if !v.is_nan() {
                        let [r, g, b, a] = map_color(v, rescale.0, inv, *colormap);
                        rgba[i * 4] = r;
                        rgba[i * 4 + 1] = g;
                        rgba[i * 4 + 2] = b;
                        rgba[i * 4 + 3] = a;
                    }
                }
            }
            BandRequest::ComplexCoherence {
                bands_1based,
                window,
                rescale,
                colormap,
            } => {
                let plane = eval_complex_coherence_plane(*bands_1based, *window);
                let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
                for (i, &v) in plane[..w * h].iter().enumerate() {
                    if !v.is_nan() {
                        let [r, g, b, a] = map_color(v, rescale.0, inv, *colormap);
                        rgba[i * 4] = r;
                        rgba[i * 4 + 1] = g;
                        rgba[i * 4 + 2] = b;
                        rgba[i * 4 + 3] = a;
                    }
                }
            }
        }

        if cf_single_lut.is_none()
            && let Some(cf) = color_formula
        {
            cf.apply_buffer_in_place(&mut rgba, 4);
        }

        if let Some(ref alpha) = continuous_alpha {
            cogzilla_kernel::apply_continuous_alpha_to_rgba(&mut rgba, alpha);
        }

        BboxRenderOutput::Bytes(encode_rgba_output(w, h, &rgba, format, return_mask))
    };

    // Offload large (>512x512) bbox renders to bounded spawn_blocking so giant previews/crops
    // never stall Tokio's async I/O workers.
    if w * h > 512 * 512 {
        let bands_owned = bands.clone();
        let lut_owned = custom_lut.cloned();
        let cf_owned = color_formula.cloned();
        let stats_owned = fused_stats.map(|(o, d)| (o.clone(), d.to_string()));
        let out = engine
            .run_heavy_cpu(move || {
                render_cpu(
                    coord_map,
                    cog_tiles,
                    &bands_owned,
                    lut_owned.as_ref(),
                    cf_owned.as_ref(),
                    stats_owned.as_ref().map(|(o, d)| (o, d.as_str())),
                )
            })
            .await;
        Ok(out)
    } else {
        Ok(render_cpu(
            coord_map,
            cog_tiles,
            bands,
            custom_lut,
            color_formula,
            fused_stats,
        ))
    }
}
