//! Shared CPU band-sampling and spatial-stencil evaluators for bbox/preview renders.

use std::cell::OnceCell;
use std::sync::Arc;

use cogzilla_codec::{DecodedBand, DecodedTile};
use cogzilla_kernel::{
    BandSource, ColormapName, CustomColormap, DemAlgorithm, ExprProgram, PansharpenMethod,
    PansharpenParams, ResampleMode, SpeckleAlgorithm, SpectralExpr, WidenedSampler,
};

use super::coord_map::BboxCoordMap;

pub(super) struct BboxSampler<'a> {
    pub w: usize,
    pub h: usize,
    pub ifd_width: u32,
    pub ifd_height: u32,
    pub ifd_tile_width: u32,
    pub ifd_tile_height: u32,
    pub tx0: u32,
    pub ty0: u32,
    pub grid_w: u32,
    pub grid_h: u32,
    pub grid_len: usize,
    pub num_cogs: usize,
    pub is_single_planar: bool,
    pub planar_bands: &'a [u16],
    pub band_scale_offsets: &'a [(f32, f32)],
    pub apply_source_unscale: bool,
    pub nodata_override: Option<f64>,
    pub resample: ResampleMode,
    pub footprint_sx: f32,
    pub footprint_sy: f32,
    pub widen_kernel: bool,
    pub native_dem_dxy: Option<(f32, f32)>,
    pub dlx: f64,
    pub dly: f64,
    pub ground_meters_scale: Option<(f64, f64)>,
    pub coord_map: &'a BboxCoordMap,
    pub cog_tiles: &'a [Vec<Option<Arc<DecodedTile>>>],
    wide_cell: OnceCell<Option<WidenedSampler>>,
    ms_wide_cell: OnceCell<Option<WidenedSampler>>,
    dem_math_cell: OnceCell<Vec<Option<DecodedBand>>>,
}

pub(super) struct BboxSamplerParams<'a> {
    pub w: usize,
    pub h: usize,
    pub ifd_width: u32,
    pub ifd_height: u32,
    pub ifd_tile_width: u32,
    pub ifd_tile_height: u32,
    pub tx0: u32,
    pub ty0: u32,
    pub grid_w: u32,
    pub grid_h: u32,
    pub num_cogs: usize,
    pub is_single_planar: bool,
    pub planar_bands: &'a [u16],
    pub band_scale_offsets: &'a [(f32, f32)],
    pub apply_source_unscale: bool,
    pub nodata_override: Option<f64>,
    pub resample: ResampleMode,
    pub footprint_sx: f32,
    pub footprint_sy: f32,
    pub widen_kernel: bool,
    pub native_dem_dxy: Option<(f32, f32)>,
    pub dlx: f64,
    pub dly: f64,
    pub ground_meters_scale: Option<(f64, f64)>,
    pub coord_map: &'a BboxCoordMap,
    pub cog_tiles: &'a [Vec<Option<Arc<DecodedTile>>>],
}

impl<'a> BboxSampler<'a> {
    pub(super) fn new(p: BboxSamplerParams<'a>) -> Self {
        Self {
            w: p.w,
            h: p.h,
            ifd_width: p.ifd_width,
            ifd_height: p.ifd_height,
            ifd_tile_width: p.ifd_tile_width,
            ifd_tile_height: p.ifd_tile_height,
            tx0: p.tx0,
            ty0: p.ty0,
            grid_w: p.grid_w,
            grid_h: p.grid_h,
            grid_len: (p.grid_w * p.grid_h) as usize,
            num_cogs: p.num_cogs,
            is_single_planar: p.is_single_planar,
            planar_bands: p.planar_bands,
            band_scale_offsets: p.band_scale_offsets,
            apply_source_unscale: p.apply_source_unscale,
            nodata_override: p.nodata_override,
            resample: p.resample,
            footprint_sx: p.footprint_sx,
            footprint_sy: p.footprint_sy,
            widen_kernel: p.widen_kernel,
            native_dem_dxy: p.native_dem_dxy,
            dlx: p.dlx,
            dly: p.dly,
            ground_meters_scale: p.ground_meters_scale,
            coord_map: p.coord_map,
            cog_tiles: p.cog_tiles,
            wide_cell: OnceCell::new(),
            ms_wide_cell: OnceCell::new(),
            dem_math_cell: OnceCell::new(),
        }
    }

    fn init_wide(&self, mode: ResampleMode) -> Option<WidenedSampler> {
        let use_sep = matches!(self.coord_map, BboxCoordMap::Separable { .. })
            && matches!(
                mode,
                ResampleMode::Bilinear
                    | ResampleMode::Cubic
                    | ResampleMode::CubicSpline
                    | ResampleMode::Lanczos
            );
        if !self.widen_kernel && !use_sep {
            return None;
        }
        let grid = match self.coord_map {
            BboxCoordMap::Separable { u_cols, v_rows } => WidenedSampler::with_grid(
                mode,
                self.footprint_sx,
                self.footprint_sy,
                u_cols.clone(),
                v_rows.clone(),
            ),
            _ => None,
        };
        if grid.is_some() {
            grid
        } else if self.widen_kernel {
            Some(WidenedSampler::new_uncached(
                mode,
                self.footprint_sx,
                self.footprint_sy,
            ))
        } else {
            None
        }
    }

    fn wide_for(&self, mode: ResampleMode) -> Option<&WidenedSampler> {
        if mode == self.resample {
            self.wide_cell.get_or_init(|| self.init_wide(mode)).as_ref()
        } else {
            self.ms_wide_cell
                .get_or_init(|| self.init_wide(mode))
                .as_ref()
        }
    }

    pub(super) fn plane_of(&self, src: &BandSource<'_>) -> Option<std::rc::Rc<[f32]>> {
        self.wide_for(self.resample).and_then(|wd| wd.grid_plane(src))
    }

    pub(super) fn sample_mode(&self, src: &BandSource<'_>, u: f32, v: f32, mode: ResampleMode) -> f32 {
        if !u.is_finite() || !v.is_finite() {
            return f32::NAN;
        }
        if src.is_complex() {
            return cogzilla_kernel::sample_complex_general_scaled(
                src,
                u,
                v,
                self.footprint_sx,
                self.footprint_sy,
                mode,
                cogzilla_raster::ComplexMode::Amplitude,
            );
        }
        let ifd_w_i = self.ifd_width as i32;
        let ifd_h_i = self.ifd_height as i32;
        match mode {
            ResampleMode::Nearest => {
                let xi = (u + 0.5).floor() as i32;
                let yi = (v + 0.5).floor() as i32;
                if xi >= 0
                    && yi >= 0
                    && xi < ifd_w_i
                    && yi < ifd_h_i
                    && src.nodata_override().is_none()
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
                if self.wide_for(mode).is_some() =>
            {
                self.wide_for(mode).map_or(f32::NAN, |w| w.sample(src, u, v))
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
                    && src.nodata_override().is_none()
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
                if !(v00.is_nan() || v10.is_nan() || v01.is_nan() || v11.is_nan()) {
                    let top = v00 * omx + v10 * fx;
                    let bot = v01 * omx + v11 * fx;
                    return top * omy + bot * fy;
                }
                let (w_lim, h_lim) = (src.ifd_w(), src.ifd_h());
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
                if wsum >= 0.5 * wtot && wsum > 1e-6 {
                    sum / wsum
                } else {
                    f32::NAN
                }
            }
            other => cogzilla_kernel::sample_general_unwidened(
                src,
                u,
                v,
                self.footprint_sx,
                self.footprint_sy,
                other,
            ),
        }
    }

    pub(super) fn sample(&self, src: &BandSource<'_>, u: f32, v: f32) -> f32 {
        self.sample_mode(src, u, v, self.resample)
    }

    /// Build tile-band references + `(scale, offset)` for a 1-based band index across single
    /// (chunky/planar) or multi-COG requests.
    pub(super) fn band_refs(&self, b_1based: u16) -> (Vec<Option<&'a DecodedBand>>, (f32, f32)) {
        let slot = (b_1based.saturating_sub(1) as usize).min(self.num_cogs.saturating_sub(1));
        let so = if !self.apply_source_unscale {
            (1.0, 0.0)
        } else if self.num_cogs > 1 {
            self.band_scale_offsets
                .get(slot)
                .copied()
                .unwrap_or((1.0, 0.0))
        } else {
            self.band_scale_offsets
                .get(b_1based.saturating_sub(1) as usize)
                .copied()
                .unwrap_or((1.0, 0.0))
        };
        let refs = if self.num_cogs > 1 {
            self.cog_tiles[slot]
                .iter()
                .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                .collect()
        } else if self.is_single_planar {
            let b0 = b_1based.saturating_sub(1);
            if let Some(pos) = self.planar_bands.iter().position(|&b| b == b0) {
                let start = pos * self.grid_len;
                let end = (start + self.grid_len).min(self.cog_tiles[0].len());
                self.cog_tiles[0][start..end]
                    .iter()
                    .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                    .collect()
            } else {
                vec![None; self.grid_len]
            }
        } else {
            let b0 = b_1based.saturating_sub(1) as usize;
            self.cog_tiles[0]
                .iter()
                .map(|o| o.as_ref().and_then(|t| t.bands.get(b0)))
                .collect()
        };
        (refs, so)
    }

    pub(super) fn make_raw_src<'b>(&self, blocks: &'b [Option<&'b DecodedBand>]) -> BandSource<'b> {
        BandSource::new(
            self.ifd_width,
            self.ifd_height,
            self.ifd_tile_width,
            self.ifd_tile_height,
            self.tx0,
            self.ty0,
            self.grid_w,
            self.grid_h,
            blocks,
        )
    }

    pub(super) fn make_src<'b>(
        &self,
        refs: &'b (Vec<Option<&'a DecodedBand>>, (f32, f32)),
    ) -> BandSource<'b> {
        let (ref blocks, (sc, off)) = *refs;
        self.make_raw_src(blocks)
            .with_nodata_override(self.nodata_override)
            .with_scale_offset(sc, off)
    }

    /// Evaluate a terrain/DEM band-math program block-by-block once on CPU fallback.
    pub(super) fn dem_math_refs(&self, math: Option<&ExprProgram>) -> Option<Vec<Option<&DecodedBand>>> {
        let prog = math?;
        let blocks = self.dem_math_cell.get_or_init(|| {
            let reads: Vec<_> = prog.used_bands.iter().map(|&b| self.band_refs(b)).collect();
            let inputs: Vec<_> = reads
                .iter()
                .map(|(refs, (sc, off))| {
                    (
                        &refs[..],
                        self.nodata_override,
                        (*sc != 1.0 || *off != 0.0).then_some((*sc, *off)),
                    )
                })
                .collect();
            cogzilla_kernel::band_math_blocks(prog, &inputs)
        });
        Some(blocks.iter().map(Option::as_ref).collect())
    }

    pub(super) fn dem_dxy(&self, alg: DemAlgorithm) -> (f32, f32) {
        let (dx, dy) = self
            .native_dem_dxy
            .unwrap_or((self.dlx.abs().max(1e-9) as f32, self.dly.abs().max(1e-9) as f32));
        if alg.uses_ground_meters()
            && let Some((mx, my)) = self.ground_meters_scale
        {
            return (
                (dx as f64 * mx).max(1e-6) as f32,
                (dy as f64 * my).max(1e-6) as f32,
            );
        }
        (dx, dy)
    }

    pub(super) fn sample_continuous_alpha(&self, alpha_band_info: Option<(u16, f32)>) -> Option<Vec<f32>> {
        let (alpha_b1, full_opaque) = alpha_band_info?;
        let (refs, _) = self.band_refs(alpha_b1);
        let alpha_src = self
            .make_raw_src(&refs)
            .with_scale_offset(255.0 / full_opaque, 0.0);
        if !cogzilla_kernel::has_intermediate_alpha(&alpha_src, full_opaque) {
            return None;
        }
        if let Some(p) = self.plane_of(&alpha_src) {
            Some(p[..self.w * self.h].to_vec())
        } else {
            let mut buf = vec![0.0f32; self.w * self.h];
            self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
                let val = self.sample(&alpha_src, u, v);
                buf[i] = if val.is_finite() { val } else { 0.0 };
            });
            Some(buf)
        }
    }

    pub(super) fn sample_halo_ring(&self, src: &BandSource<'_>, halo: usize) -> Vec<f32> {
        sample_halo_ring_with(self.w, self.h, self.coord_map, halo, |u, v| {
            if src.is_complex() {
                cogzilla_kernel::sample_complex_general_scaled(
                    src,
                    u,
                    v,
                    self.footprint_sx,
                    self.footprint_sy,
                    self.resample,
                    cogzilla_raster::ComplexMode::Intensity,
                )
            } else {
                self.sample(src, u, v)
            }
        })
    }

    pub(super) fn eval_expr_plane(&self, prog: &ExprProgram) -> Vec<f32> {
        let ref_vecs: Vec<_> = prog.used_bands.iter().map(|&b| self.band_refs(b)).collect();
        let srcs: Vec<_> = ref_vecs.iter().map(|r| self.make_src(r)).collect();
        let halo = prog.halo_pixels();
        if halo > 0 {
            let rw = self.w + 2 * halo;
            let rh = self.h + 2 * halo;
            let rings: Vec<Vec<f32>> = srcs
                .iter()
                .map(|s| self.sample_halo_ring(s, halo))
                .collect();
            let plane_refs: Vec<&[f32]> = rings.iter().map(Vec::as_slice).collect();
            let mut out_plane = vec![f32::NAN; self.w * self.h];
            prog.eval_plane_with_halo(&plane_refs, rw, rh, &mut out_plane);
            self.coord_map.for_each_uv(self.w, self.h, |i, u, _| {
                if u.is_nan() {
                    out_plane[i] = f32::NAN;
                }
            });
            out_plane
        } else {
            let mut plane = vec![f32::NAN; self.w * self.h];
            let mut vals = [0.0f32; 16];
            let nb = srcs.len().min(16);
            self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
                if u.is_nan() {
                    return;
                }
                for k in 0..nb {
                    vals[k] = self.sample(&srcs[k], u, v);
                }
                plane[i] = prog.eval(&vals[..nb]);
            });
            plane
        }
    }

    pub(super) fn eval_dem_shaded_relief(
        &self,
        src: &BandSource<'_>,
        algorithm: DemAlgorithm,
        rescale: (f32, f32),
        colormap: ColormapName,
        custom_lut: Option<&CustomColormap>,
    ) -> Vec<[u8; 4]> {
        let halo = algorithm.halo_pixels().max(1) as usize;
        let ring = self.sample_halo_ring(src, halo);
        let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
        let lut_rgb = &colormap.lut().rgb;
        let sr_style = cogzilla_kernel::ShadedReliefStyle {
            min_val: rescale.0,
            inv_range: inv,
            lut_rgb,
            custom: custom_lut,
            alg: algorithm,
        };
        if algorithm.uses_horizon_lighting() {
            let (dx_m, dy_m) = self.dem_dxy(algorithm);
            let all_fin = ring.iter().all(|v| v.is_finite());
            return cogzilla_kernel::eval_shaded_relief_horizon_plane(
                &ring,
                cogzilla_kernel::HorizonPlaneGrid {
                    w: self.w,
                    h: self.h,
                    halo,
                    dx_m,
                    dy_m,
                },
                sr_style,
                all_fin,
            );
        }
        let rw = self.w + 2 * halo;
        let mut out = vec![[0u8; 4]; self.w * self.h];
        for py in 0..self.h {
            let r0 = (py + halo - 1) * rw;
            let r1 = (py + halo) * rw;
            let r2 = (py + halo + 1) * rw;
            for px in 0..self.w {
                let c = px + halo;
                out[py * self.w + px] = cogzilla_kernel::eval_shaded_relief_pixel(
                    [
                        ring[r0 + c],
                        ring[r1 + c - 1],
                        ring[r1 + c],
                        ring[r1 + c + 1],
                        ring[r2 + c],
                    ],
                    sr_style,
                );
            }
        }
        out
    }

    pub(super) fn eval_dem_scalar_plane(
        &self,
        src: &BandSource<'_>,
        algorithm: DemAlgorithm,
    ) -> Vec<f32> {
        let (dx_m, dy_m) = self.dem_dxy(algorithm);
        if algorithm.is_horizon() {
            let halo = algorithm.halo_pixels().max(1) as usize;
            let ring = self.sample_halo_ring(src, halo);
            cogzilla_kernel::eval_horizon_plane(&ring, self.w, self.h, halo, dx_m, dy_m, algorithm)
        } else if let cogzilla_raster::DemAlgorithm::Tpi {
            radius, normalize, ..
        } = algorithm.resolve_for_pixel_size(dx_m as f64)
            && radius > 1
        {
            let halo = usize::from(radius);
            let ring = self.sample_halo_ring(src, halo);
            let mut plane = cogzilla_kernel::eval_tpi_windowed(&ring, self.w, self.h, halo);
            if normalize {
                let inv_r = 1.0 / ((radius as f32) * (0.5 * (dx_m + dy_m)).max(1e-9));
                for v in &mut plane {
                    *v *= inv_r;
                }
            }
            plane
        } else {
            let ring = self.sample_halo_ring(src, 1);
            let rw = self.w + 2;
            let resolved = algorithm.resolve_for_pixel_size(0.5 * (dx_m + dy_m) as f64);
            let (inv_dx, inv_dy) = (1.0 / dx_m, 1.0 / dy_m);
            let mut plane = vec![f32::NAN; self.w * self.h];
            for py in 0..self.h {
                let r0 = py * rw;
                let r1 = (py + 1) * rw;
                let r2 = (py + 2) * rw;
                for px in 0..self.w {
                    plane[py * self.w + px] = cogzilla_kernel::eval_dem_stencil(
                        cogzilla_kernel::DemStencil3x3::from_ring(&ring, r0, r1, r2, px + 1),
                        inv_dx,
                        inv_dy,
                        resolved,
                    );
                }
            }
            plane
        }
    }

    pub(super) fn eval_spectral_plane(&self, expr: SpectralExpr, bands_1based: &[u16]) -> Vec<f32> {
        let nb = expr.required_bands();
        let ref_vecs: Vec<_> = bands_1based[..nb]
            .iter()
            .map(|&b| self.band_refs(b))
            .collect();
        let srcs: Vec<_> = ref_vecs.iter().map(|r| self.make_src(r)).collect();
        let mut plane = vec![f32::NAN; self.w * self.h];
        let mut vals = [0.0f32; 4];
        self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
            for (slot, s) in srcs.iter().enumerate() {
                let val = self.sample(s, u, v);
                if val.is_nan() {
                    return;
                }
                vals[slot] = val;
            }
            plane[i] = expr.eval_slice(&vals[..nb]);
        });
        plane
    }

    pub(super) fn eval_complex_plane(
        &self,
        band_1based: u16,
        mode: cogzilla_raster::ComplexMode,
    ) -> Vec<f32> {
        let refs = self.band_refs(band_1based);
        let src = self.make_src(&refs);
        let mut plane = vec![f32::NAN; self.w * self.h];
        self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
            plane[i] = cogzilla_kernel::sample_complex_general_scaled(
                &src,
                u,
                v,
                self.footprint_sx,
                self.footprint_sy,
                self.resample,
                mode,
            );
        });
        plane
    }

    pub(super) fn eval_complex_coherence_plane(&self, bands_1based: [u16; 2], window: u8) -> Vec<f32> {
        let halo = usize::from(window) / 2;
        let r1 = self.band_refs(bands_1based[0]);
        let r2 = self.band_refs(bands_1based[1]);
        let s1 = self.make_src(&r1);
        let s2 = self.make_src(&r2);
        let sample_complex_ring = |src: &BandSource<'_>| -> (Vec<f32>, Vec<f32>) {
            let re = sample_halo_ring_with(self.w, self.h, self.coord_map, halo, |u, v| {
                cogzilla_kernel::sample_complex_pair_scaled(
                    src,
                    u,
                    v,
                    self.footprint_sx,
                    self.footprint_sy,
                    self.resample,
                )
                .0
            });
            let im = sample_halo_ring_with(self.w, self.h, self.coord_map, halo, |u, v| {
                cogzilla_kernel::sample_complex_pair_scaled(
                    src,
                    u,
                    v,
                    self.footprint_sx,
                    self.footprint_sy,
                    self.resample,
                )
                .1
            });
            (re, im)
        };
        let (re1, im1) = sample_complex_ring(&s1);
        let (re2, im2) = sample_complex_ring(&s2);
        cogzilla_kernel::eval_coherence_plane(&re1, &im1, &re2, &im2, self.w, self.h, halo)
    }

    pub(super) fn eval_speckle_planes(
        &self,
        bands_1based: &[u16],
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
    ) -> Vec<Vec<f32>> {
        let halo = algorithm.halo_pixels();
        let filter_alg = if post.is_some() && algorithm.to_db() {
            algorithm.with_to_db(false)
        } else {
            algorithm
        };
        let filtered: Vec<Vec<f32>> = bands_1based
            .iter()
            .map(|&b1| {
                let refs = self.band_refs(b1);
                let src = self.make_src(&refs);
                let ring = self.sample_halo_ring(&src, halo);
                cogzilla_kernel::speckle_filter_plane(&ring, self.w, self.h, filter_alg)
            })
            .collect();
        match post {
            Some(expr) => cogzilla_kernel::apply_speckle_post_planes(&filtered, expr, false),
            None => filtered,
        }
    }

    pub(super) fn eval_pansharpen_planes(
        &self,
        bands_1based: &[u16; 5],
        band_count: u8,
        params: &PansharpenParams,
        ms_resample: ResampleMode,
    ) -> [Vec<f32>; 3] {
        let count = usize::from(band_count);
        let r0 = self.band_refs(bands_1based[0]);
        let r1 = self.band_refs(bands_1based[1]);
        let r2 = self.band_refs(bands_1based[2]);
        let r3 = (count == 5).then(|| self.band_refs(bands_1based[3]));
        let r_pan = self.band_refs(bands_1based[count - 1]);
        let s0 = self.make_src(&r0);
        let s1 = self.make_src(&r1);
        let s2 = self.make_src(&r2);
        let s3 = r3.as_ref().map(|r| self.make_src(r));
        let s_pan = self.make_src(&r_pan);
        let npix = self.w * self.h;
        let mut out_r = vec![f32::NAN; npix];
        let mut out_g = vec![f32::NAN; npix];
        let mut out_b = vec![f32::NAN; npix];
        if params.method == PansharpenMethod::Hpm {
            let halo = params.hpm_halo();
            let mut ms_r = vec![f32::NAN; npix];
            let mut ms_g = vec![f32::NAN; npix];
            let mut ms_b = vec![f32::NAN; npix];
            let mut ms_nir = s3.as_ref().map(|_| vec![f32::NAN; npix]);
            self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
                ms_r[i] = self.sample_mode(&s0, u, v, ms_resample);
                ms_g[i] = self.sample_mode(&s1, u, v, ms_resample);
                ms_b[i] = self.sample_mode(&s2, u, v, ms_resample);
                if let (Some(src3), Some(nir_buf)) = (&s3, &mut ms_nir) {
                    nir_buf[i] = self.sample_mode(src3, u, v, ms_resample);
                }
            });
            let pan_pad = self.sample_halo_ring(&s_pan, halo);
            cogzilla_kernel::pansharpen_hpm_strip(
                [&ms_r, &ms_g, &ms_b],
                ms_nir.as_deref(),
                &pan_pad,
                (self.w, self.h, halo),
                params,
                [&mut out_r, &mut out_g, &mut out_b],
            );
        } else {
            self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
                let [ro, go, bo] = cogzilla_kernel::pansharpen_pixel(
                    self.sample_mode(&s0, u, v, ms_resample),
                    self.sample_mode(&s1, u, v, ms_resample),
                    self.sample_mode(&s2, u, v, ms_resample),
                    s3.as_ref().map(|s| self.sample_mode(s, u, v, ms_resample)),
                    self.sample(&s_pan, u, v),
                    params,
                );
                out_r[i] = ro;
                out_g[i] = go;
                out_b[i] = bo;
            });
        }
        [out_r, out_g, out_b]
    }
}

/// Sample a `(w + 2*halo) x (h + 2*halo)` ring by linearly extrapolating `(u, v)` `halo` px past
/// each edge so spatial stencils stay seamless across adjacent tiles and non-square bboxes.
pub(super) fn sample_halo_ring_with(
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
                (
                    a0 - kf * (c0 - a0),
                    b0 - kf * (d0 - b0),
                    a1 - kf * (c1 - a1),
                    b1 - kf * (d1 - b1),
                )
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
                (
                    a0 + kf * (a0 - c0),
                    b0 + kf * (b0 - d0),
                    a1 + kf * (a1 - c1),
                    b1 + kf * (b1 - d1),
                )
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
            let (du_t, dv_t) = if h >= 2 {
                (ut1 - ut0, vt1 - vt0)
            } else {
                (0.0, 0.0)
            };
            let (du_b, dv_b) = if h >= 2 {
                (ub0 - ub1, vb0 - vb1)
            } else {
                (0.0, 0.0)
            };
            ring[(halo - k) * rw + rx] = eval(ut0 - kf * du_t, vt0 - kf * dv_t);
            ring[(halo + h - 1 + k) * rw + rx] = eval(ub0 + kf * du_b, vb0 + kf * dv_b);
        }
    }
    ring
}
