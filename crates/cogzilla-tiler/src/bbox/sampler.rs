//! Shared CPU band-sampling and spatial-stencil evaluators for bbox/preview renders.

use std::cell::OnceCell;
use std::collections::HashMap;
use std::sync::Arc;

use cogzilla_codec::{DecodedBand, DecodedTile};
use cogzilla_kernel::{
    BandSource, ColormapName, CustomColormap, DemAlgorithm, ExprProgram, PansharpenMethod,
    PansharpenParams, ResampleMode, SpeckleAlgorithm, SpectralExpr, WidenedSampler,
};

use super::coord_map::BboxCoordMap;

/// Maximum output pixels for whole-plane separable nearest caching (matches `WIDE_GRID_MAX_PIXELS`).
const NEAREST_GRID_MAX_PIXELS: usize = 4 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NearestRowOp {
    Invalid,
    Gather(i32),
    Copy(usize),
}

/// Plane buffer returned by [`BboxSampler::plane_of`]: either a cached `Rc<[f32]>` from
/// `WidenedSampler` or an owned `Vec<f32>` gathered directly by `NearestGrid` (avoiding an extra
/// `Vec -> Rc` copy and peak-memory spike).
pub(super) enum PlaneBuf {
    Shared(std::rc::Rc<[f32]>),
    Owned(Vec<f32>),
}

impl std::ops::Deref for PlaneBuf {
    type Target = [f32];

    #[inline(always)]
    fn deref(&self) -> &[f32] {
        match self {
            Self::Shared(rc) => rc,
            Self::Owned(v) => v,
        }
    }
}

/// Precomputed separable nearest-neighbor gather plan for a single bbox request.
///
/// Built once per `BboxSampler` (shared across all bands in multi-band/RGB reads) so repeated
/// source rows are gathered once and copied into duplicate output rows without per-pixel
/// coordinate rounding or `sample_mode` dispatch.
struct NearestGrid {
    w: usize,
    h: usize,
    col_x: Vec<i32>,
    col_min: i32,
    col_max: i32,
    valid_cols: usize,
    all_cols_valid: bool,
    contiguous_asc: bool,
    row_ops: Vec<NearestRowOp>,
}

impl NearestGrid {
    #[inline(always)]
    fn nearest_index(c: f32, dim: i32) -> i32 {
        if !c.is_finite() {
            return -1;
        }
        let i = crate::geo::nearest_cell(f64::from(c));
        if i >= 0 && i < dim { i } else { -1 }
    }

    fn new(us: &[f32], vs: &[f32], ifd_w: i32, ifd_h: i32) -> Option<Self> {
        let w = us.len();
        let h = vs.len();
        if w == 0 || h == 0 || w.saturating_mul(h) > NEAREST_GRID_MAX_PIXELS {
            return None;
        }
        let mut col_x = Vec::with_capacity(w);
        let mut col_min = i32::MAX;
        let mut col_max = i32::MIN;
        let mut valid_cols = 0usize;
        for &u in us {
            let x = Self::nearest_index(u, ifd_w);
            if x >= 0 {
                col_min = col_min.min(x);
                col_max = col_max.max(x);
                valid_cols += 1;
            }
            col_x.push(x);
        }
        let all_cols_valid = valid_cols == w;
        let contiguous_asc = all_cols_valid
            && col_x
                .iter()
                .enumerate()
                .all(|(px, &x)| x == col_min + px as i32);

        let mut row_ops = Vec::with_capacity(h);
        let mut seen_monotonic_max = -1i32;
        let mut last_yi = -1i32;
        let mut last_first_py = 0usize;
        let mut seen_map: Option<HashMap<i32, usize>> = None;
        for (py, &v) in vs.iter().enumerate() {
            let yi = Self::nearest_index(v, ifd_h);
            if yi < 0 {
                row_ops.push(NearestRowOp::Invalid);
                continue;
            }
            if let Some(map) = seen_map.as_mut() {
                match map.entry(yi) {
                    std::collections::hash_map::Entry::Occupied(e) => {
                        row_ops.push(NearestRowOp::Copy(*e.get()));
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(py);
                        row_ops.push(NearestRowOp::Gather(yi));
                    }
                }
            } else if yi == last_yi {
                row_ops.push(NearestRowOp::Copy(last_first_py));
            } else if yi > seen_monotonic_max {
                seen_monotonic_max = yi;
                last_yi = yi;
                last_first_py = py;
                row_ops.push(NearestRowOp::Gather(yi));
            } else {
                // Non-monotonic valid rows (e.g. south-up or scrambled): backfill map once.
                let mut map = HashMap::with_capacity(h);
                for (prev_py, op) in row_ops.iter().enumerate() {
                    if let NearestRowOp::Gather(prev_yi) = *op {
                        map.insert(prev_yi, prev_py);
                    }
                }
                let op = match map.entry(yi) {
                    std::collections::hash_map::Entry::Occupied(e) => NearestRowOp::Copy(*e.get()),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(py);
                        NearestRowOp::Gather(yi)
                    }
                };
                row_ops.push(op);
                seen_map = Some(map);
            }
        }

        Some(Self {
            w,
            h,
            col_x,
            col_min,
            col_max,
            valid_cols,
            all_cols_valid,
            contiguous_asc,
            row_ops,
        })
    }

    #[inline(always)]
    fn gather_from_row(
        row_src: &[f32],
        col_min: i32,
        col_x: &[i32],
        all_cols_valid: bool,
        dst_row: &mut [f32],
    ) {
        if all_cols_valid {
            for (dst, &x) in dst_row.iter_mut().zip(col_x) {
                *dst = row_src[(x - col_min) as usize];
            }
        } else {
            for (dst, &x) in dst_row.iter_mut().zip(col_x) {
                if x >= 0 {
                    *dst = row_src[(x - col_min) as usize];
                }
            }
        }
    }

    fn plane(&self, src: &BandSource<'_>) -> Vec<f32> {
        let w = self.w;
        let mut out = vec![f32::NAN; w * self.h];
        if self.valid_cols == 0 {
            return out;
        }
        let col_min = self.col_min;
        let span = (self.col_max - col_min + 1) as usize;
        let dense = span <= self.valid_cols.saturating_mul(2);
        let mut seg = Vec::new();
        for (py, &op) in self.row_ops.iter().enumerate() {
            match op {
                NearestRowOp::Invalid => {}
                NearestRowOp::Copy(first_py) => {
                    let src_start = first_py * w;
                    out.copy_within(src_start..src_start + w, py * w);
                }
                NearestRowOp::Gather(yi) => {
                    let dst_row = &mut out[py * w..(py + 1) * w];
                    if self.contiguous_asc {
                        src.read_row_segment(yi, col_min, dst_row);
                    } else if let Some(row_src) = src.row_segment_f32_ref(yi, col_min, span) {
                        Self::gather_from_row(
                            row_src,
                            col_min,
                            &self.col_x,
                            self.all_cols_valid,
                            dst_row,
                        );
                    } else if dense {
                        if seg.len() < span {
                            seg.resize(span, f32::NAN);
                        }
                        src.read_row_segment(yi, col_min, &mut seg[..span]);
                        Self::gather_from_row(
                            &seg[..span],
                            col_min,
                            &self.col_x,
                            self.all_cols_valid,
                            dst_row,
                        );
                    } else {
                        let uy = yi as u32;
                        if self.all_cols_valid {
                            for (dst, &x) in dst_row.iter_mut().zip(&self.col_x) {
                                *dst = src.sample_inbounds(x as u32, uy);
                            }
                        } else {
                            for (dst, &x) in dst_row.iter_mut().zip(&self.col_x) {
                                if x >= 0 {
                                    *dst = src.sample_inbounds(x as u32, uy);
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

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
    pub oblique: Option<crate::geo::PixelFootprint>,
    pub widen_kernel: bool,
    pub native_dem_dxy: Option<(f32, f32)>,
    pub dlx: f64,
    pub dly: f64,
    pub ground_meters_scale: Option<(f64, f64)>,
    pub is_geographic_crs: bool,
    pub coord_map: &'a BboxCoordMap,
    pub cog_tiles: &'a [Vec<Option<Arc<DecodedTile>>>],
    wide_cell: OnceCell<Option<WidenedSampler>>,
    ms_wide_cell: OnceCell<Option<WidenedSampler>>,
    nearest_grid: OnceCell<Option<NearestGrid>>,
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
    pub oblique: Option<crate::geo::PixelFootprint>,
    pub widen_kernel: bool,
    pub native_dem_dxy: Option<(f32, f32)>,
    pub dlx: f64,
    pub dly: f64,
    pub ground_meters_scale: Option<(f64, f64)>,
    pub is_geographic_crs: bool,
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
            oblique: p.oblique,
            widen_kernel: p.widen_kernel,
            native_dem_dxy: p.native_dem_dxy,
            dlx: p.dlx,
            dly: p.dly,
            ground_meters_scale: p.ground_meters_scale,
            is_geographic_crs: p.is_geographic_crs,
            coord_map: p.coord_map,
            cog_tiles: p.cog_tiles,
            wide_cell: OnceCell::new(),
            ms_wide_cell: OnceCell::new(),
            nearest_grid: OnceCell::new(),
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

    pub(super) fn plane_of(&self, src: &BandSource<'_>) -> Option<PlaneBuf> {
        if src.is_complex() {
            return None;
        }
        if self.resample == ResampleMode::Nearest {
            let grid = self
                .nearest_grid
                .get_or_init(|| match self.coord_map {
                    BboxCoordMap::Separable { u_cols, v_rows } => NearestGrid::new(
                        u_cols,
                        v_rows,
                        self.ifd_width as i32,
                        self.ifd_height as i32,
                    ),
                    _ => None,
                })
                .as_ref()?;
            return Some(PlaneBuf::Owned(grid.plane(src)));
        }
        self.wide_for(self.resample)
            .and_then(|wd| wd.grid_plane(src))
            .map(PlaneBuf::Shared)
    }

    pub(super) fn for_each_nearest_or_sample(
        &self,
        src: &BandSource<'_>,
        mut f: impl FnMut(usize, f32),
    ) {
        if self.resample == ResampleMode::Nearest
            && let Some(p) = self.plane_of(src)
        {
            for (i, &v) in p[..self.w * self.h].iter().enumerate() {
                f(i, v);
            }
            return;
        }
        self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
            f(i, self.sample(src, u, v));
        });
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
        if let Some(fp) = self.oblique
            && crate::geo::is_footprint_resample(mode)
        {
            return fp.sample(src, f64::from(u), f64::from(v), mode) as f32;
        }
        let ifd_w_i = self.ifd_width as i32;
        let ifd_h_i = self.ifd_height as i32;
        match mode {
            ResampleMode::Nearest => {
                let xi = crate::geo::nearest_cell(f64::from(u));
                let yi = crate::geo::nearest_cell(f64::from(v));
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
        let (dx, dy) = match self.native_dem_dxy {
            Some((nx, ny)) => (nx as f64, ny as f64),
            None => (self.dlx.abs().max(1e-9), self.dly.abs().max(1e-9)),
        };
        if (self.is_geographic_crs || alg.uses_ground_meters())
            && let Some((mx, my)) = self.ground_meters_scale
        {
            return ((dx * mx).max(1e-6) as f32, (dy * my).max(1e-6) as f32);
        }
        (dx as f32, dy as f32)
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
            Some(
                p[..self.w * self.h]
                    .iter()
                    .map(|&v| if v.is_finite() { v } else { 0.0 })
                    .collect(),
            )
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
        let (ifd_w, ifd_h) = (self.ifd_width as f32, self.ifd_height as f32);
        let in_bounds = |u: f32, v: f32| u >= -0.5 && u < ifd_w - 0.5 && v >= -0.5 && v < ifd_h - 0.5;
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
            self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
                if !in_bounds(u, v) {
                    out_plane[i] = f32::NAN;
                }
            });
            out_plane
        } else {
            let mut plane = vec![f32::NAN; self.w * self.h];
            let mut vals = [0.0f32; 16];
            let nb = srcs.len().min(16);
            self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
                if !in_bounds(u, v) {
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
        let (dx_m, dy_m) = if algorithm.uses_horizon_lighting() {
            self.dem_dxy(algorithm)
        } else {
            (1.0, 1.0)
        };
        let sr_style = cogzilla_kernel::ShadedReliefStyle {
            min_val: rescale.0,
            inv_range: inv,
            lut_rgb,
            custom: custom_lut,
            alg: algorithm,
        };
        cogzilla_kernel::eval_shaded_relief_plane(
            &ring,
            cogzilla_kernel::DemPlaneGrid {
                w: self.w,
                h: self.h,
                halo,
                dx_m,
                dy_m,
            },
            sr_style,
        )
    }

    pub(super) fn eval_dem_scalar_plane(
        &self,
        src: &BandSource<'_>,
        algorithm: DemAlgorithm,
    ) -> Vec<f32> {
        let (dx_m, dy_m) = self.dem_dxy(algorithm);
        let resolved = algorithm.resolve_for_pixel_size(0.5 * (f64::from(dx_m) + f64::from(dy_m)));
        let halo = resolved.halo_pixels().max(1) as usize;
        let ring = self.sample_halo_ring(src, halo);
        cogzilla_kernel::eval_dem_scalar_plane(
            &ring,
            cogzilla_kernel::DemPlaneGrid {
                w: self.w,
                h: self.h,
                halo,
                dx_m,
                dy_m,
            },
            resolved,
        )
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

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_raster::{AlignedF32Slab, BandData, BlockStats, ComplexMode};

    fn make_f32_band(w: u32, h: u32, values: &[f32]) -> DecodedBand {
        assert_eq!(values.len(), (w * h) as usize);
        let mut slab = AlignedF32Slab::filled(values.len(), 0.0);
        slab.as_mut_slice().copy_from_slice(values);
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut any_nan = false;
        let mut any_fin = false;
        for &v in values {
            if v.is_nan() {
                any_nan = true;
            } else {
                any_fin = true;
                min = min.min(v);
                max = max.max(v);
            }
        }
        DecodedBand {
            data: BandData::F32(slab),
            width: w,
            height: h,
            stats: BlockStats {
                all_nodata: !any_fin,
                no_nodata: !any_nan,
                min: if any_fin { min } else { 0.0 },
                max: if any_fin { max } else { 0.0 },
            },
        }
    }

    fn make_const_band(w: u32, h: u32, val: f32) -> DecodedBand {
        make_f32_band(w, h, &vec![val; (w * h) as usize])
    }

    fn make_complex_band(w: u32, h: u32, re_vals: &[f32], im_vals: &[f32]) -> DecodedBand {
        assert_eq!(re_vals.len(), (w * h) as usize);
        assert_eq!(im_vals.len(), (w * h) as usize);
        let mut re = AlignedF32Slab::filled(re_vals.len(), 0.0);
        let mut im = AlignedF32Slab::filled(im_vals.len(), 0.0);
        re.as_mut_slice().copy_from_slice(re_vals);
        im.as_mut_slice().copy_from_slice(im_vals);
        DecodedBand {
            data: BandData::ComplexF32 { re, im },
            width: w,
            height: h,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 0.0,
                max: 1.0,
            },
        }
    }

    fn default_params<'a>(
        w: usize,
        h: usize,
        ifd_w: u32,
        ifd_h: u32,
        coord_map: &'a BboxCoordMap,
        cog_tiles: &'a [Vec<Option<Arc<DecodedTile>>>],
    ) -> BboxSamplerParams<'a> {
        BboxSamplerParams {
            w,
            h,
            ifd_width: ifd_w,
            ifd_height: ifd_h,
            ifd_tile_width: ifd_w,
            ifd_tile_height: ifd_h,
            tx0: 0,
            ty0: 0,
            grid_w: 1,
            grid_h: 1,
            num_cogs: cog_tiles.len(),
            is_single_planar: false,
            planar_bands: &[],
            band_scale_offsets: &[],
            apply_source_unscale: false,
            nodata_override: None,
            resample: ResampleMode::Nearest,
            footprint_sx: 1.0,
            footprint_sy: 1.0,
            oblique: None,
            widen_kernel: false,
            native_dem_dxy: None,
            dlx: 1.0,
            dly: 1.0,
            ground_meters_scale: None,
            is_geographic_crs: false,
            coord_map,
            cog_tiles,
        }
    }

    #[test]
    fn sample_halo_ring_with_extrapolates_separable_rotated_and_1x1() {
        // 3x2 separable grid: u = [10, 12, 14], v = [20, 23] with halo = 2
        let sep = BboxCoordMap::Separable {
            u_cols: vec![10.0, 12.0, 14.0],
            v_rows: vec![20.0, 23.0],
        };
        let halo = 2usize;
        let (w, h) = (3usize, 2usize);
        let rw = w + 2 * halo;
        let rh = h + 2 * halo;
        // Encode (u, v) uniquely as u * 1000.0 + v
        let ring = sample_halo_ring_with(w, h, &sep, halo, |u, v| u * 1000.0 + v);
        assert_eq!(ring.len(), rw * rh);
        for ry in 0..rh {
            let expected_v = 20.0 + (ry as isize - halo as isize) as f32 * 3.0;
            for rx in 0..rw {
                let expected_u = 10.0 + (rx as isize - halo as isize) as f32 * 2.0;
                let expected = expected_u * 1000.0 + expected_v;
                let got = ring[ry * rw + rx];
                assert!(
                    (got - expected).abs() < 1e-3,
                    "sep mismatch at ({rx},{ry}): got {got}, expected {expected}"
                );
            }
        }

        // Rotated/sheared Exact2D: u(x,y) = 1 + 2x + 0.5y, v(x,y) = 5 - 0.25x + 3y
        let (ew, eh) = (2usize, 2usize);
        let mut u_map = Vec::with_capacity(ew * eh);
        let mut v_map = Vec::with_capacity(ew * eh);
        for py in 0..eh {
            for px in 0..ew {
                u_map.push(1.0 + 2.0 * px as f32 + 0.5 * py as f32);
                v_map.push(5.0 - 0.25 * px as f32 + 3.0 * py as f32);
            }
        }
        let exact = BboxCoordMap::Exact2D { u_map, v_map };
        let h_exact = 1usize;
        let rw_e = ew + 2 * h_exact;
        let rh_e = eh + 2 * h_exact;
        let ring_e = sample_halo_ring_with(ew, eh, &exact, h_exact, |u, v| u * 100.0 + v);
        for ry in 0..rh_e {
            let sy = ry as f32 - h_exact as f32;
            for rx in 0..rw_e {
                let sx = rx as f32 - h_exact as f32;
                let eu = 1.0 + 2.0 * sx + 0.5 * sy;
                let ev = 5.0 - 0.25 * sx + 3.0 * sy;
                let expected = eu * 100.0 + ev;
                let got = ring_e[ry * rw_e + rx];
                assert!(
                    (got - expected).abs() < 1e-3,
                    "rotated mismatch at ({rx},{ry}): got {got}, expected {expected}"
                );
            }
        }

        // Degenerate 1x1 image: all halo pixels clamp/repeat the single (u0, v0)
        let one = BboxCoordMap::Separable {
            u_cols: vec![7.5],
            v_rows: vec![-2.5],
        };
        let ring_1 = sample_halo_ring_with(1, 1, &one, 1, |u, v| u * 10.0 + v);
        assert_eq!(ring_1.len(), 9);
        for &val in &ring_1 {
            assert!((val - 72.5).abs() < 1e-5, "got {val}");
        }
    }

    #[test]
    fn band_refs_handles_chunky_planar_and_multi_cog_layouts_and_unscale() {
        let cmap = BboxCoordMap::Separable {
            u_cols: vec![0.0, 1.0],
            v_rows: vec![0.0, 1.0],
        };
        let scale_offsets = [(2.0f32, 10.0f32), (0.5, -3.0)];

        // 1. Single-COG chunky with 2 bands
        let chunky_tile = Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 5.0), make_const_band(2, 2, 9.0)],
        });
        let chunky_tiles = vec![vec![Some(chunky_tile)]];
        let mut p = default_params(2, 2, 2, 2, &cmap, &chunky_tiles);
        p.band_scale_offsets = &scale_offsets;
        p.apply_source_unscale = false;
        let sampler_no_unscale = BboxSampler::new(p);
        let (r1, so1) = sampler_no_unscale.band_refs(1);
        assert_eq!(so1, (1.0, 0.0));
        assert_eq!(r1[0].unwrap().data.get_f32(0), 5.0);
        let (r3, _) = sampler_no_unscale.band_refs(3);
        assert!(r3[0].is_none());

        let mut p2 = default_params(2, 2, 2, 2, &cmap, &chunky_tiles);
        p2.band_scale_offsets = &scale_offsets;
        p2.apply_source_unscale = true;
        let sampler_unscale = BboxSampler::new(p2);
        let (r2, so2) = sampler_unscale.band_refs(2);
        assert_eq!(so2, (0.5, -3.0));
        assert_eq!(r2[0].unwrap().data.get_f32(0), 9.0);
        // Out-of-bounds scale_offset falls back to (1.0, 0.0)
        assert_eq!(sampler_unscale.band_refs(4).1, (1.0, 0.0));

        // 2. Single-COG planar with grid_len = 2 and planar_bands = [0, 2] (bands 1 and 3)
        let planar_tiles = vec![vec![
            Some(Arc::new(DecodedTile { bands: vec![make_const_band(2, 2, 11.0)] })),
            Some(Arc::new(DecodedTile { bands: vec![make_const_band(2, 2, 12.0)] })),
            Some(Arc::new(DecodedTile { bands: vec![make_const_band(2, 2, 31.0)] })),
            Some(Arc::new(DecodedTile { bands: vec![make_const_band(2, 2, 32.0)] })),
        ]];
        let planar_bands = [0u16, 2u16];
        let mut pp = default_params(2, 2, 4, 2, &cmap, &planar_tiles);
        pp.ifd_tile_width = 2;
        pp.ifd_tile_height = 2;
        pp.grid_w = 2;
        pp.grid_h = 1;
        pp.is_single_planar = true;
        pp.planar_bands = &planar_bands;
        let sampler_planar = BboxSampler::new(pp);
        let (pb1, _) = sampler_planar.band_refs(1);
        assert_eq!(pb1.len(), 2);
        assert_eq!(pb1[0].unwrap().data.get_f32(0), 11.0);
        assert_eq!(pb1[1].unwrap().data.get_f32(0), 12.0);
        let (pb3, _) = sampler_planar.band_refs(3);
        assert_eq!(pb3[0].unwrap().data.get_f32(0), 31.0);
        assert_eq!(pb3[1].unwrap().data.get_f32(0), 32.0);
        // Band 2 (b0=1) not in planar_bands -> all None
        let (pb2, _) = sampler_planar.band_refs(2);
        assert_eq!(pb2.len(), 2);
        assert!(pb2.iter().all(Option::is_none));

        // 3. Multi-COG (2 COGs)
        let multi_tiles = vec![
            vec![Some(Arc::new(DecodedTile { bands: vec![make_const_band(2, 2, 100.0)] }))],
            vec![Some(Arc::new(DecodedTile { bands: vec![make_const_band(2, 2, 200.0)] }))],
        ];
        let mut mp = default_params(2, 2, 2, 2, &cmap, &multi_tiles);
        mp.band_scale_offsets = &scale_offsets;
        mp.apply_source_unscale = true;
        let sampler_multi = BboxSampler::new(mp);
        let (m1, mso1) = sampler_multi.band_refs(1);
        assert_eq!(mso1, (2.0, 10.0));
        assert_eq!(m1[0].unwrap().data.get_f32(0), 100.0);
        let (m2, mso2) = sampler_multi.band_refs(2);
        assert_eq!(mso2, (0.5, -3.0));
        assert_eq!(m2[0].unwrap().data.get_f32(0), 200.0);
        // Clamps slot to num_cogs - 1 when b_1based > num_cogs
        let (m5, mso5) = sampler_multi.band_refs(5);
        assert_eq!(mso5, (0.5, -3.0));
        assert_eq!(m5[0].unwrap().data.get_f32(0), 200.0);
    }

    #[test]
    fn sample_mode_covers_nonfinite_nearest_bilinear_partial_nan_cubic_widened_and_complex() {
        // 4x4 ramp: val(x, y) = 10*y + x, with (3, 3) set to NaN for partial-NaN bilinear test
        let mut ramp = Vec::with_capacity(16);
        for y in 0..4 {
            for x in 0..4 {
                ramp.push((y * 10 + x) as f32);
            }
        }
        ramp[3 * 4 + 3] = f32::NAN;
        let tile = Arc::new(DecodedTile {
            bands: vec![make_f32_band(4, 4, &ramp)],
        });
        let tiles = vec![vec![Some(tile)]];
        let exact_cmap = BboxCoordMap::Exact2D {
            u_map: vec![0.0, 1.0, 0.0, 1.0],
            v_map: vec![0.0, 0.0, 1.0, 1.0],
        };

        // Unwidened Exact2D sampler
        let mut p = default_params(2, 2, 4, 4, &exact_cmap, &tiles);
        p.resample = ResampleMode::Bilinear;
        let sampler = BboxSampler::new(p);
        let refs = sampler.band_refs(1);
        let src = sampler.make_src(&refs);

        // Non-finite coords -> NaN
        assert!(sampler.sample(&src, f32::NAN, 1.0).is_nan());
        assert!(sampler.sample(&src, 1.0, f32::INFINITY).is_nan());
        assert!(sampler.plane_of(&src).is_none());

        // Nearest inbounds & out-of-bounds
        assert_eq!(sampler.sample_mode(&src, 1.4, 2.2, ResampleMode::Nearest), 21.0);
        assert!(sampler.sample_mode(&src, -2.0, 0.0, ResampleMode::Nearest).is_nan());

        // Nearest with nodata_override
        let mut p_nd = default_params(2, 2, 4, 4, &exact_cmap, &tiles);
        p_nd.nodata_override = Some(21.0);
        let sampler_nd = BboxSampler::new(p_nd);
        let refs_nd = sampler_nd.band_refs(1);
        let src_nd = sampler_nd.make_src(&refs_nd);
        assert!(sampler_nd.sample_mode(&src_nd, 1.0, 2.0, ResampleMode::Nearest).is_nan());
        assert_eq!(sampler_nd.sample_mode(&src_nd, 2.0, 2.0, ResampleMode::Nearest), 22.0);

        // Bilinear exact inbounds: at (0.5, 0.5), avg of (0, 1, 10, 11) = 5.5
        let b_mid = sampler.sample_mode(&src, 0.5, 0.5, ResampleMode::Bilinear);
        assert!((b_mid - 5.5).abs() < 1e-5, "got {b_mid}");

        // Bilinear partial NaN at (2.2, 2.2): (3,3) is NaN with weight 0.2*0.2 = 0.04 < 0.5 -> valid weighted avg
        let b_partial_ok = sampler.sample_mode(&src, 2.2, 2.2, ResampleMode::Bilinear);
        assert!(b_partial_ok.is_finite(), "expected finite partial bilinear, got {b_partial_ok}");
        // At (2.9, 2.9): (3,3) is NaN with weight 0.81 > 0.5 -> wsum = 0.19 < 0.5 * wtot -> NaN
        let b_partial_nan = sampler.sample_mode(&src, 2.9, 2.9, ResampleMode::Bilinear);
        assert!(b_partial_nan.is_nan(), "expected NaN when NaN weight > 0.5, got {b_partial_nan}");

        // Unwidened Cubic & Average fallback
        let c_val = sampler.sample_mode(&src, 1.5, 1.5, ResampleMode::Cubic);
        assert!((c_val - 16.5).abs() < 1e-2, "got {c_val}");
        let avg_val = sampler.sample_mode(&src, 1.5, 1.5, ResampleMode::Average);
        assert!(avg_val.is_finite(), "got {avg_val}");

        // Separable + Bilinear -> activates WidenedSampler with cached grid_plane
        let sep_cmap = BboxCoordMap::Separable {
            u_cols: vec![0.5, 1.5],
            v_rows: vec![0.5, 1.5],
        };
        let mut p_sep = default_params(2, 2, 4, 4, &sep_cmap, &tiles);
        p_sep.resample = ResampleMode::Bilinear;
        let sampler_sep = BboxSampler::new(p_sep);
        let refs_sep = sampler_sep.band_refs(1);
        let src_sep = sampler_sep.make_src(&refs_sep);
        let plane = sampler_sep.plane_of(&src_sep).expect("separable plane cached");
        assert_eq!(plane.len(), 4);
        assert!((plane[0] - 5.5).abs() < 1e-4, "got {}", plane[0]);
        assert!((sampler_sep.sample(&src_sep, 0.5, 0.5) - 5.5).abs() < 1e-4);

        // Exact2D + widen_kernel = true -> uncached WidenedSampler (plane_of is None, sample works)
        let mut p_wide = default_params(2, 2, 4, 4, &exact_cmap, &tiles);
        p_wide.resample = ResampleMode::Bilinear;
        p_wide.widen_kernel = true;
        p_wide.footprint_sx = 2.0;
        p_wide.footprint_sy = 2.0;
        let sampler_wide = BboxSampler::new(p_wide);
        let refs_w = sampler_wide.band_refs(1);
        let src_w = sampler_wide.make_src(&refs_w);
        assert!(sampler_wide.plane_of(&src_w).is_none());
        assert!(sampler_wide.sample(&src_w, 1.0, 1.0).is_finite());

        // Complex band: sample_mode returns amplitude hypot(3, 4) = 5.0
        let ctile = Arc::new(DecodedTile {
            bands: vec![make_complex_band(2, 2, &[3.0; 4], &[4.0; 4])],
        });
        let ctiles = vec![vec![Some(ctile)]];
        let p_c = default_params(2, 2, 2, 2, &exact_cmap, &ctiles);
        let sampler_c = BboxSampler::new(p_c);
        let refs_c = sampler_c.band_refs(1);
        let src_c = sampler_c.make_src(&refs_c);
        assert!((sampler_c.sample(&src_c, 0.0, 0.0) - 5.0).abs() < 1e-5);
    }

    #[test]
    fn dem_dxy_and_dem_math_refs_cache_and_scale_correctly() {
        let cmap = BboxCoordMap::Separable {
            u_cols: vec![0.0, 1.0],
            v_rows: vec![0.0, 1.0],
        };
        let tile = Arc::new(DecodedTile {
            bands: vec![make_const_band(2, 2, 3.0), make_const_band(2, 2, 4.0)],
        });
        let tiles = vec![vec![Some(tile)]];
        let so = [(2.0f32, 1.0f32), (1.0f32, 0.0f32)];
        let mut p = default_params(2, 2, 2, 2, &cmap, &tiles);
        p.band_scale_offsets = &so;
        p.apply_source_unscale = true;
        p.dlx = -0.5;
        p.dly = 0.25;
        p.ground_meters_scale = Some((100.0, 200.0));
        let sampler = BboxSampler::new(p);

        // Slope does NOT use ground_meters_scale -> raw |dlx|, |dly|
        let (dx_s, dy_s) = sampler.dem_dxy(DemAlgorithm::Slope { z_factor: 1.0 });
        assert!((dx_s - 0.5).abs() < 1e-6);
        assert!((dy_s - 0.25).abs() < 1e-6);

        // Curvature DOES use ground_meters_scale -> (0.5 * 100, 0.25 * 200) = (50, 50)
        let (dx_c, dy_c) = sampler.dem_dxy(DemAlgorithm::Curvature {
            kind: cogzilla_raster::CurvatureKind::Mean,
            z_factor: 1.0,
        });
        assert!((dx_c - 50.0).abs() < 1e-5);
        assert!((dy_c - 50.0).abs() < 1e-5);

        // native_dem_dxy overrides dlx/dly
        let mut p_nat = default_params(2, 2, 2, 2, &cmap, &tiles);
        p_nat.native_dem_dxy = Some((3.0, 4.0));
        p_nat.ground_meters_scale = Some((10.0, 10.0));
        let sampler_nat = BboxSampler::new(p_nat);
        assert_eq!(
            sampler_nat.dem_dxy(DemAlgorithm::Slope { z_factor: 1.0 }),
            (3.0, 4.0)
        );
        assert_eq!(
            sampler_nat.dem_dxy(DemAlgorithm::Curvature {
                kind: cogzilla_raster::CurvatureKind::Mean,
                z_factor: 1.0,
            }),
            (30.0, 40.0)
        );

        // Geographic CRS ALWAYS scales by ground_meters_scale (even for Slope / Hillshade)
        let mut p_geo = default_params(2, 2, 2, 2, &cmap, &tiles);
        p_geo.dlx = 0.01;
        p_geo.dly = 0.01;
        p_geo.ground_meters_scale = Some((55_800.0, 111_412.0));
        p_geo.is_geographic_crs = true;
        let sampler_geo = BboxSampler::new(p_geo);
        let (dx_g, dy_g) = sampler_geo.dem_dxy(DemAlgorithm::Slope { z_factor: 1.0 });
        assert!((dx_g - 558.0).abs() < 1e-3);
        assert!((dy_g - 1114.12).abs() < 1e-2);

        // native_dem_dxy on a geographic CRS also applies ground_meters_scale
        let mut p_geo_nat = default_params(2, 2, 2, 2, &cmap, &tiles);
        p_geo_nat.native_dem_dxy = Some((0.01, 0.01));
        p_geo_nat.ground_meters_scale = Some((55_800.0, 111_412.0));
        p_geo_nat.is_geographic_crs = true;
        let sampler_geo_nat = BboxSampler::new(p_geo_nat);
        let (dx_gn, dy_gn) = sampler_geo_nat.dem_dxy(DemAlgorithm::Slope { z_factor: 1.0 });
        assert!((dx_gn - 558.0).abs() < 1e-3);
        assert!((dy_gn - 1114.12).abs() < 1e-2);

        // dem_math_refs: None -> None; Some(b1 + b2) with b1_phys = 3*2+1 = 7, b2 = 4 => 11.0
        assert!(sampler.dem_math_refs(None).is_none());
        let prog1 = ExprProgram::compile("b1 + b2").unwrap();
        let refs1 = sampler.dem_math_refs(Some(&prog1)).unwrap();
        assert!((refs1[0].unwrap().data.get_f32(0) - 11.0).abs() < 1e-5);
        // OnceCell caches first evaluation
        let prog2 = ExprProgram::compile("b1 * 100").unwrap();
        let refs2 = sampler.dem_math_refs(Some(&prog2)).unwrap();
        assert!((refs2[0].unwrap().data.get_f32(0) - 11.0).abs() < 1e-5);
    }

    #[test]
    fn sample_continuous_alpha_detects_binary_vs_intermediate_alpha() {
        let sep_cmap = BboxCoordMap::Separable {
            u_cols: vec![0.0, 1.0],
            v_rows: vec![0.0, 1.0],
        };
        // Binary alpha (0 and 255 only) -> returns None
        let bin_tile = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[0.0, 255.0, 255.0, 0.0])],
        });
        let bin_tiles = vec![vec![Some(bin_tile)]];
        let sampler_bin = BboxSampler::new(default_params(2, 2, 2, 2, &sep_cmap, &bin_tiles));
        assert!(sampler_bin.sample_continuous_alpha(None).is_none());
        assert!(sampler_bin.sample_continuous_alpha(Some((1, 255.0))).is_none());

        // Intermediate alpha (127.5 out of 255.0) on Exact2D with one NaN coordinate -> 0.0
        let inter_tile = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[0.0, 127.5, 255.0, 64.0])],
        });
        let inter_tiles = vec![vec![Some(inter_tile)]];
        let exact_cmap = BboxCoordMap::Exact2D {
            u_map: vec![0.0, 1.0, 0.0, f32::NAN],
            v_map: vec![0.0, 0.0, 1.0, f32::NAN],
        };
        let sampler_exact =
            BboxSampler::new(default_params(2, 2, 2, 2, &exact_cmap, &inter_tiles));
        let alpha = sampler_exact
            .sample_continuous_alpha(Some((1, 255.0)))
            .expect("intermediate alpha");
        assert_eq!(alpha.len(), 4);
        assert!((alpha[0] - 0.0).abs() < 1e-4);
        assert!((alpha[1] - 127.5).abs() < 1e-4);
        assert!((alpha[2] - 255.0).abs() < 1e-4);
        assert!((alpha[3] - 0.0).abs() < 1e-4, "NaN coord should map to 0.0");

        // Intermediate alpha on Separable + Bilinear -> exercises plane_of fast path
        let mut p_sep = default_params(2, 2, 2, 2, &sep_cmap, &inter_tiles);
        p_sep.resample = ResampleMode::Bilinear;
        let sampler_sep = BboxSampler::new(p_sep);
        let alpha_sep = sampler_sep
            .sample_continuous_alpha(Some((1, 255.0)))
            .expect("separable intermediate alpha");
        assert_eq!(alpha_sep.len(), 4);
        assert!((alpha_sep[1] - 127.5).abs() < 1e-3);
    }

    #[test]
    fn eval_expr_spectral_dem_complex_speckle_and_pansharpen_planes() {
        // 8x8 tilted elevation ramp z(x,y) = 10*x + 20*y (large enough that halo=2 around [3,4] stays inbounds)
        let mut elev = Vec::with_capacity(64);
        for y in 0..8 {
            for x in 0..8 {
                elev.push((10 * x + 20 * y) as f32);
            }
        }
        let tile = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(8, 8, &elev),
                make_const_band(8, 8, 20.0),
                make_const_band(8, 8, 60.0),
                make_const_band(8, 8, 40.0),
                make_const_band(8, 8, 50.0),
            ],
        });
        let tiles = vec![vec![Some(tile)]];
        let exact_cmap = BboxCoordMap::Exact2D {
            u_map: vec![3.0, 4.0, 3.0, f32::NAN],
            v_map: vec![3.0, 3.0, 4.0, f32::NAN],
        };
        let sampler = BboxSampler::new(default_params(2, 2, 8, 8, &exact_cmap, &tiles));

        // 1. Non-halo ExprProgram: b2 + b3 = 80, masked pixel stays NaN
        let prog = ExprProgram::compile("b2 + b3").unwrap();
        let expr_out = sampler.eval_expr_plane(&prog);
        assert_eq!(expr_out.len(), 4);
        assert!((expr_out[0] - 80.0).abs() < 1e-5);
        assert!(expr_out[3].is_nan());

        // 2. Halo ExprProgram: focal_mean(b2, 1) on constant 20.0 -> 20.0, masked pixel stays NaN
        let halo_prog = ExprProgram::compile("focal_mean(b2, 1)").unwrap();
        assert!(halo_prog.halo_pixels() > 0);
        let halo_out = sampler.eval_expr_plane(&halo_prog);
        assert_eq!(halo_out.len(), 4);
        assert!((halo_out[0] - 20.0).abs() < 1e-4);
        assert!(halo_out[3].is_nan());

        // 3. SpectralExpr::NormalizedDiff on (b3=60, b2=20) => (60-20)/(60+20) = 0.5
        let spec_out = sampler.eval_spectral_plane(SpectralExpr::NormalizedDiff, &[3, 2, 1, 1]);
        assert!((spec_out[0] - 0.5).abs() < 1e-5);
        assert!(spec_out[3].is_nan());

        // 4. DEM scalar (Slope & windowed TPI radius=2) + ShadedRelief on separable 2x2 interior
        let sep_cmap = BboxCoordMap::Separable {
            u_cols: vec![3.0, 4.0],
            v_rows: vec![3.0, 4.0],
        };
        let dem_sampler = BboxSampler::new(default_params(2, 2, 8, 8, &sep_cmap, &tiles));
        let dem_refs = dem_sampler.band_refs(1);
        let dem_src = dem_sampler.make_src(&dem_refs);
        let slope = dem_sampler.eval_dem_scalar_plane(&dem_src, DemAlgorithm::Slope { z_factor: 1.0 });
        assert_eq!(slope.len(), 4);
        assert!(slope.iter().all(|v| v.is_finite() && *v > 0.0 && *v < 90.0));

        let tpi = dem_sampler.eval_dem_scalar_plane(
            &dem_src,
            DemAlgorithm::Tpi {
                radius: 2,
                radius_m: None,
                normalize: true,
            },
        );
        assert_eq!(tpi.len(), 4);
        assert!(tpi.iter().all(|v| v.is_finite() && v.abs() < 1e-3));

        let sr = dem_sampler.eval_dem_shaded_relief(
            &dem_src,
            DemAlgorithm::ShadedRelief {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
                blend_intensity: 0.5,
                multidirectional: false,
                cast_shadows: false,
                ambient_svf: 0.0,
                shadow_radius: 0,
                penumbra_deg: 0.0,
            },
            (0.0, 100.0),
            ColormapName::Terrain,
            None,
        );
        assert_eq!(sr.len(), 4);
        assert!(sr.iter().all(|px| px[3] == 255));

        // 5. Speckle filter with & without post (and to_db stripping when post is Some)
        let sp_plain = dem_sampler.eval_speckle_planes(
            &[2],
            SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: false,
            },
            None,
        );
        assert_eq!(sp_plain.len(), 1);
        assert_eq!(sp_plain[0].len(), 4);
        assert!((sp_plain[0][0] - 20.0).abs() < 1e-3);

        let sp_post = dem_sampler.eval_speckle_planes(
            &[3, 2],
            SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: true,
            },
            Some(SpectralExpr::Ratio),
        );
        assert_eq!(sp_post.len(), 1);
        // Ratio of 60 / 20 = 3.0 (proves to_db was stripped before Ratio)
        assert!((sp_post[0][0] - 3.0).abs() < 1e-3, "got {}", sp_post[0][0]);

        // 6. Pansharpen: Brovey (4-band) and HPM (5-band)
        let brovey_params = PansharpenParams::default();
        let [br, bg, bb] = dem_sampler.eval_pansharpen_planes(
            &[2, 3, 4, 5, 0],
            4,
            &brovey_params,
            ResampleMode::Nearest,
        );
        assert_eq!((br.len(), bg.len(), bb.len()), (4, 4, 4));
        assert!(br.iter().chain(&bg).chain(&bb).all(|v| v.is_finite()));

        let hpm_params = PansharpenParams {
            method: PansharpenMethod::Hpm,
            weights: [0.25, 0.25, 0.25, 0.25],
            has_nir: true,
            hpm_ratio: 2.0,
        };
        let [hr, hg, hb] = dem_sampler.eval_pansharpen_planes(
            &[2, 3, 4, 1, 5],
            5,
            &hpm_params,
            ResampleMode::Nearest,
        );
        assert_eq!((hr.len(), hg.len(), hb.len()), (4, 4, 4));
        assert!(hr.iter().chain(&hg).chain(&hb).all(|v| v.is_finite()));

        // 7. Complex plane & complex coherence plane
        let ctile = Arc::new(DecodedTile {
            bands: vec![
                make_complex_band(8, 8, &[3.0; 64], &[4.0; 64]),
                make_complex_band(8, 8, &[3.0; 64], &[4.0; 64]),
            ],
        });
        let ctiles = vec![vec![Some(ctile)]];
        let c_sampler = BboxSampler::new(default_params(2, 2, 8, 8, &sep_cmap, &ctiles));
        let amp = c_sampler.eval_complex_plane(1, ComplexMode::Amplitude);
        let inten = c_sampler.eval_complex_plane(1, ComplexMode::Intensity);
        assert!((amp[0] - 5.0).abs() < 1e-5);
        assert!((inten[0] - 25.0).abs() < 1e-4);
        let coh = c_sampler.eval_complex_coherence_plane([1, 2], 3);
        assert_eq!(coh.len(), 4);
        assert!((coh[0] - 1.0).abs() < 1e-4, "identical complex bands must have coherence 1.0, got {}", coh[0]);
    }

    fn assert_plane_bit_identical_to_sample_mode(sampler: &BboxSampler<'_>, src: &BandSource<'_>) {
        let plane = sampler
            .plane_of(src)
            .expect("eligible separable nearest request must produce plane");
        assert_eq!(plane.len(), sampler.w * sampler.h);
        sampler.coord_map.for_each_uv(sampler.w, sampler.h, |i, u, v| {
            let expected = sampler.sample_mode(src, u, v, ResampleMode::Nearest);
            let actual = plane[i];
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "bit mismatch at px={} py={} (u={u:?}, v={v:?}): plane={actual:?} ({:#010x}) vs sample_mode={expected:?} ({:#010x})",
                i % sampler.w,
                i / sampler.w,
                actual.to_bits(),
                expected.to_bits()
            );
        });
    }

    #[test]
    fn nearest_grid_bit_identical_edges_nonmonotonic_payloads_and_row_dedup() {
        let custom_nan = f32::from_bits(0x7fc0_1234);
        // 4x4 F32 tile with -0.0, custom NaN payload, and distinct finite values
        let vals = [
            -0.0, 1.0, 2.0, 3.0,
            10.0, custom_nan, 12.0, 13.0,
            20.0, 21.0, f32::NAN, 23.0,
            30.0, 31.0, 32.0, 33.0,
        ];
        let tile = Arc::new(DecodedTile {
            bands: vec![make_f32_band(4, 4, &vals)],
        });
        let tiles = vec![vec![Some(tile)]];

        // Edge coords: below -0.5, exact -0.5, just below 3.5, exact 3.5 (rounds to 4 -> OOB),
        // non-finite, reversed & repeated columns, non-adjacent repeated rows.
        let just_below_neg_half = f32::from_bits((-0.5f32).to_bits() + 1);
        let just_below_hi_edge = f32::from_bits(3.5f32.to_bits() - 1);
        let u_cols = vec![
            just_below_neg_half,
            -0.5,
            3.0,
            1.0,
            f32::NAN,
            0.0,
            just_below_hi_edge,
            3.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.4999,
        ];
        let v_rows = vec![
            2.0,
            0.0,
            f32::NAN,
            2.0, // non-adjacent repeat of row 0
            -0.5, // rounds to 0 -> repeat of row 1
            3.5, // rounds to 4 -> invalid
            1.0,
            just_below_hi_edge, // rounds to 3
            1.2, // repeat of row 6
        ];

        // Verify NearestGrid row deduplication: exactly one Gather per distinct valid yi {2, 0, 1, 3}.
        let grid = NearestGrid::new(&u_cols, &v_rows, 4, 4).unwrap();
        let gather_count = grid
            .row_ops
            .iter()
            .filter(|op| matches!(op, NearestRowOp::Gather(_)))
            .count();
        assert_eq!(gather_count, 4);
        assert_eq!(grid.row_ops[3], NearestRowOp::Copy(0));
        assert_eq!(grid.row_ops[4], NearestRowOp::Copy(1));
        assert_eq!(grid.row_ops[5], NearestRowOp::Invalid);
        assert_eq!(grid.row_ops[8], NearestRowOp::Copy(6));

        let cmap = BboxCoordMap::Separable {
            u_cols: u_cols.clone(),
            v_rows: v_rows.clone(),
        };
        let mut p = default_params(u_cols.len(), v_rows.len(), 4, 4, &cmap, &tiles);
        p.resample = ResampleMode::Nearest;
        let sampler = BboxSampler::new(p);
        let refs = sampler.band_refs(1);
        let src = sampler.make_src(&refs);
        assert_plane_bit_identical_to_sample_mode(&sampler, &src);

        // All-invalid axes
        let empty_cmap = BboxCoordMap::Separable {
            u_cols: vec![f32::NAN, -1.0, 4.0],
            v_rows: vec![-0.6, 3.5],
        };
        let mut p_empty = default_params(3, 2, 4, 4, &empty_cmap, &tiles);
        p_empty.resample = ResampleMode::Nearest;
        let s_empty = BboxSampler::new(p_empty);
        let r_empty = s_empty.band_refs(1);
        let src_empty = s_empty.make_src(&r_empty);
        assert_plane_bit_identical_to_sample_mode(&s_empty, &src_empty);
    }

    #[test]
    fn nearest_grid_bit_identical_across_dtypes_seams_missing_blocks_scale_override_and_sparse() {
        let stats_ok = BlockStats {
            min: 0.0,
            max: 100.0,
            all_nodata: false,
            no_nodata: false,
        };
        // 2x2 grid of 4x4 tiles (8x8 IFD), with top-right block missing (`None`)
        let make_block_f32 = |base: f32| {
            let vals: Vec<f32> = (0..16).map(|i| base + i as f32).collect();
            make_f32_band(4, 4, &vals)
        };
        let tiles_grid: Vec<Vec<Option<Arc<DecodedTile>>>> = vec![vec![
            Some(Arc::new(DecodedTile {
                bands: vec![make_block_f32(0.0)],
            })),
            None, // missing sparse block
            Some(Arc::new(DecodedTile {
                bands: vec![make_block_f32(100.0)],
            })),
            Some(Arc::new(DecodedTile {
                bands: vec![make_block_f32(200.0)],
            })),
        ]];

        // Test 3 column regimes on the 2x2 tile grid:
        // 1. Contiguous ascending across seam
        // 2. Dense upsampling across seam (10 cols spanning 8 source cols)
        // 3. Sparse wide span (2 cols spanning 8 source cols: span=8 > 2*2=4 -> sample_inbounds)
        let cases: &[(&str, Vec<f32>, Vec<f32>)] = &[
            ("contiguous_asc", (0..8).map(|i| i as f32).collect(), (0..8).map(|i| i as f32).collect()),
            (
                "dense_upsample",
                (0..11).map(|i| i as f32 * 0.7).collect(),
                (0..11).map(|i| i as f32 * 0.7).collect(),
            ),
            ("sparse_wide", vec![0.0, 7.0], vec![0.0, 3.0, 4.0, 7.0]),
        ];

        for &(_label, ref us, ref vs) in cases {
            for (nodata_ov, unscale) in [(None, false), (Some(5.0), false), (Some(102.0), true)] {
                let cmap = BboxCoordMap::Separable {
                    u_cols: us.clone(),
                    v_rows: vs.clone(),
                };
                let so = [(2.5f32, -10.0f32)];
                let mut p = default_params(us.len(), vs.len(), 8, 8, &cmap, &tiles_grid);
                p.ifd_tile_width = 4;
                p.ifd_tile_height = 4;
                p.grid_w = 2;
                p.grid_h = 2;
                p.resample = ResampleMode::Nearest;
                p.nodata_override = nodata_ov;
                p.band_scale_offsets = &so;
                p.apply_source_unscale = unscale;
                let sampler = BboxSampler::new(p);
                let refs = sampler.band_refs(1);
                let src = sampler.make_src(&refs);
                assert_plane_bit_identical_to_sample_mode(&sampler, &src);
            }
        }

        // Exercise every scalar BandData variant: F64 (with override sensitive to f32 narrowing),
        // U8, U16, I64 (with valid mask), U64 (with valid mask), RgbU8Channel.
        let f64_near_one = 1.0_f64 + 1e-12; // rounds to 1.0f32 when narrowed!
        let scalar_bands = vec![
            DecodedBand {
                width: 4,
                height: 2,
                data: BandData::F64(
                    vec![f64_near_one, 2.0, f64::NAN, 4.0, 5.0, 6.0, 7.0, 8.0].into(),
                ),
                stats: stats_ok,
            },
            DecodedBand {
                width: 4,
                height: 2,
                data: BandData::U8 {
                    data: vec![0, 1, 2, 255, 4, 5, 6, 7].into(),
                    nodata: Some(255),
                },
                stats: stats_ok,
            },
            DecodedBand {
                width: 4,
                height: 2,
                data: BandData::U16 {
                    data: vec![0, 10, 65535, 30, 40, 50, 60, 70].into(),
                    nodata: Some(65535),
                },
                stats: stats_ok,
            },
            DecodedBand {
                width: 4,
                height: 2,
                data: BandData::I64 {
                    data: vec![-5, 1, 2, 3, 4, 5, 6, 7].into(),
                    nodata: Some(-5),
                    valid: Some(vec![1u8, 0, 1, 1, 1, 1, 1, 1].into()),
                },
                stats: stats_ok,
            },
            DecodedBand {
                width: 4,
                height: 2,
                data: BandData::U64 {
                    data: vec![0, 10, 20, 30, 40, 50, 60, 70].into(),
                    nodata: Some(0),
                    valid: Some(vec![1u8, 1, 0, 1, 1, 1, 1, 1].into()),
                },
                stats: stats_ok,
            },
            DecodedBand {
                width: 4,
                height: 2,
                data: BandData::RgbU8Channel {
                    rgb: Arc::from((0..24u8).collect::<Vec<_>>()),
                    channel: 1,
                    nodata: Some(4),
                },
                stats: stats_ok,
            },
        ];
        let dtype_tiles = vec![vec![Some(Arc::new(DecodedTile {
            bands: scalar_bands,
        }))]];
        let dtype_cmap = BboxCoordMap::Separable {
            u_cols: vec![-0.6, 0.0, 0.4, 1.2, 2.0, 3.0, 3.6],
            v_rows: vec![0.0, 0.2, 1.0, 1.6],
        };
        let so = [(0.5f32, 3.0f32); 6];
        let mut p_dt = default_params(7, 4, 4, 2, &dtype_cmap, &dtype_tiles);
        p_dt.ifd_tile_width = 4;
        p_dt.ifd_tile_height = 2;
        p_dt.resample = ResampleMode::Nearest;
        p_dt.nodata_override = Some(1.0); // matches narrowed f64_near_one
        p_dt.band_scale_offsets = &so;
        p_dt.apply_source_unscale = true;
        let s_dt = BboxSampler::new(p_dt);
        for b1 in 1..=6 {
            let refs = s_dt.band_refs(b1);
            let src = s_dt.make_src(&refs);
            assert_plane_bit_identical_to_sample_mode(&s_dt, &src);
        }

        // Complex source must decline plane_of (both Nearest and Bilinear) and preserve
        // component-wise override, scale/offset, and complex interpolation.
        let ctile = Arc::new(DecodedTile {
            bands: vec![make_complex_band(2, 2, &[3.0, 9.0, 1.0, -1.0], &[4.0, 0.0, 0.0, 0.0])],
        });
        let ctiles = vec![vec![Some(ctile)]];
        let c_cmap = BboxCoordMap::Separable {
            u_cols: vec![0.0, 1.0],
            v_rows: vec![0.0, 1.0],
        };
        let c_so = [(2.0f32, 1.0f32)];
        let mut p_c = default_params(2, 2, 2, 2, &c_cmap, &ctiles);
        p_c.resample = ResampleMode::Nearest;
        p_c.nodata_override = Some(9.0);
        p_c.band_scale_offsets = &c_so;
        p_c.apply_source_unscale = true;
        let s_c = BboxSampler::new(p_c);
        let r_c = s_c.band_refs(1);
        let src_c = s_c.make_src(&r_c);
        assert!(s_c.plane_of(&src_c).is_none());
        assert!(s_c.sample(&src_c, 1.0, 0.0).is_nan());
        // (3*2 + 1, 4*2) = (7, 8) -> hypot(7, 8)
        assert!((s_c.sample(&src_c, 0.0, 0.0) - 7.0f32.hypot(8.0)).abs() < 1e-5);

        // Bilinear on complex also declines plane_of so midpoint of (1+0i) and (-1+0i) is 0, not 1.
        let mut p_cb = default_params(2, 2, 2, 2, &c_cmap, &ctiles);
        p_cb.resample = ResampleMode::Bilinear;
        let s_cb = BboxSampler::new(p_cb);
        let r_cb = s_cb.band_refs(1);
        let src_cb = s_cb.make_src(&r_cb);
        assert!(s_cb.plane_of(&src_cb).is_none());
        assert!(s_cb.sample(&src_cb, 0.5, 1.0).abs() < 1e-5);

        // SeparableMasked must decline plane_of.
        let masked_cmap = BboxCoordMap::SeparableMasked {
            u_cols: vec![0.0, 1.0],
            v_rows: vec![0.0, 1.0],
            mask_bits: vec![0b0101],
        };
        let mut p_m = default_params(2, 2, 4, 2, &masked_cmap, &dtype_tiles);
        p_m.ifd_tile_width = 4;
        p_m.ifd_tile_height = 2;
        p_m.resample = ResampleMode::Nearest;
        let s_m = BboxSampler::new(p_m);
        let r_m = s_m.band_refs(1);
        let src_m = s_m.make_src(&r_m);
        assert!(s_m.plane_of(&src_m).is_none());
    }
}
