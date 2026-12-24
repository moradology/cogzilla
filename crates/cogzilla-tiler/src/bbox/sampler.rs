//! Shared CPU band-sampling and spatial-stencil evaluators for bbox/preview renders.

use rustc_hash::FxHashMap;
use std::cell::OnceCell;
use std::sync::Arc;

use crate::shims::ExprProgram;
use cogzilla_codec::{DecodedBand, DecodedTile};
use cogzilla_kernel::{
    BandSource, ColormapName, CustomColormapLookup, DemAlgorithm, PansharpenMethod,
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
        let i = cogzilla_kernel::nearest_index(c);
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

        enum RowSeen {
            Empty,
            Ascending { last_y: i32, first_out_row: usize },
            Indexed(FxHashMap<i32, usize>),
        }
        let mut row_ops = Vec::with_capacity(h);
        let mut seen = RowSeen::Empty;
        for (py, &v) in vs.iter().enumerate() {
            let yi = Self::nearest_index(v, ifd_h);
            if yi < 0 {
                row_ops.push(NearestRowOp::Invalid);
                continue;
            }
            if let RowSeen::Ascending { last_y, .. } = seen
                && yi < last_y
            {
                let mut map = FxHashMap::with_capacity_and_hasher(h, Default::default());
                for (prev_py, &op) in row_ops.iter().enumerate() {
                    if let NearestRowOp::Gather(prev_yi) = op {
                        map.insert(prev_yi, prev_py);
                    }
                }
                seen = RowSeen::Indexed(map);
            }
            let op = match &mut seen {
                RowSeen::Empty => {
                    seen = RowSeen::Ascending {
                        last_y: yi,
                        first_out_row: py,
                    };
                    NearestRowOp::Gather(yi)
                }
                RowSeen::Ascending {
                    last_y,
                    first_out_row,
                } if yi == *last_y => NearestRowOp::Copy(*first_out_row),
                RowSeen::Ascending {
                    last_y,
                    first_out_row,
                } => {
                    *last_y = yi;
                    *first_out_row = py;
                    NearestRowOp::Gather(yi)
                }
                RowSeen::Indexed(map) => match map.entry(yi) {
                    std::collections::hash_map::Entry::Occupied(e) => NearestRowOp::Copy(*e.get()),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(py);
                        NearestRowOp::Gather(yi)
                    }
                },
            };
            row_ops.push(op);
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
    params: BboxSamplerParams<'a>,
    pub grid_len: usize,
    pub straight_alpha: Option<(u16, f32)>,
    /// Block decoding left samples under zero alpha in place, so images draw binary alpha too.
    pub draw_binary_alpha: bool,
    wide_cell: OnceCell<Option<WidenedSampler>>,
    ms_wide_cell: OnceCell<Option<WidenedSampler>>,
    nearest_grid: OnceCell<Option<NearestGrid>>,
    dem_math_cell: OnceCell<Vec<Option<DecodedBand>>>,
}

impl<'a> std::ops::Deref for BboxSampler<'a> {
    type Target = BboxSamplerParams<'a>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.params
    }
}

pub(super) struct BboxSamplerParams<'a> {
    pub probe: cogzilla_rt::work::CancelProbe,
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
    pub band_scale_offsets: &'a [(f64, f64)],
    pub apply_source_unscale: bool,
    pub nodata_override: Option<f64>,
    pub resample: ResampleMode,
    pub direct_grid: bool,
    /// The output is raw integer pixels, neither unscaled nor computed on, so an average rounds
    /// to one as GDAL's does.
    pub integer_source: bool,
    pub footprint_sx: f32,
    pub footprint_sy: f32,
    pub oblique: Option<crate::geo::PixelFootprint>,
    /// Rounded averages off the direct grid. `None` when the source is not integer.
    pub integer_average: Option<&'a super::geom::IntegerAverageGrid>,
    pub widen_kernel: bool,
    pub native_dem_dxy: Option<(f32, f32)>,
    pub dlx: f64,
    pub dly: f64,
    pub ground_meters_scale: Option<(f64, f64)>,
    pub is_geographic_crs: bool,
    pub coord_map: &'a BboxCoordMap,
    /// Exactly projected halo ring for 1-wide/1-tall outputs (see `BboxGridGeom::halo_ring`).
    pub halo_ring: Option<&'a super::geom::HaloRingUv>,
    pub cog_tiles: &'a [Vec<Option<Arc<DecodedTile>>>],
}

impl<'a> BboxSampler<'a> {
    pub(super) fn new(params: BboxSamplerParams<'a>) -> Self {
        let grid_len = (params.grid_w * params.grid_h) as usize;
        Self {
            params,
            grid_len,
            straight_alpha: None,
            draw_binary_alpha: false,
            wide_cell: OnceCell::new(),
            ms_wide_cell: OnceCell::new(),
            nearest_grid: OnceCell::new(),
            dem_math_cell: OnceCell::new(),
        }
    }

    fn init_wide(&self, mode: ResampleMode) -> Option<WidenedSampler> {
        // Fixed cubic falls back to bilinear on a missing tap, including on separable grids.
        let use_sep = matches!(self.coord_map, BboxCoordMap::Separable { .. })
            && mode.convolution_radius() != 0
            && mode != ResampleMode::Cubic;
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

    pub(super) fn for_each_terrain_sample(
        &self,
        src: &BandSource<'_>,
        algorithm: cogzilla_kernel::DemAlgorithm,
        mut f: impl FnMut(usize, f64),
    ) {
        if algorithm.is_terrain_rgb_encoding() && src.has_f64_samples() {
            let mode = self.resample;
            self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
                let elevation = if self.direct_grid && mode.is_footprint() {
                    cogzilla_kernel::render::sample_native_footprint(
                        src, i, self.w, self.h, mode, false,
                    )
                } else if let Some(fp) = self.oblique
                    && mode.is_footprint()
                {
                    fp.sample(src, u.into(), v.into(), mode)
                } else {
                    cogzilla_kernel::sample_f64_scaled(
                        src,
                        u.into(),
                        v.into(),
                        self.footprint_sx.into(),
                        self.footprint_sy.into(),
                        mode,
                    )
                };
                f(i, elevation);
            });
            return;
        }
        if self.resample == ResampleMode::Nearest
            && let Some(p) = self.plane_of(src)
        {
            for (i, &v) in p[..self.w * self.h].iter().enumerate() {
                f(i, v.into());
            }
            return;
        }
        self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
            f(i, self.sample_at(i, src, u, v).into());
        });
    }

    pub(super) fn sample_mode(
        &self,
        src: &BandSource<'_>,
        u: f32,
        v: f32,
        mode: ResampleMode,
    ) -> f32 {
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
            && mode.is_footprint()
        {
            return fp.sample(src, f64::from(u), f64::from(v), mode) as f32;
        }
        if mode.convolution_radius() != 0
            && let Some(wide) = self.wide_for(mode)
        {
            return wide.sample(src, u, v);
        }
        cogzilla_kernel::sample_general_unwidened(
            src,
            u,
            v,
            self.footprint_sx,
            self.footprint_sy,
            mode,
        )
    }

    pub(super) fn sample_at(&self, i: usize, src: &BandSource<'_>, u: f32, v: f32) -> f32 {
        if self.direct_grid && self.resample.is_footprint() && !src.is_complex() {
            return cogzilla_kernel::render::sample_native_footprint_f32(
                src,
                i,
                self.w,
                self.h,
                self.resample,
                self.rounds_average(src),
            );
        }
        // The map says whether the pixel is drawn. Its f32 coordinates cannot settle a tie.
        if let Some(average) = self.integer_average
            && u.is_finite()
            && v.is_finite()
            && self.rounds_average(src)
        {
            return average.sample(src, (i % self.w, i / self.w)) as f32;
        }
        self.sample(src, u, v)
    }

    pub(super) fn sample(&self, src: &BandSource<'_>, u: f32, v: f32) -> f32 {
        self.sample_mode(src, u, v, self.resample)
    }

    /// GDAL keeps the source type through resampling, whichever way either grid is turned.
    /// Scaled samples are no longer integers.
    fn rounds_average(&self, src: &BandSource<'_>) -> bool {
        self.resample == ResampleMode::Average
            && self.integer_source
            && src.scale_offset_f64().is_none()
            && !src.is_complex()
    }

    /// Build tile-band references + `(scale, offset)` for a 1-based band index across single
    /// (chunky/planar) or multi-COG requests.
    pub(super) fn band_refs(&self, b_1based: u16) -> (Vec<Option<&'a DecodedBand>>, (f64, f64)) {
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
        refs: &'b (Vec<Option<&'a DecodedBand>>, (f64, f64)),
    ) -> BandSource<'b> {
        let (ref blocks, (sc, off)) = *refs;
        self.make_raw_src(blocks)
            .with_nodata_override(self.nodata_override)
            .with_scale_offset_f64(sc, off)
    }

    /// Evaluate a terrain/DEM band-math program block-by-block once on CPU fallback.
    pub(super) fn dem_math_refs(
        &self,
        math: Option<&ExprProgram>,
    ) -> Option<Vec<Option<&DecodedBand>>> {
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
            crate::shims::band_math_blocks(prog, &inputs)
        });
        Some(blocks.iter().map(Option::as_ref).collect())
    }

    pub(super) fn resolve_dem(&self, alg: DemAlgorithm) -> crate::algorithms::ResolvedDemGrid {
        let (dx, dy) = match self.native_dem_dxy {
            Some((nx, ny)) => (f64::from(nx), f64::from(ny)),
            None => (self.dlx, self.dly),
        };
        crate::algorithms::ResolvedDemGrid::from_scaled(
            alg,
            dx,
            dy,
            self.is_geographic_crs,
            self.ground_meters_scale,
            1e-6,
        )
    }

    pub(super) fn dem_dxy(&self, alg: DemAlgorithm) -> (f32, f32) {
        let g = self.resolve_dem(alg);
        (g.dx_m, g.dy_m)
    }

    pub(super) fn sample_continuous_alpha(
        &self,
        alpha_band_info: Option<(u16, f32)>,
    ) -> Option<Vec<f32>> {
        let (alpha_b1, full_opaque) = alpha_band_info?;
        let (refs, _) = self.band_refs(alpha_b1);
        let alpha_src = self
            .make_raw_src(&refs)
            .with_scale_offset(255.0 / full_opaque, 0.0);
        let draw_binary =
            self.draw_binary_alpha && cogzilla_kernel::has_transparency(&alpha_src, full_opaque);
        if !draw_binary && !cogzilla_kernel::has_intermediate_alpha(&alpha_src, full_opaque) {
            return None;
        }
        let mut plane = self.sample_plane(&alpha_src);
        for v in &mut plane {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        Some(plane)
    }

    pub(super) fn sample_weighted_color(
        &self,
        src: &BandSource<'_>,
        (band, full): (u16, f32),
        opacity: &[f32],
    ) -> Vec<f32> {
        let (refs, _) = self.band_refs(band);
        let alpha = self
            .make_raw_src(&refs)
            .with_scale_offset(255.0 / full, 0.0);
        cogzilla_kernel::sample_alpha_weighted(src, &alpha, opacity, |product| {
            self.sample_plane(product)
        })
    }

    pub(super) fn sample_plane(&self, src: &BandSource<'_>) -> Vec<f32> {
        if let Some(p) = self.plane_of(src) {
            return p[..self.w * self.h].to_vec();
        }
        let mut buf = vec![0.0; self.w * self.h];
        self.coord_map.for_each_uv(self.w, self.h, |i, u, v| {
            buf[i] = self.sample_at(i, src, u, v);
        });
        buf
    }

    pub(super) fn sample_halo_ring(&self, src: &BandSource<'_>, halo: usize) -> Vec<f32> {
        sample_halo_ring_with(
            self.w,
            self.h,
            self.coord_map,
            self.halo_ring,
            halo,
            |index, u, v| {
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
                } else if let Some(i) = index {
                    self.sample_at(i, src, u, v)
                } else {
                    self.sample(src, u, v)
                }
            },
        )
    }

    pub(super) fn eval_expr_plane(&self, prog: &ExprProgram) -> Vec<f32> {
        let ref_vecs: Vec<_> = prog.used_bands.iter().map(|&b| self.band_refs(b)).collect();
        let srcs: Vec<_> = ref_vecs.iter().map(|r| self.make_src(r)).collect();
        let halo = prog.halo_pixels();
        let (ifd_w, ifd_h) = (self.ifd_width as f32, self.ifd_height as f32);
        let in_bounds =
            |u: f32, v: f32| u >= -0.5 && u < ifd_w - 0.5 && v >= -0.5 && v < ifd_h - 0.5;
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
                    vals[k] = self.sample_at(i, &srcs[k], u, v);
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
        custom_lut: Option<&CustomColormapLookup>,
    ) -> Vec<[u8; 4]> {
        let halo = algorithm.halo_pixels().max(1) as usize;
        let ring = self.sample_halo_ring(src, halo);
        let ramp = cogzilla_raster::RescaleSpec::new(rescale.0, rescale.1);
        let lut_rgb = &colormap.lut().rgb_table();
        let (dx_m, dy_m) = if algorithm.uses_horizon_lighting() {
            self.dem_dxy(algorithm)
        } else {
            (1.0, 1.0)
        };
        let sr_style = cogzilla_kernel::ShadedReliefStyle {
            ramp,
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
        let dem = self.resolve_dem(algorithm);
        let ring = self.sample_halo_ring(src, dem.halo);
        cogzilla_kernel::eval_dem_scalar_plane(
            &ring,
            cogzilla_kernel::DemPlaneGrid {
                w: self.w,
                h: self.h,
                halo: dem.halo,
                dx_m: dem.dx_m,
                dy_m: dem.dy_m,
            },
            dem.algorithm,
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
                let val = self.sample_at(i, s, u, v);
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

    pub(super) fn eval_complex_coherence_plane(
        &self,
        bands_1based: [u16; 2],
        window: u8,
    ) -> Vec<f32> {
        let halo = usize::from(window) / 2;
        let r1 = self.band_refs(bands_1based[0]);
        let r2 = self.band_refs(bands_1based[1]);
        let s1 = self.make_src(&r1);
        let s2 = self.make_src(&r2);
        let sample_complex_ring = |src: &BandSource<'_>| -> (Vec<f32>, Vec<f32>) {
            let re = sample_halo_ring_with(
                self.w,
                self.h,
                self.coord_map,
                self.halo_ring,
                halo,
                |_, u, v| {
                    cogzilla_kernel::sample_complex_pair_scaled(
                        src,
                        u,
                        v,
                        self.footprint_sx,
                        self.footprint_sy,
                        self.resample,
                    )
                    .0
                },
            );
            let im = sample_halo_ring_with(
                self.w,
                self.h,
                self.coord_map,
                self.halo_ring,
                halo,
                |_, u, v| {
                    cogzilla_kernel::sample_complex_pair_scaled(
                        src,
                        u,
                        v,
                        self.footprint_sx,
                        self.footprint_sy,
                        self.resample,
                    )
                    .1
                },
            );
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
                    self.sample_at(i, &s_pan, u, v),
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
///
/// An axis with a single output pixel has no neighbour to extrapolate from, so those outputs take
/// their ring from `projected` (each halo pixel projected exactly by the grid builder). Without
/// it the ring repeats the edge pixel.
pub(super) fn sample_halo_ring_with(
    w: usize,
    h: usize,
    coord_map: &BboxCoordMap,
    projected: Option<&super::geom::HaloRingUv>,
    halo: usize,
    mut eval: impl FnMut(Option<usize>, f32, f32) -> f32,
) -> Vec<f32> {
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;
    let mut ring = vec![f32::NAN; rw * rh];
    if w == 0 || h == 0 {
        return ring;
    }
    let projected = projected.filter(|p| {
        p.w == w
            && p.h == h
            && p.halo >= halo
            && p.uv.len() == 2 * p.halo * (w + 2 * p.halo) + 2 * h * p.halo
    });
    // Source `(u, v)` at output column `px` (possibly outside the grid) on in-grid row `py`.
    let col_ext = |px: isize, py: usize| -> (f32, f32) {
        let cx = px.clamp(0, w as isize - 1);
        let (u, v) = coord_map.uv(cx as usize, py, w, h);
        let dx = px - cx;
        if dx == 0 {
            return (u, v);
        }
        let (su, sv) = if w >= 2 {
            let n = if dx < 0 { cx + 1 } else { cx - 1 };
            let (un, vn) = coord_map.uv(n as usize, py, w, h);
            (u - un, v - vn)
        } else {
            (0.0, 0.0)
        };
        let k = dx.unsigned_abs() as f32;
        (u + k * su, v + k * sv)
    };
    // Rows outside the grid extrapolate from the (column-extended) edge rows.
    let uv_ext = |px: isize, py: isize| -> (f32, f32) {
        let cy = py.clamp(0, h as isize - 1);
        let (u, v) = col_ext(px, cy as usize);
        let dy = py - cy;
        if dy == 0 {
            return (u, v);
        }
        let (su, sv) = if h >= 2 {
            let n = if dy < 0 { cy + 1 } else { cy - 1 };
            let (un, vn) = col_ext(px, n as usize);
            (u - un, v - vn)
        } else {
            (0.0, 0.0)
        };
        let k = dy.unsigned_abs() as f32;
        (u + k * su, v + k * sv)
    };
    coord_map.for_each_uv(w, h, |i, u, v| {
        let py = i / w;
        let px = i % w;
        ring[(py + halo) * rw + px + halo] = eval(Some(i), u, v);
    });
    let hi = halo as isize;
    for ry in 0..rh {
        let interior_row = ry >= halo && ry < halo + h;
        for rx in 0..rw {
            if interior_row && rx >= halo && rx < halo + w {
                continue;
            }
            let (u, v) = match projected {
                Some(p) => p.get(halo, rx, ry),
                None => uv_ext(rx as isize - hi, ry as isize - hi),
            };
            ring[ry * rw + rx] = eval(None, u, v);
        }
    }
    ring
}

#[cfg(test)]
pub(super) mod tests;
