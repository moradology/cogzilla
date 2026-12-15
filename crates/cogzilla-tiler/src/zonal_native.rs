//! Exact analytical coverage-weighted & area-weighted polygon zonal statistics
//! directly on a COG native pixel grid (zero resampling).
//!
//! Polygon statistics use [`crate::CoverageModel::ExactAreaFraction`].

use std::sync::Arc;

use cogzilla_codec::DecodedTile;
use cogzilla_io::OpenedCog;
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_tiff::{GcpPoly, IfdMeta, PlanarConfig};
use cogzilla_zonal::{
    COV_EPS, Coverage, GeomKind, GroundMapping, HistDtype, PolygonMask, ProjectedMask,
    StatsOptions, Window, ZonalError, ZonalGeom, compute_f32_band_stats, geom_kind_for_mask,
    project_mask_to_grid,
};

/// Borrow an IFD's georeferencing as the IO-free grid view `cogzilla-zonal` projects onto.
pub(crate) fn grid_desc(ifd: &IfdMeta) -> cogzilla_zonal::GridDesc<'_> {
    cogzilla_zonal::GridDesc {
        width: ifd.width,
        height: ifd.height,
        pixel_to_crs: ifd.pixel_to_crs,
        gcp_poly: ifd.gcp_poly.as_deref(),
    }
}

use crate::block_store::CogBlockStore;
use crate::cog::{EngineStats, TilerContext};
use crate::error::TilerError;
use crate::gpu::{GpuBackend, try_gpu_weighted_polygon_bands, try_gpu_weighted_polygon_exprs};
use crate::work::{
    Admitted, acquire_lease_checked, exact_zonal_eval_bytes, ifd_decoded_blocks_bytes,
};

/// Maximum pixel count admitted for a single native exact-statistics window (`4096 × 4096`).
pub(crate) const MAX_EXACT_WINDOW_PX: usize = 4096 * 4096;
/// Maximum internal TIFF blocks admitted for a single native exact-statistics read.
pub(crate) const MAX_EXACT_BLOCKS: usize = 512;
/// Maximum retained band-samples (`pixels × bands`) admitted for a single exact-statistics read
/// (~256 MiB in `f32`).
pub(crate) const MAX_EXACT_TOTAL_SAMPLES: usize = 67_108_864;

/// How a caller enforces the block-count and total-sample caps on an admitted native window.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExactWindowCaps {
    /// Multiplier applied to `blocks_x * blocks_y` for [`MAX_EXACT_BLOCKS`] (`None` = caller checks).
    pub block_multiplier: Option<usize>,
    /// Retained band count for [`MAX_EXACT_TOTAL_SAMPLES`] (`None` = streaming or separate cap).
    pub retained_bands: Option<usize>,
}

/// Outcome of [`admit_exact_window`].
pub(crate) enum ExactWindowAdmission {
    Empty,
    FallbackToResampled,
    Admitted(usize, Box<ProjectedMask>),
}

/// The pixel window a projected mask touches (empty when it misses the grid).
#[inline]
pub(crate) fn proj_window(proj: &ProjectedMask) -> Window {
    proj.window().unwrap_or_default()
}

/// Larger side of a projected mask's window.
#[inline]
pub(crate) fn proj_max_dim(proj: &ProjectedMask) -> usize {
    let w = proj_window(proj);
    w.width.max(w.height)
}

/// Shared tile-window geometry and block-stitching helper for native-grid zonal pipelines.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileWindow {
    pub c0: usize,
    pub c1: usize,
    pub r0: usize,
    pub r1: usize,
    pub win_w: usize,
    pub n_px: usize,
    pub tw: usize,
    pub th: usize,
    pub tx0: usize,
    pub ty0: usize,
    pub blocks_x: usize,
    pub blocks_y: usize,
}

impl TileWindow {
    pub(crate) fn from_proj(ifd: &IfdMeta, proj: &ProjectedMask) -> Self {
        Self::from_window(ifd, proj_window(proj))
    }

    pub(crate) fn from_window(ifd: &IfdMeta, w: Window) -> Self {
        let (c0, c1, r0, r1) = (w.col0, w.col_end(), w.row0, w.row_end());
        let (win_w, win_h) = (w.width, w.height);
        let (tw, th) = (ifd.tile_width as usize, ifd.tile_height as usize);
        let (tx0, tx1) = (c0 / tw, c1.saturating_sub(1) / tw);
        let (ty0, ty1) = (r0 / th, r1.saturating_sub(1) / th);
        Self {
            c0,
            c1,
            r0,
            r1,
            win_w,
            n_px: win_w.saturating_mul(win_h),
            tw,
            th,
            tx0,
            ty0,
            blocks_x: tx1 - tx0 + 1,
            blocks_y: ty1 - ty0 + 1,
        }
    }

    pub(crate) fn plane_indices(&self, ifd: &IfdMeta, plane: u16) -> Vec<Option<u32>> {
        let mut indices = Vec::with_capacity(self.blocks_x * self.blocks_y);
        for ty in self.ty0..self.ty0 + self.blocks_y {
            for tx in self.tx0..self.tx0 + self.blocks_x {
                indices.push(Some(ifd.tile_index(tx as u32, ty as u32, plane) as u32));
            }
        }
        indices
    }

    pub(crate) async fn fetch_cog_tiles<S: CogBlockStore>(
        &self,
        ctx: &TilerContext<S>,
        cog: &Arc<OpenedCog>,
        ifd_idx: usize,
        sel_bands: &[u16],
    ) -> Result<(Vec<Option<Arc<DecodedTile>>>, bool), TilerError> {
        let ifd = &cog.index.ifds[ifd_idx];
        let is_planar = matches!(ifd.planar_config, PlanarConfig::Planar);
        let indices = if is_planar {
            let mut v = Vec::with_capacity(self.blocks_x * self.blocks_y * sel_bands.len());
            for &b1 in sel_bands {
                v.extend(self.plane_indices(ifd, b1 - 1));
            }
            v
        } else {
            self.plane_indices(ifd, 0)
        };
        Ok((ctx.get_blocks(cog, ifd_idx, &indices).await?, is_planar))
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StitchTileSpec<T = f32> {
    pub(crate) band_in_tile: usize,
    pub(crate) tile_w: usize,
    pub(crate) tile_h: usize,
    pub(crate) eff_nodata: Option<f64>,
    pub(crate) scale_off: Option<(T, T)>,
}

impl TileWindow {
    fn for_each_tile_rect(
        &self,
        probe: &cogzilla_rt::work::CancelProbe,
        tiles: &[Option<Arc<DecodedTile>>],
        band_in_tile: usize,
        tile_w: usize,
        tile_h: usize,
        mut copy_rect: impl FnMut(&cogzilla_codec::BandData, usize, usize, usize, usize, usize, usize),
    ) -> Result<(), cogzilla_rt::WorkError> {
        for (bi, tile_opt) in tiles.iter().enumerate() {
            probe.check()?;
            let Some(band) = tile_opt.as_ref().and_then(|t| t.bands.get(band_in_tile)) else {
                continue;
            };
            let tile_x0 = (self.tx0 + bi % self.blocks_x) * tile_w;
            let tile_y0 = (self.ty0 + bi / self.blocks_x) * tile_h;
            let (rx0, rx1) = (self.c0.max(tile_x0), self.c1.min(tile_x0 + tile_w));
            let (ry0, ry1) = (self.r0.max(tile_y0), self.r1.min(tile_y0 + tile_h));
            copy_rect(
                &band.data,
                rx0 - tile_x0,
                ry0 - tile_y0,
                rx1.saturating_sub(rx0),
                ry1.saturating_sub(ry0),
                rx0 - self.c0,
                ry0 - self.r0,
            );
        }
        Ok(())
    }

    pub(crate) fn stitch_tiles_into(
        &self,
        probe: &cogzilla_rt::work::CancelProbe,
        tiles: &[Option<Arc<DecodedTile>>],
        spec: StitchTileSpec<f32>,
        dst: &mut [f32],
    ) -> Result<(), cogzilla_rt::WorkError> {
        self.for_each_tile_rect(
            probe,
            tiles,
            spec.band_in_tile,
            spec.tile_w,
            spec.tile_h,
            |data, lx0, ly0, w, h, dx0, dy0| {
                cogzilla_kernel::copy_band_data_rect_to_f32(
                    data,
                    spec.tile_w,
                    lx0,
                    ly0,
                    w,
                    h,
                    dst,
                    self.win_w,
                    dx0,
                    dy0,
                    spec.eff_nodata,
                    spec.scale_off,
                    true,
                );
            },
        )
    }

    pub(crate) fn stitch_tiles(
        &self,
        probe: &cogzilla_rt::work::CancelProbe,
        tiles: &[Option<Arc<DecodedTile>>],
        spec: StitchTileSpec<f32>,
    ) -> Result<Vec<f32>, cogzilla_rt::WorkError> {
        probe.check()?;
        let mut pixels = vec![f32::NAN; self.n_px];
        self.stitch_tiles_into(probe, tiles, spec, &mut pixels)?;
        Ok(pixels)
    }

    pub(crate) fn stitch_tiles_into_f64(
        &self,
        probe: &cogzilla_rt::work::CancelProbe,
        tiles: &[Option<Arc<DecodedTile>>],
        spec: StitchTileSpec<f64>,
        dst: &mut [f64],
    ) -> Result<(), cogzilla_rt::WorkError> {
        self.for_each_tile_rect(
            probe,
            tiles,
            spec.band_in_tile,
            spec.tile_w,
            spec.tile_h,
            |data, lx0, ly0, w, h, dx0, dy0| {
                cogzilla_kernel::copy_band_data_rect_to_f64(
                    data,
                    spec.tile_w,
                    lx0,
                    ly0,
                    w,
                    h,
                    dst,
                    self.win_w,
                    dx0,
                    dy0,
                    spec.eff_nodata,
                    spec.scale_off,
                    true,
                );
            },
        )
    }

    pub(crate) fn stitch_tiles_f64(
        &self,
        probe: &cogzilla_rt::work::CancelProbe,
        tiles: &[Option<Arc<DecodedTile>>],
        spec: StitchTileSpec<f64>,
    ) -> Result<Vec<f64>, cogzilla_rt::WorkError> {
        probe.check()?;
        let mut pixels = vec![f64::NAN; self.n_px];
        self.stitch_tiles_into_f64(probe, tiles, spec, &mut pixels)?;
        Ok(pixels)
    }
}

pub(crate) fn scale_offset(cog: &OpenedCog, b0: usize, unscale: bool) -> Option<(f32, f32)> {
    unscale.then(|| {
        (
            cog.index.scales.get(b0).copied().unwrap_or(1.0),
            cog.index.offsets.get(b0).copied().unwrap_or(0.0),
        )
    })
}

pub(crate) fn scale_offset_f64(cog: &OpenedCog, b0: usize, unscale: bool) -> Option<(f64, f64)> {
    unscale.then(|| (cog.index.band_scale_f64(b0), cog.index.band_offset_f64(b0)))
}

pub(crate) fn band_description(cog: &OpenedCog, b1: u16) -> String {
    cog.index
        .band_descriptions
        .get((b1 - 1) as usize)
        .filter(|s| !s.is_empty())
        .cloned()
        .unwrap_or_else(|| format!("b{b1}"))
}

pub(crate) use crate::cog_reader::select_default_bands;

pub(crate) fn needed_expr_bands(exprs: &[(String, crate::ExprProgram)]) -> Vec<u16> {
    let mut needed = Vec::new();
    for (_, prog) in exprs {
        for &b in &prog.used_bands {
            if !needed.contains(&b) {
                needed.push(b);
            }
        }
    }
    needed
}

/// Insert the `area` / `length` fields of an empty zone of `kind` (`area: 0.0` for polygons,
/// `area: null` plus `length: 0.0` for lines, `area: null` for points).
pub(crate) fn insert_empty_geom_fields(
    kind: GeomKind,
    o: &mut serde_json::Map<String, serde_json::Value>,
) {
    match kind {
        GeomKind::Polygon => {
            o.insert("area".into(), serde_json::json!(0.0));
        }
        GeomKind::Line => {
            o.insert("area".into(), serde_json::Value::Null);
            o.insert("length".into(), serde_json::json!(0.0));
        }
        GeomKind::Point => {
            o.insert("area".into(), serde_json::Value::Null);
        }
    }
}

/// Build one empty band-statistics JSON entry (`count = 0`, null summary fields,
/// plus geometry-specific `area`/`length` fields or `"area": null` when `geom_kind` is `None`).
pub(crate) fn empty_band_stats_json(
    desc: &str,
    geom_kind: Option<GeomKind>,
    opts: &StatsOptions,
) -> serde_json::Value {
    let mut empty = compute_f32_band_stats(&[], desc, opts);
    if let Some(o) = empty.as_object_mut() {
        match geom_kind {
            Some(kind) => insert_empty_geom_fields(kind, o),
            None => {
                o.insert("area".into(), serde_json::Value::Null);
            }
        }
    }
    empty
}

/// Build an empty single-band (`"b1"`) statistics JSON object with `"area": null`.
#[cfg(any(
    feature = "zarr",
    all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32"))
))]
pub(crate) fn empty_single_band_stats_json(desc: &str, opts: &StatsOptions) -> serde_json::Value {
    serde_json::json!({ "b1": empty_band_stats_json(desc, None, opts) })
}

pub(crate) fn empty_zonal_stats_json(
    entries: impl IntoIterator<Item = (String, String)>,
    geom_kind: GeomKind,
    opts: &StatsOptions,
) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    for (key, desc) in entries {
        out.insert(key, empty_band_stats_json(&desc, Some(geom_kind), opts));
    }
    serde_json::Value::Object(out)
}

pub(crate) fn stitch_parallel<T: Sync, R: Send>(
    items: &[T],
    n_px: usize,
    f: &(impl Fn(usize, &T) -> R + Sync),
) -> Vec<R> {
    #[cfg(not(target_arch = "wasm32"))]
    if items.len() > 1 && n_px >= 65_536 {
        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(items.len());
        let chunk_size = items.len().div_ceil(max_threads);
        return std::thread::scope(|s| {
            let handles: Vec<_> = items
                .chunks(chunk_size)
                .enumerate()
                .map(|(ci, chunk)| {
                    let base = ci * chunk_size;
                    s.spawn(move || {
                        chunk
                            .iter()
                            .enumerate()
                            .map(|(j, item)| f(base + j, item))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
    }
    #[cfg(target_arch = "wasm32")]
    let _ = n_px;
    items
        .iter()
        .enumerate()
        .map(|(i, item)| f(i, item))
        .collect()
}

fn indexed_stats_object(vals: Vec<serde_json::Value>) -> serde_json::Value {
    serde_json::Value::Object(
        vals.into_iter()
            .enumerate()
            .map(|(ei, val)| (format!("b{}", ei + 1), val))
            .collect(),
    )
}

/// Precomputed exact geometry coverage, ellipsoidal covered areas, and geodesic line lengths
/// for a native-grid zonal window.
pub(crate) struct ExactGeomContext {
    pub geom: ZonalGeom,
    pub win_w: usize,
    pub win_h: usize,
}

impl ExactGeomContext {
    pub(crate) fn build(
        proj: &ProjectedMask,
        crs: &CrsModel,
        _p2c: &Affine2D,
        gcp_poly: Option<&GcpPoly>,
    ) -> Result<Self, ZonalError> {
        let ground = match gcp_poly {
            Some(poly) => GroundMapping::Gcp { crs, poly },
            None => GroundMapping::Crs(crs),
        };
        let geom = ZonalGeom::new(proj.clone(), ground, Coverage::DEFAULT_MAX_CELLS)?;
        let w = geom.window();
        Ok(Self {
            geom,
            win_w: w.width,
            win_h: w.height,
        })
    }

    /// Per-cell coverage over the window.
    #[inline]
    pub(crate) fn cov(&self) -> &[f64] {
        self.geom.coverage().as_slice()
    }

    pub(crate) fn stats_for_plane(
        &self,
        pixels: &[f32],
        desc: &str,
        opts: &StatsOptions,
    ) -> Result<serde_json::Value, ZonalError> {
        self.geom.stats_json(pixels, desc, opts)
    }

    pub(crate) fn stats_for_plane_f64(
        &self,
        pixels: &[f64],
        desc: &str,
        opts: &StatsOptions,
    ) -> Result<serde_json::Value, ZonalError> {
        self.geom.stats_json(pixels, desc, opts)
    }

    pub(crate) fn try_gpu_bands(
        &self,
        gpu: Option<&GpuBackend>,
        stats: &EngineStats,
        pairs: &[(&str, &[f32])],
        opts: &StatsOptions,
    ) -> Option<Vec<serde_json::Value>> {
        let area_model = self.geom.full_cell_areas()?;
        let vals = try_gpu_weighted_polygon_bands(
            gpu?,
            pairs,
            self.cov(),
            self.win_w,
            self.win_h,
            area_model,
            self.geom.total_area_px(),
            opts,
        )?;
        stats
            .gpu_dispatches
            .fetch_add(vals.len() as u64, std::sync::atomic::Ordering::Relaxed);
        Some(vals)
    }

    /// Evaluate compiled band expressions on `band_bufs` with GPU fast paths and CPU fallback.
    pub(crate) fn eval_expr_stats(
        &self,
        band_bufs: &[(u16, Vec<f32>)],
        exprs: &[(String, crate::ExprProgram)],
        opts: &StatsOptions,
        band_dtype: HistDtype,
        gpu: Option<&GpuBackend>,
        stats: &EngineStats,
    ) -> Result<serde_json::Value, ZonalError> {
        if let Some(area_model) = self.geom.full_cell_areas()
            && let Some(gpu) = gpu
            && let Some(vals) = try_gpu_weighted_polygon_exprs(
                gpu,
                band_bufs,
                exprs,
                &crate::gpu::GpuWeightedExprParams {
                    cov: self.cov(),
                    win_w: self.win_w,
                    win_h: self.win_h,
                    area_model,
                    total_poly_area_px: self.geom.total_area_px(),
                    opts,
                    band_dtype,
                },
            )
        {
            stats
                .gpu_dispatches
                .fetch_add(vals.len() as u64, std::sync::atomic::Ordering::Relaxed);
            return Ok(indexed_stats_object(vals));
        }

        let cov = self.cov();
        let mut expr_bufs: Vec<(&str, Vec<f32>)> = Vec::with_capacity(exprs.len());
        for (desc, prog) in exprs {
            let expr_px = eval_zonal_expr_plane(prog, band_bufs, cov);
            expr_bufs.push((desc.as_str(), expr_px));
        }

        let pairs: Vec<(&str, &[f32])> =
            expr_bufs.iter().map(|(d, b)| (*d, b.as_slice())).collect();
        if let Some(vals) = self.try_gpu_bands(gpu, stats, &pairs, opts) {
            return Ok(indexed_stats_object(vals));
        }

        let vals = expr_bufs
            .into_iter()
            .map(|(desc, expr_px)| {
                let expr_opts = StatsOptions {
                    hist_dtype: opts
                        .hist_dtype
                        .or(Some(HistDtype::for_expression(desc, band_dtype))),
                    ..opts.clone()
                };
                self.stats_for_plane(&expr_px, desc, &expr_opts)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(indexed_stats_object(vals))
    }
}

pub(crate) fn eval_zonal_expr_plane(
    prog: &crate::ExprProgram,
    band_bufs: &[(u16, Vec<f32>)],
    cov: &[f64],
) -> Vec<f32> {
    let mut expr_px = vec![f32::NAN; cov.len()];
    eval_zonal_expr_into(
        prog,
        |b1| {
            band_bufs
                .iter()
                .find(|(k, _)| *k == b1)
                .map(|(_, buf)| buf.as_slice())
        },
        Some(cov),
        &mut expr_px,
    );
    expr_px
}

pub(crate) fn eval_zonal_expr_into<'a>(
    prog: &crate::ExprProgram,
    band: impl Fn(u16) -> Option<&'a [f32]>,
    cov: Option<&[f64]>,
    expr_px: &mut [f32],
) {
    let slot_bufs: Vec<_> = prog.used_bands.iter().copied().map(band).collect();
    let allow_nan = prog.contains_where();
    let eval_chunk = |start: usize, dst: &mut [f32]| {
        let mut b_vals = vec![0.0_f32; slot_bufs.len()];
        for (j, out_v) in dst.iter_mut().enumerate() {
            let i = start + j;
            if cov.is_some_and(|c| c[i] <= COV_EPS) {
                continue;
            }
            let mut all_valid = true;
            for (slot, buf_opt) in slot_bufs.iter().enumerate() {
                let v = buf_opt.map_or(f32::NAN, |buf| buf[i]);
                if !v.is_finite() {
                    if allow_nan {
                        b_vals[slot] = f32::NAN;
                        continue;
                    }
                    all_valid = false;
                    break;
                }
                b_vals[slot] = v;
            }
            if all_valid {
                let r = prog.eval(&b_vals);
                if r.is_finite() {
                    *out_v = r;
                }
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if expr_px.len() >= 65_536 {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get().clamp(2, 8))
            .unwrap_or(4);
        let chunk = expr_px.len().div_ceil(threads);
        std::thread::scope(|s| {
            for (ci, dst) in expr_px.chunks_mut(chunk).enumerate() {
                let off = ci * chunk;
                s.spawn(move || eval_chunk(off, dst));
            }
        });
    } else {
        eval_chunk(0, expr_px);
    }
    #[cfg(target_arch = "wasm32")]
    eval_chunk(0, expr_px);
}

/// Pick the IFD an exact-statistics read should use and enforce the shared pixel/block/sample
/// admission caps in one place (#534).
pub(crate) fn admit_exact_window(
    ifds: &[IfdMeta],
    pm: &PolygonMask,
    crs: &CrsModel,
    max_size: u32,
    opts: &StatsOptions,
    caps: ExactWindowCaps,
    validate: impl Fn(usize) -> bool,
) -> Result<ExactWindowAdmission, TilerError> {
    if ifds.is_empty() || !validate(0) {
        return Ok(ExactWindowAdmission::FallbackToResampled);
    }
    let is_geo = crs.is_geographic();

    let mut ifd_idx = 0usize;
    let mut proj = project_mask_to_grid(pm, crs, &grid_desc(&ifds[0]), is_geo)?;
    if proj.window().is_none() {
        return Ok(ExactWindowAdmission::Empty);
    }
    if opts.max_size_explicit
        && let Some(limit) = crate::MaxSize::from_raw(max_size).as_limit()
        && proj_max_dim(&proj) > limit.get() as usize
    {
        for (i, ov) in ifds.iter().enumerate().skip(1) {
            if !validate(i) {
                break;
            }
            proj = project_mask_to_grid(pm, crs, &grid_desc(ov), is_geo)?;
            ifd_idx = i;
            if proj_max_dim(&proj) <= max_size as usize {
                break;
            }
        }
        if proj_max_dim(&proj) > max_size as usize {
            return Ok(ExactWindowAdmission::FallbackToResampled);
        }
        if proj.window().is_none() {
            return Ok(ExactWindowAdmission::Empty);
        }
    }

    let win = TileWindow::from_proj(&ifds[ifd_idx], &proj);
    if win.n_px > MAX_EXACT_WINDOW_PX {
        let win_h = proj_window(&proj).height;
        return Err(TilerError::BadRequest(format!(
            "polygon window ({}x{win_h} = {} px) exceeds maximum exact statistics window ({MAX_EXACT_WINDOW_PX} px); pass max_size to downsample",
            win.win_w, win.n_px
        )));
    }
    if let Some(mult) = caps.block_multiplier {
        let total_blocks = mult.saturating_mul(win.blocks_x.saturating_mul(win.blocks_y));
        if total_blocks > MAX_EXACT_BLOCKS {
            return Err(TilerError::BadRequest(format!(
                "polygon window requires {total_blocks} blocks (max {MAX_EXACT_BLOCKS}); pass max_size to downsample"
            )));
        }
    }
    if let Some(bands) = caps.retained_bands {
        let total_samples = win.n_px.saturating_mul(bands);
        if total_samples > MAX_EXACT_TOTAL_SAMPLES {
            return Err(TilerError::BadRequest(format!(
                "polygon window requires {total_samples} band-samples across {bands} bands (max {MAX_EXACT_TOTAL_SAMPLES}); pass bidx or max_size to narrow"
            )));
        }
    }

    Ok(ExactWindowAdmission::Admitted(ifd_idx, Box::new(proj)))
}

#[allow(clippy::too_many_arguments)]
pub async fn compute_native_exact_polygon_stats<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &Arc<OpenedCog>,
    crs: &CrsModel,
    pm: &PolygonMask,
    max_size: u32,
    unscale: bool,
    nodata_override: Option<f64>,
    opts: &StatsOptions,
) -> Result<Option<serde_json::Value>, TilerError> {
    let full = cog.index.full_res();
    let sel_bands: Vec<u16> = if let Some(ref exprs) = opts.expressions {
        let mut needed = needed_expr_bands(&crate::ExprProgram::wrap_all(exprs));
        needed.sort_unstable();
        needed
    } else {
        select_default_bands(full, opts.bidx.as_deref())
    };

    let geom_kind = geom_kind_for_mask(pm);
    let stream_chunky =
        matches!(full.planar_config, PlanarConfig::Chunky) && opts.expressions.is_none();
    let block_mult = match full.planar_config {
        PlanarConfig::Chunky => 1,
        PlanarConfig::Planar => sel_bands.len(),
    };
    let (ifd_idx, proj) = match admit_exact_window(
        &cog.index.ifds,
        pm,
        crs,
        max_size,
        opts,
        ExactWindowCaps {
            block_multiplier: Some(block_mult),
            retained_bands: (!stream_chunky).then_some(sel_bands.len()),
        },
        |i| i == 0,
    )? {
        ExactWindowAdmission::Empty => {
            let entries: Vec<(String, String)> = if let Some(ref exprs) = opts.expressions {
                exprs
                    .iter()
                    .enumerate()
                    .map(|(i, (d, _))| (format!("b{}", i + 1), d.clone()))
                    .collect()
            } else {
                sel_bands
                    .iter()
                    .map(|&b1| (format!("b{b1}"), band_description(cog, b1)))
                    .collect()
            };
            return Ok(Some(empty_zonal_stats_json(entries, geom_kind, opts)));
        }
        ExactWindowAdmission::FallbackToResampled => return Ok(None),
        ExactWindowAdmission::Admitted(idx, proj) => (idx, *proj),
    };

    let ifd = &cog.index.ifds[ifd_idx];
    let win = TileWindow::from_proj(ifd, &proj);
    for &b1 in &sel_bands {
        if b1 == 0 || b1 > ifd.samples_per_pixel {
            return Err(TilerError::band_out_of_range(
                usize::from(b1),
                usize::from(ifd.samples_per_pixel),
            ));
        }
    }

    // A scale/offset that f32 cannot hold keeps the band on the f64 planes, as for f64 samples.
    let unscale_needs_f64 = unscale
        && sel_bands
            .iter()
            .any(|&b1| crate::statistics::band_unscale_needs_f64(cog, usize::from(b1 - 1)));
    // Reserve peak working memory (pinned decoded source tiles + retained stitched planes +
    // exact coverage & CPU reducer scratch) BEFORE issuing bulk COG tile fetches (#1755, #1759).
    let work_lease = acquire_lease_checked(
        &engine.working_mem,
        cogzilla_rt::WorkingMemorySite::NativeZonal,
        estimate_native_zonal_working_bytes(
            ifd,
            &win,
            block_mult,
            sel_bands.len(),
            stream_chunky,
            (opts.expressions.is_none() && ifd.sample_type.needs_f64()) || unscale_needs_f64,
            opts.area_weighted,
        ),
    )?;

    let (all_tiles, is_planar) = win
        .fetch_cog_tiles(engine, cog, ifd_idx, &sel_bands)
        .await?;
    let has_f64_band = all_tiles.iter().flatten().any(|t| {
        t.bands.iter().any(|b| {
            matches!(
                b.data,
                cogzilla_codec::BandData::F64(_)
                    | cogzilla_codec::BandData::I64 { .. }
                    | cogzilla_codec::BandData::U64 { .. }
                    | cogzilla_codec::BandData::ComplexF64 { .. }
            )
        })
    });
    let use_f64 = opts.expressions.is_none()
        && (ifd.sample_type.needs_f64() || has_f64_band || unscale_needs_f64);
    let eff_nodata_f64 = nodata_override
        .or(cog.index.nodata_f64)
        .or_else(|| cog.index.nodata.map(f64::from));
    let eff_nodata = nodata_override.or_else(|| {
        if let Some(nd64) = cog.index.nodata_f64
            && !nd64.is_nan()
            && f64::from(nd64 as f32) != nd64
        {
            None
        } else {
            cog.index
                .nodata_f64
                .or_else(|| cog.index.nodata.map(f64::from))
        }
    });

    let crs_owned = crs.clone();
    let p2c = ifd.pixel_to_crs;
    let mut opts_owned = opts.clone();
    let band_dtype =
        crate::statistics::band_hist_dtype(ifd.sample_type, unscale, use_f64 && unscale_needs_f64);
    if opts_owned.expressions.is_none() {
        opts_owned.hist_dtype.get_or_insert(band_dtype);
    }
    let band_descs: Vec<String> = sel_bands
        .iter()
        .map(|&b1| band_description(cog, b1))
        .collect();
    let band_scale_offs: Vec<Option<(f32, f32)>> = if !use_f64 {
        sel_bands
            .iter()
            .map(|&b1| scale_offset(cog, (b1 - 1) as usize, unscale))
            .collect()
    } else {
        Vec::new()
    };
    // Expressions stay on f32 planes; a band whose scale/offset f32 cannot hold is unscaled
    // in f64 there and then narrowed, as `/statistics` expressions do.
    let band_scale_offs_f64: Vec<Option<(f64, f64)>> = if use_f64 || unscale_needs_f64 {
        sel_bands
            .iter()
            .map(|&b1| scale_offset_f64(cog, (b1 - 1) as usize, unscale))
            .collect()
    } else {
        Vec::new()
    };
    let stitched_working_bytes = win
        .n_px
        .saturating_mul(sel_bands.len().max(1))
        .saturating_mul(if use_f64 { 8 } else { 4 });
    let gpu_opt = engine.gpu.cloned();
    let gpu_stats_counter = Arc::clone(&engine.stats);
    let gcp_poly = ifd.gcp_poly.clone();
    let admitted_tiles = Admitted::with_lease(all_tiles, work_lease);
    let compute_cpu =
        move |probe: &cogzilla_rt::work::CancelProbe| -> Result<serde_json::Value, TilerError> {
            let (all_tiles, _work_lease) = admitted_tiles.into_parts();
            // Stitch retained planes INSIDE the heavy CPU permit so concurrent requests cannot
            // allocate hundreds of MiB of f32/f64 planes while waiting for `heavy_cpu_sem` (#1690).
            let mut streamed_chunky_tiles = None;
            let mut band_bufs_f64: Vec<(u16, Vec<f64>)> = Vec::new();
            let band_bufs: Vec<(u16, Vec<f32>)> = if stream_chunky && !is_planar {
                streamed_chunky_tiles = Some(all_tiles);
                Vec::new()
            } else if use_f64 {
                let per_band = win.blocks_x * win.blocks_y;
                band_bufs_f64 = stitch_parallel(&sel_bands, win.n_px, &|bi, &b1| {
                    let b0 = (b1 - 1) as usize;
                    let (slice, band_in_tile) = if is_planar {
                        (&all_tiles[bi * per_band..(bi + 1) * per_band], 0)
                    } else {
                        (&all_tiles[..], b0)
                    };
                    Ok::<_, cogzilla_rt::WorkError>((
                        b1,
                        win.stitch_tiles_f64(
                            probe,
                            slice,
                            StitchTileSpec {
                                band_in_tile,
                                tile_w: win.tw,
                                tile_h: win.th,
                                eff_nodata: eff_nodata_f64,
                                scale_off: band_scale_offs_f64[bi],
                            },
                        )?,
                    ))
                })
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
                drop(all_tiles);
                Vec::new()
            } else {
                let per_band = win.blocks_x * win.blocks_y;
                let bufs = stitch_parallel(&sel_bands, win.n_px, &|bi, &b1| {
                    let b0 = (b1 - 1) as usize;
                    let (slice, band_in_tile) = if is_planar {
                        (&all_tiles[bi * per_band..(bi + 1) * per_band], 0)
                    } else {
                        (&all_tiles[..], b0)
                    };
                    if let Some(&Some((sc, off))) = band_scale_offs_f64.get(bi)
                        && crate::statistics::scale_offset_needs_f64(sc, off)
                    {
                        let px = win.stitch_tiles_f64(
                            probe,
                            slice,
                            StitchTileSpec {
                                band_in_tile,
                                tile_w: win.tw,
                                tile_h: win.th,
                                eff_nodata: eff_nodata_f64,
                                scale_off: Some((sc, off)),
                            },
                        )?;
                        return Ok((b1, px.into_iter().map(|v| v as f32).collect()));
                    }
                    Ok::<_, cogzilla_rt::WorkError>((
                        b1,
                        win.stitch_tiles(
                            probe,
                            slice,
                            StitchTileSpec {
                                band_in_tile,
                                tile_w: win.tw,
                                tile_h: win.th,
                                eff_nodata,
                                scale_off: band_scale_offs[bi],
                            },
                        )?,
                    ))
                })
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
                drop(all_tiles);
                bufs
            };
            probe.check()?;
            let geom = ExactGeomContext::build(&proj, &crs_owned, &p2c, gcp_poly.as_deref())
                .map_err(|e| TilerError::BadRequest(e.to_string()))?;
            if let Some(ref exprs) = opts_owned.expressions {
                return Ok(geom.eval_expr_stats(
                    &band_bufs,
                    &crate::ExprProgram::wrap_all(exprs),
                    &opts_owned,
                    band_dtype,
                    gpu_opt.as_deref(),
                    &gpu_stats_counter,
                )?);
            }
            let mut out = serde_json::Map::new();
            if let Some(ref tiles) = streamed_chunky_tiles {
                if use_f64 {
                    let mut pixels = vec![f64::NAN; win.n_px];
                    for (bi_sel, (&b1, desc)) in sel_bands.iter().zip(band_descs.iter()).enumerate()
                    {
                        if bi_sel > 0 {
                            pixels.fill(f64::NAN);
                        }
                        win.stitch_tiles_into_f64(
                            probe,
                            tiles,
                            StitchTileSpec {
                                band_in_tile: (b1 - 1) as usize,
                                tile_w: win.tw,
                                tile_h: win.th,
                                eff_nodata: eff_nodata_f64,
                                scale_off: band_scale_offs_f64[bi_sel],
                            },
                            &mut pixels,
                        )?;
                        probe.check()?;
                        out.insert(
                            format!("b{b1}"),
                            geom.stats_for_plane_f64(&pixels, desc, &opts_owned)?,
                        );
                    }
                } else {
                    let mut pixels = vec![f32::NAN; win.n_px];
                    for (bi_sel, (&b1, desc)) in sel_bands.iter().zip(band_descs.iter()).enumerate()
                    {
                        if bi_sel > 0 {
                            pixels.fill(f32::NAN);
                        }
                        win.stitch_tiles_into(
                            probe,
                            tiles,
                            StitchTileSpec {
                                band_in_tile: (b1 - 1) as usize,
                                tile_w: win.tw,
                                tile_h: win.th,
                                eff_nodata,
                                scale_off: band_scale_offs[bi_sel],
                            },
                            &mut pixels,
                        )?;
                        probe.check()?;
                        out.insert(
                            format!("b{b1}"),
                            geom.stats_for_plane(&pixels, desc, &opts_owned)?,
                        );
                    }
                }
            } else if use_f64 {
                for ((b1, pixels), desc) in band_bufs_f64.iter().zip(band_descs.iter()) {
                    probe.check()?;
                    out.insert(
                        format!("b{b1}"),
                        geom.stats_for_plane_f64(pixels, desc, &opts_owned)?,
                    );
                }
            } else {
                let pairs: Vec<(&str, &[f32])> = band_bufs
                    .iter()
                    .zip(band_descs.iter())
                    .map(|((_, px), d)| (d.as_str(), px.as_slice()))
                    .collect();
                if let Some(vals) =
                    geom.try_gpu_bands(gpu_opt.as_deref(), &gpu_stats_counter, &pairs, &opts_owned)
                {
                    for ((b1, _), val) in band_bufs.iter().zip(vals) {
                        out.insert(format!("b{b1}"), val);
                    }
                    return Ok(serde_json::Value::Object(out));
                }
                for ((b1, pixels), desc) in band_bufs.iter().zip(band_descs.iter()) {
                    probe.check()?;
                    out.insert(
                        format!("b{b1}"),
                        geom.stats_for_plane(pixels, desc, &opts_owned)?,
                    );
                }
            }
            Ok(serde_json::Value::Object(out))
        };

    let res = if win.n_px >= 65_536 || stitched_working_bytes >= 256 * 1024 {
        engine.run_heavy_cpu_owned(compute_cpu).await
    } else {
        compute_cpu(&crate::work::current_cancel_probe())
    };
    res.map(Some)
}

/// Estimate peak working bytes for native exact zonal statistics:
/// pinned decoded source tiles + retained stitched planes + exact coverage / CPU reducer (#1755, #1759).
fn estimate_native_zonal_working_bytes(
    ifd: &IfdMeta,
    win: &TileWindow,
    block_mult: usize,
    sel_band_count: usize,
    stream_chunky: bool,
    f64_planes: bool,
    area_weighted: bool,
) -> Option<u64> {
    let is_planar_est = matches!(ifd.planar_config, PlanarConfig::Planar);
    let n_fetch_blocks = win
        .blocks_x
        .checked_mul(win.blocks_y)?
        .checked_mul(block_mult)?;
    let pinned_tiles_bytes = ifd_decoded_blocks_bytes(ifd, n_fetch_blocks)?;
    let retained_planes_est = if stream_chunky && !is_planar_est {
        1
    } else {
        sel_band_count.max(1)
    };
    let stitched_est_bytes = cogzilla_rt::checked_working_bytes(&[
        win.n_px,
        retained_planes_est,
        if f64_planes { 8 } else { 4 },
    ])?;
    let eval_bytes =
        exact_zonal_eval_bytes(win.win_w, win.r1.saturating_sub(win.r0), area_weighted)?;
    pinned_tiles_bytes
        .checked_add(stitched_est_bytes)?
        .checked_add(eval_bytes)
}

#[cfg(test)]
mod tests;
