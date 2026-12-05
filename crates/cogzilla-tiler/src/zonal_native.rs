//! Exact analytical coverage-weighted & area-weighted polygon zonal statistics
//! directly on a COG native pixel grid (zero resampling).

use std::sync::Arc;

use cogzilla_codec::DecodedTile;
use cogzilla_io::OpenedCog;
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_tiff::{GcpPoly, IfdMeta, PlanarConfig};
use cogzilla_zonal::{
    COV_EPS, HistDtype, PixelAreaModel, PolygonMask, PreparedZonalGeom, ProjectedMaskWindow,
    StatsOptions, WeightedStatsParams, ZonalError, ZonalGeomKind, compute_f32_band_stats,
    compute_typed_weighted_band_stats, compute_typed_weighted_f64_band_stats, geom_kind_for_mask,
    insert_empty_geom_fields, polygon_union_area_px, project_mask_to_ifd, rasterize_exact_coverage,
    rasterize_line_geodesic_lengths_m, rasterize_line_geodesic_lengths_m_with,
};

use crate::block_store::CogBlockStore;
use crate::cog::{EngineStats, TilerContext};
use crate::error::TilerError;
use crate::gpu::{GpuBackend, try_gpu_weighted_polygon_bands, try_gpu_weighted_polygon_exprs};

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
    Admitted(usize, Box<ProjectedMaskWindow>),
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
    pub(crate) fn from_proj(ifd: &IfdMeta, proj: &ProjectedMaskWindow) -> Self {
        let (win_w, win_h) = (proj.c1 - proj.c0, proj.r1 - proj.r0);
        let (tw, th) = (ifd.tile_width as usize, ifd.tile_height as usize);
        let (tx0, tx1) = (proj.c0 / tw, (proj.c1 - 1) / tw);
        let (ty0, ty1) = (proj.r0 / th, (proj.r1 - 1) / th);
        Self {
            c0: proj.c0,
            c1: proj.c1,
            r0: proj.r0,
            r1: proj.r1,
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
pub(crate) struct StitchTileSpec {
    pub(crate) band_in_tile: usize,
    pub(crate) tile_w: usize,
    pub(crate) tile_h: usize,
    pub(crate) eff_nodata: Option<f64>,
    pub(crate) scale_off: Option<(f32, f32)>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StitchTileSpecF64 {
    pub(crate) band_in_tile: usize,
    pub(crate) tile_w: usize,
    pub(crate) tile_h: usize,
    pub(crate) eff_nodata: Option<f64>,
    pub(crate) scale_off: Option<(f64, f64)>,
}

impl TileWindow {
    pub(crate) fn stitch_tiles_into(
        &self,
        tiles: &[Option<Arc<DecodedTile>>],
        spec: StitchTileSpec,
        dst: &mut [f32],
    ) {
        let StitchTileSpec {
            band_in_tile,
            tile_w,
            tile_h,
            eff_nodata,
            scale_off,
        } = spec;
        for (bi, tile_opt) in tiles.iter().enumerate() {
            let Some(band) = tile_opt.as_ref().and_then(|t| t.bands.get(band_in_tile)) else {
                continue;
            };
            let tile_x0 = (self.tx0 + bi % self.blocks_x) * tile_w;
            let tile_y0 = (self.ty0 + bi / self.blocks_x) * tile_h;
            let (rx0, rx1) = (self.c0.max(tile_x0), self.c1.min(tile_x0 + tile_w));
            let (ry0, ry1) = (self.r0.max(tile_y0), self.r1.min(tile_y0 + tile_h));
            cogzilla_kernel::copy_band_data_rect_to_f32(
                &band.data, tile_w, rx0 - tile_x0, ry0 - tile_y0,
                rx1.saturating_sub(rx0), ry1.saturating_sub(ry0),
                dst, self.win_w, rx0 - self.c0, ry0 - self.r0,
                eff_nodata, scale_off, true,
            );
        }
    }

    pub(crate) fn stitch_tiles(
        &self,
        tiles: &[Option<Arc<DecodedTile>>],
        band_in_tile: usize,
        tile_w: usize,
        tile_h: usize,
        eff_nodata: Option<f64>,
        scale_off: Option<(f32, f32)>,
    ) -> Vec<f32> {
        let mut pixels = vec![f32::NAN; self.n_px];
        self.stitch_tiles_into(
            tiles,
            StitchTileSpec { band_in_tile, tile_w, tile_h, eff_nodata, scale_off },
            &mut pixels,
        );
        pixels
    }

    pub(crate) fn stitch_tiles_into_f64(
        &self,
        tiles: &[Option<Arc<DecodedTile>>],
        spec: StitchTileSpecF64,
        dst: &mut [f64],
    ) {
        let StitchTileSpecF64 {
            band_in_tile,
            tile_w,
            tile_h,
            eff_nodata,
            scale_off,
        } = spec;
        for (bi, tile_opt) in tiles.iter().enumerate() {
            let Some(band) = tile_opt.as_ref().and_then(|t| t.bands.get(band_in_tile)) else {
                continue;
            };
            let tile_x0 = (self.tx0 + bi % self.blocks_x) * tile_w;
            let tile_y0 = (self.ty0 + bi / self.blocks_x) * tile_h;
            let (rx0, rx1) = (self.c0.max(tile_x0), self.c1.min(tile_x0 + tile_w));
            let (ry0, ry1) = (self.r0.max(tile_y0), self.r1.min(tile_y0 + tile_h));
            cogzilla_kernel::copy_band_data_rect_to_f64(
                &band.data, tile_w, rx0 - tile_x0, ry0 - tile_y0,
                rx1.saturating_sub(rx0), ry1.saturating_sub(ry0),
                dst, self.win_w, rx0 - self.c0, ry0 - self.r0,
                eff_nodata, scale_off, true,
            );
        }
    }

    pub(crate) fn stitch_tiles_f64(
        &self,
        tiles: &[Option<Arc<DecodedTile>>],
        band_in_tile: usize,
        tile_w: usize,
        tile_h: usize,
        eff_nodata: Option<f64>,
        scale_off: Option<(f64, f64)>,
    ) -> Vec<f64> {
        let mut pixels = vec![f64::NAN; self.n_px];
        self.stitch_tiles_into_f64(
            tiles,
            StitchTileSpecF64 { band_in_tile, tile_w, tile_h, eff_nodata, scale_off },
            &mut pixels,
        );
        pixels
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

pub(crate) fn select_default_bands(ifd: &IfdMeta, bidx: Option<&[u16]>) -> Vec<u16> {
    match bidx {
        Some(b) if !b.is_empty() => b.to_vec(),
        _ => {
            let alpha_idx = cogzilla_codec::alpha_channel_index(
                ifd.samples_per_pixel as usize,
                &ifd.extra_samples,
            );
            (1..=ifd.samples_per_pixel)
                .filter(|&b| Some((b - 1) as usize) != alpha_idx)
                .collect()
        }
    }
}

pub(crate) fn needed_expr_bands(exprs: &[(String, cogzilla_kernel::ExprProgram)]) -> Vec<u16> {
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

/// Build one empty band-statistics JSON entry (`count = 0`, null summary fields,
/// plus geometry-specific `area`/`length` fields or `"area": null` when `geom_kind` is `None`).
pub(crate) fn empty_band_stats_json(
    desc: &str,
    geom_kind: Option<ZonalGeomKind>,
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
pub(crate) fn empty_single_band_stats_json(
    desc: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    serde_json::json!({ "b1": empty_band_stats_json(desc, None, opts) })
}

pub(crate) fn empty_zonal_stats_json(
    entries: impl IntoIterator<Item = (String, String)>,
    geom_kind: ZonalGeomKind,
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
    items.iter().enumerate().map(|(i, item)| f(i, item)).collect()
}

fn indexed_stats_object(vals: Vec<serde_json::Value>) -> serde_json::Value {
    serde_json::Value::Object(
        vals.into_iter()
            .enumerate()
            .map(|(ei, val)| (format!("b{}", ei + 1), val))
            .collect(),
    )
}

/// Precomputed exact geometry coverage, ellipsoidal pixel area model, and geodesic line lengths
/// for a native-grid zonal window.
pub(crate) struct ExactGeomContext {
    pub geom: PreparedZonalGeom,
    pub cov: Vec<f64>,
    pub win_w: usize,
    pub win_h: usize,
    pub n_px: usize,
}

impl ExactGeomContext {
    pub(crate) fn build(
        proj: &ProjectedMaskWindow,
        crs: &CrsModel,
        p2c: &Affine2D,
        gcp_poly: Option<&GcpPoly>,
    ) -> Result<Self, ZonalError> {
        let (win_w, win_h) = (proj.c1 - proj.c0, proj.r1 - proj.r0);
        let cov = rasterize_exact_coverage(
            &proj.polys_px, &proj.lines_px, &proj.pts_px, proj.c0, proj.r0, win_w, win_h,
        );
        let geom = if !proj.polys_px.is_empty() {
            let polygons_only = proj.lines_px.is_empty()
                && proj.pts_px.is_empty()
                && proj.planar.coverage_matches();
            let total_area_px = Some(polygon_union_area_px(
                &proj.planar.polys_px,
                proj.poly_area_px,
                proj.planar.lon_period_px,
                polygons_only.then_some(&cov[..]),
                proj.c0,
                proj.r0,
                win_w,
                win_h,
            ));
            let area_model = PixelAreaModel::build(crs, p2c, proj.c0, proj.r0, win_w, win_h);
            PreparedZonalGeom::Polygon {
                area_model,
                total_area_px,
            }
        } else if !proj.lines_px.is_empty() {
            let line_len_m = if let Some(poly) = gcp_poly {
                rasterize_line_geodesic_lengths_m_with(
                    &proj.lines_px,
                    proj.c0,
                    proj.r0,
                    win_w,
                    win_h,
                    |px, py| {
                        let (sx, sy) = poly.pixel_to_crs(px, py);
                        if !(sx.is_finite() && sy.is_finite()) {
                            return (f64::NAN, f64::NAN);
                        }
                        crs.to_lonlat_deg(sx, sy)
                    },
                )?
            } else {
                rasterize_line_geodesic_lengths_m(
                    &proj.lines_px,
                    crs,
                    p2c,
                    proj.c0,
                    proj.r0,
                    win_w,
                    win_h,
                )?
            };
            PreparedZonalGeom::Line { line_len_m }
        } else {
            PreparedZonalGeom::Point
        };
        Ok(Self {
            geom,
            cov,
            win_w,
            win_h,
            n_px: win_w.saturating_mul(win_h),
        })
    }

    fn weighted_params<'a>(&'a self, desc: &'a str, opts: &'a StatsOptions) -> WeightedStatsParams<'a> {
        WeightedStatsParams {
            cov: &self.cov,
            win_w: self.win_w,
            win_h: self.win_h,
            geom: self.geom.as_weighted_geom(),
            area_weighted: opts.area_weighted,
            description: desc,
            opts,
        }
    }

    pub(crate) fn stats_for_plane(&self, pixels: &[f32], desc: &str, opts: &StatsOptions) -> serde_json::Value {
        compute_typed_weighted_band_stats(pixels, &self.weighted_params(desc, opts))
    }

    pub(crate) fn stats_for_plane_f64(&self, pixels: &[f64], desc: &str, opts: &StatsOptions) -> serde_json::Value {
        compute_typed_weighted_f64_band_stats(pixels, &self.weighted_params(desc, opts))
    }

    pub(crate) fn try_gpu_bands(
        &self,
        gpu: Option<&GpuBackend>,
        stats: &EngineStats,
        pairs: &[(&str, &[f32])],
        opts: &StatsOptions,
    ) -> Option<Vec<serde_json::Value>> {
        let PreparedZonalGeom::Polygon {
            area_model,
            total_area_px,
        } = &self.geom
        else {
            return None;
        };
        let vals = try_gpu_weighted_polygon_bands(
            gpu?, pairs, &self.cov, self.win_w, self.win_h, area_model,
            *total_area_px, opts,
        )?;
        stats.gpu_dispatches.fetch_add(vals.len() as u64, std::sync::atomic::Ordering::Relaxed);
        Some(vals)
    }

    /// Evaluate compiled band expressions on `band_bufs` with GPU fast paths and CPU fallback.
    pub(crate) fn eval_expr_stats(
        &self,
        band_bufs: &[(u16, Vec<f32>)],
        exprs: &[(String, cogzilla_kernel::ExprProgram)],
        opts: &StatsOptions,
        band_dtype: HistDtype,
        gpu: Option<&GpuBackend>,
        stats: &EngineStats,
    ) -> serde_json::Value {
        if let PreparedZonalGeom::Polygon {
            area_model,
            total_area_px,
        } = &self.geom
            && let Some(gpu) = gpu
            && let Some(vals) = try_gpu_weighted_polygon_exprs(
                gpu,
                band_bufs,
                exprs,
                &crate::gpu::GpuWeightedExprParams {
                    cov: &self.cov,
                    win_w: self.win_w,
                    win_h: self.win_h,
                    area_model,
                    total_poly_area_px: *total_area_px,
                    opts,
                    band_dtype,
                },
            )
        {
            stats.gpu_dispatches.fetch_add(vals.len() as u64, std::sync::atomic::Ordering::Relaxed);
            return indexed_stats_object(vals);
        }

        let mut expr_bufs: Vec<(&str, Vec<f32>)> = Vec::with_capacity(exprs.len());
        for (desc, prog) in exprs {
            let mut expr_px = vec![f32::NAN; self.n_px];
            let slot_bufs: Vec<Option<&[f32]>> = prog
                .used_bands
                .iter()
                .map(|&b1| band_bufs.iter().find(|(k, _)| *k == b1).map(|(_, buf)| buf.as_slice()))
                .collect();
            let allow_nan = prog.contains_where();
            let eval_chunk = |start: usize, dst: &mut [f32]| {
                let mut b_vals = vec![0.0_f32; slot_bufs.len()];
                for (j, out_v) in dst.iter_mut().enumerate() {
                    let i = start + j;
                    if self.cov[i] <= COV_EPS {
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
            if self.n_px >= 65_536 {
                let threads = std::thread::available_parallelism()
                    .map(|p| p.get().clamp(2, 8))
                    .unwrap_or(4);
                let chunk = self.n_px.div_ceil(threads);
                std::thread::scope(|s| {
                    for (ci, dst) in expr_px.chunks_mut(chunk).enumerate() {
                        let off = ci * chunk;
                        s.spawn(move || eval_chunk(off, dst));
                    }
                });
            } else {
                eval_chunk(0, &mut expr_px);
            }
            #[cfg(target_arch = "wasm32")]
            eval_chunk(0, &mut expr_px);
            expr_bufs.push((desc.as_str(), expr_px));
        }

        let pairs: Vec<(&str, &[f32])> = expr_bufs.iter().map(|(d, b)| (*d, b.as_slice())).collect();
        if let Some(vals) = self.try_gpu_bands(gpu, stats, &pairs, opts) {
            return indexed_stats_object(vals);
        }

        let vals = expr_bufs
            .into_iter()
            .map(|(desc, expr_px)| {
                let expr_opts = StatsOptions {
                    hist_dtype: opts.hist_dtype.or(Some(HistDtype::for_expression(desc, band_dtype))),
                    ..opts.clone()
                };
                self.stats_for_plane(&expr_px, desc, &expr_opts)
            })
            .collect();
        indexed_stats_object(vals)
    }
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
    let densify_lonlat = !is_geo && !pm.coord_crs_projected;
    let total_verts = pm.vertex_count();

    let mut ifd_idx = 0usize;
    let mut proj = project_mask_to_ifd(pm, crs, &ifds[0], is_geo, densify_lonlat, total_verts)?;
    if proj.is_empty() {
        return Ok(ExactWindowAdmission::Empty);
    }
    if opts.max_size_explicit && max_size > 0 && proj.max_dim() > max_size as usize {
        for (i, ov) in ifds.iter().enumerate().skip(1) {
            if !validate(i) {
                break;
            }
            proj = project_mask_to_ifd(pm, crs, ov, is_geo, densify_lonlat, total_verts)?;
            ifd_idx = i;
            if proj.max_dim() <= max_size as usize {
                break;
            }
        }
        if proj.max_dim() > max_size as usize {
            return Ok(ExactWindowAdmission::FallbackToResampled);
        }
        if proj.is_empty() {
            return Ok(ExactWindowAdmission::Empty);
        }
    }

    let win = TileWindow::from_proj(&ifds[ifd_idx], &proj);
    if win.n_px > MAX_EXACT_WINDOW_PX {
        let win_h = proj.r1 - proj.r0;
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
#[cfg_attr(not(feature = "server-compat"), allow(unreachable_pub))]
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
        let mut needed = needed_expr_bands(exprs);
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
        &cog.index.ifds, pm, crs, max_size, opts,
        ExactWindowCaps {
            block_multiplier: Some(block_mult),
            retained_bands: (!stream_chunky).then_some(sel_bands.len()),
        },
        |i| i == 0,
    )? {
        ExactWindowAdmission::Empty => {
            let entries: Vec<(String, String)> = if let Some(ref exprs) = opts.expressions {
                exprs.iter().enumerate().map(|(i, (d, _))| (format!("b{}", i + 1), d.clone())).collect()
            } else {
                sel_bands.iter().map(|&b1| (format!("b{b1}"), band_description(cog, b1))).collect()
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
    // polygon coverage mask) BEFORE issuing bulk COG tile fetches (#1755, #1759).
    let total_est_bytes = estimate_native_zonal_working_bytes(
        ifd,
        &win,
        block_mult,
        sel_bands.len(),
        stream_chunky,
        (opts.expressions.is_none() && ifd.sample_type.needs_f64()) || unscale_needs_f64,
    )
    .ok_or_else(|| {
        TilerError::Work(engine.working_mem.reject_too_large_at(
            cogzilla_raster::WorkingMemorySite::NativeZonal,
            u64::MAX,
        ))
    })?;
    let work_lease = if total_est_bytes > crate::context::WORKING_MEM_RESERVE_THRESHOLD {
        engine.working_mem.try_acquire_at(
            cogzilla_raster::WorkingMemorySite::NativeZonal,
            total_est_bytes,
        )?
    } else {
        cogzilla_raster::WorkingMemoryLease::inert()
    };

    let (all_tiles, is_planar) = win.fetch_cog_tiles(engine, cog, ifd_idx, &sel_bands).await?;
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
    let use_f64 =
        opts.expressions.is_none() && (ifd.sample_type.needs_f64() || has_f64_band || unscale_needs_f64);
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
            cog.index.nodata_f64.or_else(|| cog.index.nodata.map(f64::from))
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
    let band_descs: Vec<String> = sel_bands.iter().map(|&b1| band_description(cog, b1)).collect();
    let band_scale_offs: Vec<Option<(f32, f32)>> = if !use_f64 {
        sel_bands.iter().map(|&b1| scale_offset(cog, (b1 - 1) as usize, unscale)).collect()
    } else {
        Vec::new()
    };
    // Expressions stay on f32 planes; a band whose scale/offset f32 cannot hold is unscaled
    // in f64 there and then narrowed, as `/statistics` expressions do.
    let band_scale_offs_f64: Vec<Option<(f64, f64)>> = if use_f64 || unscale_needs_f64 {
        sel_bands.iter().map(|&b1| scale_offset_f64(cog, (b1 - 1) as usize, unscale)).collect()
    } else {
        Vec::new()
    };
    let stitched_working_bytes = win
        .n_px
        .saturating_mul(sel_bands.len().max(1))
        .saturating_mul(if use_f64 { 8 } else { 4 });
    let gpu_opt = engine.gpu.as_ref().map(Arc::clone);
    let gpu_stats_counter = Arc::clone(&engine.stats);
    let gcp_poly = ifd.gcp_poly.clone();
    let compute_cpu = move || -> Result<serde_json::Value, ZonalError> {
        let _work_lease = work_lease;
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
                (
                    b1,
                    win.stitch_tiles_f64(
                        slice,
                        band_in_tile,
                        win.tw,
                        win.th,
                        eff_nodata_f64,
                        band_scale_offs_f64[bi],
                    ),
                )
            });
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
                        slice,
                        band_in_tile,
                        win.tw,
                        win.th,
                        eff_nodata_f64,
                        Some((sc, off)),
                    );
                    return (b1, px.into_iter().map(|v| v as f32).collect());
                }
                (
                    b1,
                    win.stitch_tiles(
                        slice,
                        band_in_tile,
                        win.tw,
                        win.th,
                        eff_nodata,
                        band_scale_offs[bi],
                    ),
                )
            });
            drop(all_tiles);
            bufs
        };
        let geom = ExactGeomContext::build(&proj, &crs_owned, &p2c, gcp_poly.as_deref())?;
        if let Some(ref exprs) = opts_owned.expressions {
            return Ok(geom.eval_expr_stats(
                &band_bufs, exprs, &opts_owned, band_dtype, gpu_opt.as_deref(), &gpu_stats_counter,
            ));
        }
        let mut out = serde_json::Map::new();
        if let Some(ref tiles) = streamed_chunky_tiles {
            if use_f64 {
                let mut pixels = vec![f64::NAN; win.n_px];
                for (bi_sel, (&b1, desc)) in sel_bands.iter().zip(band_descs.iter()).enumerate() {
                    if bi_sel > 0 {
                        pixels.fill(f64::NAN);
                    }
                    win.stitch_tiles_into_f64(
                        tiles,
                        StitchTileSpecF64 {
                            band_in_tile: (b1 - 1) as usize,
                            tile_w: win.tw,
                            tile_h: win.th,
                            eff_nodata: eff_nodata_f64,
                            scale_off: band_scale_offs_f64[bi_sel],
                        },
                        &mut pixels,
                    );
                    out.insert(format!("b{b1}"), geom.stats_for_plane_f64(&pixels, desc, &opts_owned));
                }
            } else {
                let mut pixels = vec![f32::NAN; win.n_px];
                for (bi_sel, (&b1, desc)) in sel_bands.iter().zip(band_descs.iter()).enumerate() {
                    if bi_sel > 0 {
                        pixels.fill(f32::NAN);
                    }
                    win.stitch_tiles_into(
                        tiles,
                        StitchTileSpec {
                            band_in_tile: (b1 - 1) as usize,
                            tile_w: win.tw,
                            tile_h: win.th,
                            eff_nodata,
                            scale_off: band_scale_offs[bi_sel],
                        },
                        &mut pixels,
                    );
                    out.insert(format!("b{b1}"), geom.stats_for_plane(&pixels, desc, &opts_owned));
                }
            }
        } else if use_f64 {
            for ((b1, pixels), desc) in band_bufs_f64.iter().zip(band_descs.iter()) {
                out.insert(format!("b{b1}"), geom.stats_for_plane_f64(pixels, desc, &opts_owned));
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
                out.insert(format!("b{b1}"), geom.stats_for_plane(pixels, desc, &opts_owned));
            }
        }
        Ok(serde_json::Value::Object(out))
    };

    let res = if win.n_px >= 65_536 || stitched_working_bytes >= 256 * 1024 {
        engine.run_heavy_cpu(compute_cpu).await
    } else {
        compute_cpu()
    };
    Ok(Some(res.map_err(|e| TilerError::BadRequest(e.to_string()))?))
}

/// Estimate peak working bytes for native exact zonal statistics:
/// pinned decoded source tiles (at native decoded sample width: 1 B for `u8`, 2 B for `u16`,
/// 4 B for `f32`, 8 B for `f64`) + retained stitched planes + exact coverage mask (#1755, #1759).
fn estimate_native_zonal_working_bytes(
    ifd: &IfdMeta,
    win: &TileWindow,
    block_mult: usize,
    sel_band_count: usize,
    stream_chunky: bool,
    f64_planes: bool,
) -> Option<u64> {
    let is_planar_est = matches!(ifd.planar_config, PlanarConfig::Planar);
    let elem_bytes_est: usize = if f64_planes { 8 } else { 4 };
    let tile_px_est = (ifd.tile_width as usize).checked_mul(ifd.tile_height as usize)?;
    let tile_bands_est = if is_planar_est {
        1
    } else {
        (ifd.samples_per_pixel as usize).max(1)
    };
    let n_fetch_blocks = win
        .blocks_x
        .checked_mul(win.blocks_y)?
        .checked_mul(block_mult)?;
    let tile_sample_bytes = ifd.sample_type.bytes_per_sample().max(1);
    let pinned_tiles_bytes = cogzilla_raster::checked_working_bytes(&[
        n_fetch_blocks,
        tile_px_est,
        tile_bands_est,
        tile_sample_bytes,
    ])?;
    let retained_planes_est = if stream_chunky && !is_planar_est {
        1
    } else {
        sel_band_count.max(1)
    };
    let stitched_est_bytes =
        cogzilla_raster::checked_working_bytes(&[win.n_px, retained_planes_est, elem_bytes_est])?;
    let coverage_est_bytes = (win.n_px as u64).checked_mul(24)?;
    pinned_tiles_bytes
        .checked_add(stitched_est_bytes)?
        .checked_add(coverage_est_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::{BandData, BlockStats, DecodedBand};

    fn make_f64_tile(width: u32, height: u32, values: &[f64]) -> Arc<DecodedTile> {
        Arc::new(DecodedTile {
            bands: vec![DecodedBand {
                width,
                height,
                data: BandData::F64(values.to_vec().into_boxed_slice()),
                stats: BlockStats {
                    all_nodata: false,
                    no_nodata: false,
                    min: 0.0,
                    max: 0.0,
                },
            }],
        })
    }

    #[test]
    fn stitch_tiles_f64_and_stats_preserve_wide_precision_and_nodata_1157() {
        let win = TileWindow {
            c0: 0,
            c1: 3,
            r0: 0,
            r1: 2,
            win_w: 3,
            n_px: 6,
            tw: 3,
            th: 2,
            tx0: 0,
            ty0: 0,
            blocks_x: 1,
            blocks_y: 1,
        };
        let geom = ExactGeomContext {
            geom: PreparedZonalGeom::Polygon {
                area_model: PixelAreaModel::Constant(1.0),
                total_area_px: Some(6.0),
            },
            cov: vec![1.0; 6],
            win_w: 3,
            win_h: 2,
            n_px: 6,
        };
        let opts = StatsOptions {
            area_weighted: false,
            ..StatsOptions::default()
        };

        // 1. uint32 samples with nodata 16_777_216 (16_777_217 collides with 16_777_216 in f32).
        let u32_vals = [16_777_217.0, 16_777_216.0, 16_777_219.0, 0.0, 17.0, 2_147_483_651.0];
        let tiles = vec![Some(make_f64_tile(3, 2, &u32_vals))];
        let stitched = win.stitch_tiles_f64(&tiles, 0, 3, 2, Some(16_777_216.0), None);
        let stats = geom.stats_for_plane_f64(&stitched, "b1", &opts);
        assert_eq!(stats["count"].as_f64(), Some(5.0));
        assert_eq!(stats["masked_pixels"].as_f64(), Some(1.0));
        assert_eq!(stats["min"].as_f64(), Some(0.0));
        assert_eq!(stats["max"].as_f64(), Some(2_147_483_651.0));
        assert_eq!(stats["sum"].as_f64(), Some(2_181_038_104.0));

        // 2. int32 max 2_147_483_627 must not round up to 2_147_483_648.
        let i32_vals = [-100.0, 0.0, 16_777_217.0, 16_777_219.0, 42.0, 2_147_483_627.0];
        let tiles_i32 = vec![Some(make_f64_tile(3, 2, &i32_vals))];
        let stitched_i32 = win.stitch_tiles_f64(&tiles_i32, 0, 3, 2, None, None);
        let stats_i32 = geom.stats_for_plane_f64(&stitched_i32, "b1", &opts);
        assert_eq!(stats_i32["count"].as_f64(), Some(6.0));
        assert_eq!(stats_i32["masked_pixels"].as_f64(), Some(0.0));
        assert_eq!(stats_i32["min"].as_f64(), Some(-100.0));
        assert_eq!(stats_i32["max"].as_f64(), Some(2_147_483_627.0));
        assert_eq!(stats_i32["sum"].as_f64(), Some(2_181_038_005.0));

        // 3. float64 sub-f32 differences must be preserved.
        let f64_vals = [
            1_000_000.000_1,
            1_000_000.000_2,
            1_000_000.000_3,
            1_000_000.000_4,
            1_000_000.000_5,
            1_000_000.000_6,
        ];
        let tiles_f64 = vec![Some(make_f64_tile(3, 2, &f64_vals))];
        let stitched_f64 = win.stitch_tiles_f64(&tiles_f64, 0, 3, 2, None, None);
        let stats_f64 = geom.stats_for_plane_f64(&stitched_f64, "b1", &opts);
        assert_eq!(stats_f64["count"].as_f64(), Some(6.0));
        assert_eq!(stats_f64["masked_pixels"].as_f64(), Some(0.0));
        assert_eq!(stats_f64["min"].as_f64(), Some(1_000_000.000_1));
        assert_eq!(stats_f64["max"].as_f64(), Some(1_000_000.000_6));
        assert!((stats_f64["sum"].as_f64().unwrap() - 6_000_000.002_1).abs() < 1e-9);
    }

    #[test]
    fn gcp_nonlinear_warp_line_measurement_uses_gcp_poly_not_affine() {
        // Construct a 100x100 UTM (EPSG:32610) IFD with a quadratic nonlinear GCP warp:
        //   x(col, row) = 500_000 + 10*col + 0.05*col^2
        //   y(col, row) = 4_200_000 - 10*row
        // Along row = 50 from col = 0 to col = 20:
        //   True GCP x goes from 500_000 to 500_220 (220 m).
        //   Best-fit affine over [0..100] has slope dx/dcol = 15 m/px, so affine over [0..20]
        //   would overestimate ~300 m instead of ~220 m!
        let mut tiepoints = Vec::new();
        for r in [0.0, 25.0, 50.0, 75.0, 100.0] {
            for c in [0.0, 25.0, 50.0, 75.0, 100.0] {
                let x = 500_000.0 + 10.0 * c + 0.05 * c * c;
                let y = 4_200_000.0 - 10.0 * r;
                tiepoints.extend_from_slice(&[c, r, 0.0, x, y, 0.0]);
            }
        }
        let fit = cogzilla_raster::fit_gcps(&tiepoints, false).expect("fit nonlinear GCPs");
        let gcp_poly = fit.poly.expect("quadratic GCPs must produce a GcpPoly");

        let crs = CrsModel::from_epsg(32610).unwrap();
        // Interior segment along row = 50 from col = 10 (x = 500_105) to col = 30 (x = 500_345):
        // True GCP length = 240 m, whereas best-fit affine over [0..100] has slope 15 m/px (~300 m).
        let (lon0, lat0) = crs.to_lonlat_deg(500_105.0, 4_199_500.0);
        let (lon1, lat1) = crs.to_lonlat_deg(500_345.0, 4_199_500.0);
        let line_json = serde_json::json!({
            "type": "LineString",
            "coordinates": [[lon0, lat0], [lon1, lat1]]
        });
        let (pm, _) = PolygonMask::from_geojson_in_crs(&line_json, None).unwrap();

        let layout = cogzilla_codec::BlockLayout {
            tile_width: 100,
            tile_height: 100,
            sample_type: cogzilla_raster::SampleType::Float32,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: cogzilla_codec::Compression::None,
            predictor: cogzilla_codec::Predictor::None,
            byte_order: cogzilla_codec::ByteOrder::Little,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: None,
        };
        let ifd = IfdMeta {
            width: 100,
            height: 100,
            tile_width: 100,
            tile_height: 100,
            tiles_across: 1,
            tiles_down: 1,
            sample_type: cogzilla_raster::SampleType::Float32,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: cogzilla_codec::Compression::None,
            predictor: cogzilla_codec::Predictor::None,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout,
            pixel_to_crs: fit.affine,
            crs_to_pixel: fit.affine.invert().unwrap(),
            gcp_poly: Some(Box::new(gcp_poly)),
            tile_offsets: Vec::new().into(),
            tile_byte_counts: Vec::new().into(),
        };

        let proj = project_mask_to_ifd(&pm, &crs, &ifd, false, true, pm.vertex_count()).unwrap();
        let geom_gcp = ExactGeomContext::build(&proj, &crs, &ifd.pixel_to_crs, ifd.gcp_poly.as_deref())
            .expect("build with GCP poly");
        let geom_aff = ExactGeomContext::build(&proj, &crs, &ifd.pixel_to_crs, None)
            .expect("build with affine only");

        let pixels = vec![1.0_f32; geom_gcp.n_px];
        let opts = StatsOptions::default();
        let st_gcp = geom_gcp.stats_for_plane(&pixels, "b1", &opts);
        let st_aff = geom_aff.stats_for_plane(&pixels, "b1", &opts);

        let len_gcp = st_gcp["length"].as_f64().unwrap();
        let len_aff = st_aff["length"].as_f64().unwrap();
        assert!(
            (len_gcp - 240.0).abs() < 3.0,
            "GCP-warped line length expected ~240 m, got {len_gcp} m"
        );
        assert!(
            (len_aff - len_gcp).abs() > 40.0,
            "affine approximation ({len_aff} m) should differ markedly from GCP warp ({len_gcp} m)"
        );
    }

    #[test]
    fn zonal_working_bytes_sizes_pinned_tiles_by_native_sample_width_1759() {
        let make_ifd = |sample_type: cogzilla_raster::SampleType| IfdMeta {
            width: 8192,
            height: 8192,
            tile_width: 512,
            tile_height: 512,
            tiles_across: 16,
            tiles_down: 16,
            sample_type,
            samples_per_pixel: 3,
            planar_config: PlanarConfig::Chunky,
            compression: cogzilla_codec::Compression::None,
            predictor: cogzilla_codec::Predictor::None,
            photometric: 2,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout: cogzilla_codec::BlockLayout {
                tile_width: 512,
                tile_height: 512,
                sample_type,
                samples_per_pixel: 3,
                planar_config: PlanarConfig::Chunky,
                compression: cogzilla_codec::Compression::None,
                predictor: cogzilla_codec::Predictor::None,
                byte_order: cogzilla_codec::ByteOrder::Little,
                photometric: 2,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                is_stripped: false,
                ycbcr: None,
            },
            pixel_to_crs: Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, -1.0]),
            crs_to_pixel: Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, -1.0]),
            gcp_poly: None,
            tile_offsets: Vec::new().into(),
            tile_byte_counts: Vec::new().into(),
        };
        let win = TileWindow {
            c0: 0,
            c1: 1024,
            r0: 0,
            r1: 1024,
            win_w: 1024,
            n_px: 1024 * 1024,
            tw: 512,
            th: 512,
            tx0: 0,
            ty0: 0,
            blocks_x: 2,
            blocks_y: 2,
        };
        let est_u8 = estimate_native_zonal_working_bytes(
            &make_ifd(cogzilla_raster::SampleType::Uint8),
            &win,
            1,
            3,
            true,
            false,
        )
        .unwrap();
        let est_u16 = estimate_native_zonal_working_bytes(
            &make_ifd(cogzilla_raster::SampleType::Uint16),
            &win,
            1,
            3,
            true,
            false,
        )
        .unwrap();
        let est_f32 = estimate_native_zonal_working_bytes(
            &make_ifd(cogzilla_raster::SampleType::Float32),
            &win,
            1,
            3,
            true,
            false,
        )
        .unwrap();
        // 4 tiles × 512² × 3 bands: u8 = 3 MiB, u16 = 6 MiB, f32 = 12 MiB
        // + 1 stitched f32 plane (4 MiB) + coverage (24 MiB) = 28 MiB fixed overhead.
        let mib = 1024 * 1024;
        assert_eq!(est_u8, 31 * mib);
        assert_eq!(est_u16, 34 * mib);
        assert_eq!(est_f32, 40 * mib);
    }
}
