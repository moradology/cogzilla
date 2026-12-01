//! Exact analytical coverage-weighted & area-weighted polygon zonal statistics
//! directly on a COG native pixel grid (zero resampling).

use std::sync::Arc;

use cogzilla_codec::DecodedTile;
use cogzilla_io::OpenedCog;
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use cogzilla_tiff::{IfdMeta, PlanarConfig};
use cogzilla_zonal::{
    COV_EPS, HistDtype, PixelAreaModel, PolygonMask, ProjectedMaskWindow, StatsOptions,
    ZonalGeomKind, compute_f32_band_stats, compute_weighted_band_stats_with_geom,
    geom_kind_for_mask, insert_empty_geom_fields, project_mask_to_ifd, rasterize_exact_coverage,
    rasterize_line_geodesic_lengths_m,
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
    pub(crate) eff_nodata: Option<f32>,
    pub(crate) scale_off: Option<(f32, f32)>,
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
        eff_nodata: Option<f32>,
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
}

pub(crate) fn scale_offset(cog: &OpenedCog, b0: usize, unscale: bool) -> Option<(f32, f32)> {
    unscale.then(|| {
        (
            cog.index.scales.get(b0).copied().unwrap_or(1.0),
            cog.index.offsets.get(b0).copied().unwrap_or(0.0),
        )
    })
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
#[cfg_attr(not(any(feature = "zarr", feature = "mosaic")), allow(dead_code))]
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
    pub geom_kind: ZonalGeomKind,
    pub total_poly_area_px: Option<f64>,
    pub cov: Vec<f64>,
    pub line_len_m: Option<Vec<f64>>,
    pub area_model: PixelAreaModel,
    pub win_w: usize,
    pub win_h: usize,
    pub n_px: usize,
}

impl ExactGeomContext {
    pub(crate) fn build(
        proj: &ProjectedMaskWindow,
        crs: &CrsModel,
        p2c: &Affine2D,
        non_poly_area: f64,
    ) -> Self {
        let (win_w, win_h) = (proj.c1 - proj.c0, proj.r1 - proj.r0);
        let geom_kind = if !proj.polys_px.is_empty() {
            ZonalGeomKind::Polygon
        } else if !proj.lines_px.is_empty() {
            ZonalGeomKind::Line
        } else {
            ZonalGeomKind::Point
        };
        let total_poly_area_px = (geom_kind == ZonalGeomKind::Polygon).then_some(proj.poly_area_px);
        let cov = rasterize_exact_coverage(
            &proj.polys_px, &proj.lines_px, &proj.pts_px, proj.c0, proj.r0, win_w, win_h,
        );
        let line_len_m = (geom_kind == ZonalGeomKind::Line).then(|| {
            rasterize_line_geodesic_lengths_m(&proj.lines_px, crs, p2c, proj.c0, proj.r0, win_w, win_h)
        });
        let area_model = if geom_kind == ZonalGeomKind::Polygon {
            PixelAreaModel::build(crs, p2c, proj.c0, proj.r0, win_w, win_h)
        } else {
            PixelAreaModel::Constant(non_poly_area)
        };
        Self {
            geom_kind,
            total_poly_area_px,
            cov,
            line_len_m,
            area_model,
            win_w,
            win_h,
            n_px: win_w.saturating_mul(win_h),
        }
    }

    pub(crate) fn stats_for_plane(&self, pixels: &[f32], desc: &str, opts: &StatsOptions) -> serde_json::Value {
        compute_weighted_band_stats_with_geom(
            pixels, &self.cov, self.win_w, self.win_h, &self.area_model, opts.area_weighted,
            self.geom_kind, self.line_len_m.as_deref(), self.total_poly_area_px, desc, opts,
        )
    }

    pub(crate) fn try_gpu_bands(
        &self,
        gpu: Option<&GpuBackend>,
        stats: &EngineStats,
        pairs: &[(&str, &[f32])],
        opts: &StatsOptions,
    ) -> Option<Vec<serde_json::Value>> {
        if self.geom_kind != ZonalGeomKind::Polygon {
            return None;
        }
        let vals = try_gpu_weighted_polygon_bands(
            gpu?, pairs, &self.cov, self.win_w, self.win_h, &self.area_model,
            self.total_poly_area_px, opts,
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
        if self.geom_kind == ZonalGeomKind::Polygon
            && let Some(gpu) = gpu
            && let Some(vals) = try_gpu_weighted_polygon_exprs(
                gpu,
                band_bufs,
                exprs,
                &crate::gpu::GpuWeightedExprParams {
                    cov: &self.cov,
                    win_w: self.win_w,
                    win_h: self.win_h,
                    area_model: &self.area_model,
                    total_poly_area_px: self.total_poly_area_px,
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
    nodata_override: Option<f32>,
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
            return Err(TilerError::BadRequest(format!(
                "band index b{b1} out of range for {}-band dataset",
                ifd.samples_per_pixel
            )));
        }
    }

    let eff_nodata = nodata_override.or(cog.index.nodata);
    let (all_tiles, is_planar) = win.fetch_cog_tiles(engine, cog, ifd_idx, &sel_bands).await?;
    let mut streamed_chunky_tiles = None;
    let band_bufs: Vec<(u16, Vec<f32>)> = if stream_chunky && !is_planar {
        streamed_chunky_tiles = Some(all_tiles);
        Vec::new()
    } else {
        let per_band = win.blocks_x * win.blocks_y;
        stitch_parallel(&sel_bands, win.n_px, &|bi, &b1| {
            let b0 = (b1 - 1) as usize;
            let (slice, band_in_tile) = if is_planar {
                (&all_tiles[bi * per_band..(bi + 1) * per_band], 0)
            } else {
                (&all_tiles[..], b0)
            };
            (b1, win.stitch_tiles(slice, band_in_tile, win.tw, win.th, eff_nodata, scale_offset(cog, b0, unscale)))
        })
    };

    let crs_owned = crs.clone();
    let p2c = ifd.pixel_to_crs;
    let mut opts_owned = opts.clone();
    let band_dtype = HistDtype::for_sample_type(ifd.sample_type, unscale);
    if opts_owned.expressions.is_none() {
        opts_owned.hist_dtype.get_or_insert(band_dtype);
    }
    let band_descs: Vec<String> = sel_bands.iter().map(|&b1| band_description(cog, b1)).collect();
    let band_scale_offs: Vec<Option<(f32, f32)>> = if stream_chunky {
        sel_bands.iter().map(|&b1| scale_offset(cog, (b1 - 1) as usize, unscale)).collect()
    } else {
        Vec::new()
    };
    let gpu_opt = engine.gpu.as_ref().map(Arc::clone);
    let gpu_stats_counter = Arc::clone(&engine.stats);
    let compute_cpu = move || -> serde_json::Value {
        let geom = ExactGeomContext::build(&proj, &crs_owned, &p2c, 0.0);
        if let Some(ref exprs) = opts_owned.expressions {
            return geom.eval_expr_stats(
                &band_bufs, exprs, &opts_owned, band_dtype, gpu_opt.as_deref(), &gpu_stats_counter,
            );
        }
        let mut out = serde_json::Map::new();
        if let Some(ref tiles) = streamed_chunky_tiles {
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
                return serde_json::Value::Object(out);
            }
            for ((b1, pixels), desc) in band_bufs.iter().zip(band_descs.iter()) {
                out.insert(format!("b{b1}"), geom.stats_for_plane(pixels, desc, &opts_owned));
            }
        }
        serde_json::Value::Object(out)
    };

    if win.n_px >= 65_536 {
        Ok(Some(engine.run_heavy_cpu(compute_cpu).await))
    } else {
        Ok(Some(compute_cpu()))
    }
}
