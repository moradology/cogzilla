//! Expression-based statistics computation (CPU + GPU fast paths).

use cogzilla_io::OpenedCog;
use cogzilla_zonal::{HistDtype, PolygonMask, StatsOptions};

use crate::band_stats::{BandStatsAcc, BandStatsFinalize};

use super::tiles::StatsTiles;

pub(super) struct ExprStatsParams<'a> {
    pub(super) cog: &'a OpenedCog,
    #[allow(dead_code)] // retained for callers; GPU fast path that used it was removed
    pub(super) ifd_idx: usize,
    pub(super) ifd: &'a cogzilla_tiff::IfdMeta,
    #[allow(dead_code)]
    pub(super) poly_mask: Option<&'a PolygonMask>,
    pub(super) unscale: bool,
    pub(super) nodata_override: Option<f64>,
    pub(super) step: usize,
    pub(super) tile_xs: &'a Option<Vec<Vec<usize>>>,
    pub(super) tile_ys: &'a Option<Vec<Vec<usize>>>,
    pub(super) denom_pixels: usize,
    pub(super) opts: &'a StatsOptions,
    pub(super) exprs: &'a [(String, crate::ExprProgram)],
    pub(super) gpu: Option<&'a crate::gpu::GpuBackend>,
}

pub(super) fn compute_expression_statistics_cpu(
    p: &ExprStatsParams<'_>,
    fetched: StatsTiles,
) -> serde_json::Value {
    let ExprStatsParams {
        cog,
        ifd,
        ifd_idx: _,
        poly_mask: _,
        unscale,
        nodata_override,
        step,
        tile_xs,
        tile_ys,
        denom_pixels,
        opts,
        exprs,
        gpu,
    } = *p;
    let tile_masks = match &fetched {
        StatsTiles::Chunky { tile_masks, .. } | StatsTiles::Planar { tile_masks, .. } => tile_masks,
    };

    let mut accs: Vec<Vec<f32>> = (0..exprs.len())
        .map(|_| Vec::with_capacity(denom_pixels.min(1 << 20)))
        .collect();
    let n_tiles = (ifd.tiles_across * ifd.tiles_down) as usize;
    let count = ifd.samples_per_pixel as usize;
    let tw = ifd.tile_width as usize;

    let has_where: Vec<bool> = exprs
        .iter()
        .map(|(_, prog)| prog.contains_where())
        .collect();
    let has_const_expr = exprs.iter().any(|(_, prog)| prog.used_bands.is_empty());
    let needs_empty_tiles = has_const_expr || has_where.iter().any(|&w| w);

    let mut eval_px = |bands: &[Option<&cogzilla_codec::BandData>], idx: usize| {
        let mut slot_vals = [0.0f32; 16];
        for (ei, (_, prog)) in exprs.iter().enumerate() {
            let allow_nan = has_where[ei];
            let mut valid = true;
            for (si, &b1) in prog.used_bands.iter().enumerate() {
                let bi = (b1.saturating_sub(1)) as usize;
                let Some(Some(bd)) = bands.get(bi) else {
                    if allow_nan {
                        slot_vals[si] = f32::NAN;
                        continue;
                    }
                    valid = false;
                    break;
                };
                let raw = bd.get_f64(idx);
                if !raw.is_finite() || nodata_override == Some(raw) {
                    if allow_nan {
                        slot_vals[si] = f32::NAN;
                        continue;
                    }
                    valid = false;
                    break;
                }
                let v = if unscale {
                    let sc = cog.index.band_scale_f64(bi);
                    let off = cog.index.band_offset_f64(bi);
                    raw * sc + off
                } else {
                    raw
                };
                slot_vals[si] = v as f32;
            }
            if valid {
                let r = prog.eval(&slot_vals[..prog.used_bands.len()]);
                if r.is_finite() {
                    accs[ei].push(r);
                }
            }
        }
    };

    let mut band_ptrs: Vec<Option<&cogzilla_codec::BandData>> = vec![None; count];
    for ti in 0..n_tiles {
        let mut any_band = false;
        match &fetched {
            StatsTiles::Chunky { tiles, .. } => {
                if let Some(tile) = &tiles[ti] {
                    for (b, slot) in band_ptrs.iter_mut().enumerate().take(count) {
                        *slot = tile
                            .bands
                            .get(b)
                            .filter(|tb| !tb.stats.all_nodata)
                            .map(|tb| &tb.data);
                        any_band |= slot.is_some();
                    }
                } else if needs_empty_tiles {
                    band_ptrs.fill(None);
                } else {
                    continue;
                }
            }
            StatsTiles::Planar { band_tiles, .. } => {
                for (b, slot) in band_ptrs.iter_mut().enumerate().take(count) {
                    *slot = band_tiles
                        .get(b)
                        .and_then(|bt| bt[ti].as_ref())
                        .and_then(|t| t.bands.first())
                        .filter(|tb| !tb.stats.all_nodata)
                        .map(|tb| &tb.data);
                    any_band |= slot.is_some();
                }
            }
        }
        if !any_band && !needs_empty_tiles {
            continue;
        }
        let tx = (ti as u32) % ifd.tiles_across;
        let ty = (ti as u32) / ifd.tiles_across;
        let x_max = (ifd.width - tx * ifd.tile_width).min(ifd.tile_width) as usize;
        let y_max = (ifd.height - ty * ifd.tile_height).min(ifd.tile_height) as usize;

        if let (Some(xs_all), Some(ys_all)) = (tile_xs, tile_ys) {
            let xs = &xs_all[tx as usize];
            let ys = &ys_all[ty as usize];
            for &ly in ys {
                let row = ly * tw;
                for &lx in xs {
                    eval_px(&band_ptrs, row + lx);
                }
            }
        } else if step > 1 {
            let x0_tile = (tx * ifd.tile_width) as usize;
            let y0_tile = (ty * ifd.tile_height) as usize;
            let lx0 = (step - (x0_tile % step)) % step;
            let ly0 = (step - (y0_tile % step)) % step;
            let mask_bits = match tile_masks {
                Some(masks) => match &masks[ti] {
                    Some(bits) => Some(bits.as_slice()),
                    None => continue,
                },
                None => None,
            };
            let mut ly = ly0;
            let mut m_idx = 0usize;
            while ly < y_max {
                let row = ly * tw;
                let mut lx = lx0;
                while lx < x_max {
                    if mask_bits.is_none_or(|m| m.get(m_idx).copied().unwrap_or(0) != 0) {
                        eval_px(&band_ptrs, row + lx);
                    }
                    m_idx += 1;
                    lx += step;
                }
                ly += step;
            }
        } else if let Some(masks) = tile_masks {
            let Some(ref mask_bits) = masks[ti] else {
                continue;
            };
            for ly in 0..y_max {
                let row = ly * tw;
                let mrow = ly * x_max;
                for lx in 0..x_max {
                    if mask_bits[mrow + lx] != 0 {
                        eval_px(&band_ptrs, row + lx);
                    }
                }
            }
        } else {
            for ly in 0..y_max {
                let row = ly * tw;
                for lx in 0..x_max {
                    eval_px(&band_ptrs, row + lx);
                }
            }
        }
    }

    let mut out = serde_json::Map::new();
    for (i, ((expr_str, _), vals)) in exprs.iter().zip(accs).enumerate() {
        let dtype = opts.hist_dtype.unwrap_or_else(|| {
            HistDtype::for_expression(
                expr_str,
                cogzilla_zonal::hist_dtype_for(ifd.sample_type, unscale),
            )
        });
        let val = super::cpu::finalize_acc_with_optional_gpu(
            BandStatsAcc::from_f32_values(vals),
            gpu,
            dtype,
            &BandStatsFinalize {
                denom_pixels,
                unscale: false,
                scale: 1.0,
                offset: 0.0,
                nodata_override: None,
                description: expr_str,
                opts,
                dtype: Some(dtype),
            },
        );
        out.insert(format!("b{}", i + 1), val);
    }
    serde_json::Value::Object(out)
}

#[cfg(test)]
mod tests;
