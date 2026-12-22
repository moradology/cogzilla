//! Pure COG overview-backed quantile sketch sampling for percentile rescaling.

use std::sync::Arc;

use crate::shims::{ExprProgram, expr_has_where};
use cogzilla_io::{CoarseBlockSample, OpenedCog};
use cogzilla_kernel::SpectralExpr;

use super::{MAX_SKETCH_SAMPLES, apply_unscale_val};
use crate::bbox::grid::{geo_keys_match, same_source_grid};
use crate::error::TilerError;

pub fn cog_validator_tag(cog: &OpenedCog) -> String {
    if let Some(v) = cog.remote_validator() {
        format!(
            "{}:{}:{}",
            cog.source_id,
            v.etag.as_deref().unwrap_or(""),
            v.last_modified.as_deref().unwrap_or("")
        )
    } else {
        cog.source_id.to_string()
    }
}

#[inline]
fn band_scale_offset(cog: &OpenedCog, band_1based: u16) -> (f64, f64) {
    let i = usize::from(band_1based.saturating_sub(1));
    let sc = cog.index.band_scale_f64(i);
    let off = cog.index.band_offset_f64(i);
    (sc, off)
}

/// What a single output channel needs from source COGs for percentile estimation.
#[derive(Debug, Clone)]
pub enum AutoChannel {
    Band {
        /// 1-based stack band index (into `cogs` if `cogs.len() > 1`, else into `cogs[0]`).
        stack_band_1based: u16,
        fallback: (f32, f32),
        cache_tag: String,
    },
    Spectral1 {
        expr: SpectralExpr,
        band_1based: u16,
        fallback: (f32, f32),
    },
    Spectral2 {
        expr: SpectralExpr,
        bands: [u16; 2],
        fallback: (f32, f32),
    },
    Spectral3 {
        expr: SpectralExpr,
        bands: [u16; 3],
        fallback: (f32, f32),
    },
    Spectral4 {
        expr: SpectralExpr,
        bands: [u16; 4],
        fallback: (f32, f32),
    },
    SarRgb {
        bands: [u16; 2],
        /// 0 = VV dB, 1 = VH dB, 2 = VV - VH dB
        component: u8,
        fallback: (f32, f32),
    },
    Expr {
        raw: String,
        prog: ExprProgram,
        fallback: (f32, f32),
    },
}

impl AutoChannel {
    pub fn fallback(&self) -> (f32, f32) {
        match self {
            Self::Band { fallback, .. }
            | Self::Spectral1 { fallback, .. }
            | Self::Spectral2 { fallback, .. }
            | Self::Spectral3 { fallback, .. }
            | Self::Spectral4 { fallback, .. }
            | Self::SarRgb { fallback, .. }
            | Self::Expr { fallback, .. } => *fallback,
        }
    }

    pub fn needed_stack_bands(&self) -> Vec<u16> {
        match self {
            Self::Band {
                stack_band_1based, ..
            } => vec![*stack_band_1based],
            Self::Spectral1 { band_1based, .. } => vec![*band_1based],
            Self::Spectral2 { bands, .. } | Self::SarRgb { bands, .. } => bands.to_vec(),
            Self::Spectral3 { bands, .. } => bands.to_vec(),
            Self::Spectral4 { bands, .. } => bands.to_vec(),
            Self::Expr { prog, .. } => prog.used_bands.clone(),
        }
    }

    pub fn cache_key(&self, stack_sig: &str, unscale: bool, nodata: Option<f64>) -> String {
        let nd_key = super::nodata_key_fragment(nodata);
        let desc = match self {
            Self::Band {
                stack_band_1based,
                cache_tag,
                ..
            } => format!("b{stack_band_1based}:{cache_tag}"),
            Self::Spectral1 {
                expr, band_1based, ..
            } => format!("sp1:{expr:?}:b{band_1based}"),
            Self::Spectral2 { expr, bands, .. } => {
                format!("sp2:{expr:?}:{}:{}", bands[0], bands[1])
            }
            Self::Spectral3 { expr, bands, .. } => {
                format!("sp3:{expr:?}:{}:{}:{}", bands[0], bands[1], bands[2])
            }
            Self::Spectral4 { expr, bands, .. } => {
                format!(
                    "sp4:{expr:?}:{}:{}:{}:{}",
                    bands[0], bands[1], bands[2], bands[3]
                )
            }
            Self::SarRgb {
                bands, component, ..
            } => {
                format!("sarrgb:{}:{}:{component}", bands[0], bands[1])
            }
            Self::Expr { raw, .. } => format!("expr:{raw}"),
        };
        format!("cog:{stack_sig}:{desc}:u{}:nd{nd_key}", u8::from(unscale))
    }
}

/// Map a 1-based stack band index to `(cog_slot, actual_band_1based_in_that_cog)`.
#[inline]
pub fn resolve_stack_slot(
    stack_band_1based: u16,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
) -> Result<(usize, u16), TilerError> {
    if cogs.is_empty() {
        return Err(TilerError::BadRequest("no COG datasets provided".into()));
    }
    if cogs.len() > 1 {
        let slot = usize::from(stack_band_1based.saturating_sub(1));
        if stack_band_1based == 0 || slot >= cogs.len() {
            return Err(TilerError::band_out_of_range(
                usize::from(stack_band_1based),
                cogs.len(),
            ));
        }
        let actual_band = slot_bands.and_then(|s| s.get(slot).copied()).unwrap_or(1);
        let max_b = cogs[slot]
            .index
            .ifds
            .first()
            .ok_or_else(|| TilerError::BadRequest("dataset COG has no IFDs".into()))?
            .samples_per_pixel;
        if actual_band == 0 || actual_band > max_b {
            return Err(TilerError::band_out_of_range(
                usize::from(actual_band),
                usize::from(max_b),
            ));
        }
        Ok((slot, actual_band))
    } else {
        let max_b = cogs[0]
            .index
            .ifds
            .first()
            .ok_or_else(|| TilerError::BadRequest("dataset COG has no IFDs".into()))?
            .samples_per_pixel;
        if stack_band_1based == 0 || stack_band_1based > max_b {
            return Err(TilerError::band_out_of_range(
                usize::from(stack_band_1based),
                usize::from(max_b),
            ));
        }
        Ok((0, stack_band_1based))
    }
}

/// Valid image extent in this block; decoded rows retain their storage stride.
fn sample_extent(
    ifd: &cogzilla_tiff::IfdMeta,
    (tx, ty): (u32, u32),
    band: &cogzilla_codec::DecodedBand,
) -> (usize, usize) {
    let w = ifd.width.saturating_sub(tx.saturating_mul(ifd.tile_width));
    let h = ifd
        .height
        .saturating_sub(ty.saturating_mul(ifd.tile_height));
    (w.min(band.width) as usize, h.min(band.height) as usize)
}

fn sample_pixel_count(ifd: &cogzilla_tiff::IfdMeta, sample: &CoarseBlockSample, b: u16) -> usize {
    sample
        .tile_coords
        .iter()
        .enumerate()
        .filter_map(|(i, &coord)| {
            let (w, h) = sample_extent(ifd, coord, sample.band_at(i, b)?);
            Some(w * h)
        })
        .sum()
}

pub(super) fn row_stride(band: &cogzilla_codec::DecodedBand, tile_w: usize) -> usize {
    if tile_w > 0 && band.height as usize * tile_w <= band.data.len() {
        tile_w
    } else {
        band.width as usize
    }
}

fn sample_single_cog_band_values(
    cog: &OpenedCog,
    sample: &CoarseBlockSample,
    actual_band: u16,
    unscale: bool,
) -> Vec<f64> {
    let ifd = &cog.index.ifds[sample.ifd_idx];
    let tile_w = ifd.tile_width as usize;
    let total_px = sample_pixel_count(ifd, sample, actual_band);
    if total_px == 0 {
        return Vec::new();
    }
    let stride = total_px.div_ceil(MAX_SKETCH_SAMPLES);
    let (sc, off) = band_scale_offset(cog, actual_band);
    let mut out = Vec::with_capacity(total_px.min(MAX_SKETCH_SAMPLES));
    let mut counter = 0usize;

    for pos in 0..sample.tile_coords.len() {
        let Some(band) = sample.band_at(pos, actual_band) else {
            continue;
        };
        let (vw, vh) = sample_extent(ifd, sample.tile_coords[pos], band);
        if band.stats.all_nodata {
            counter += vw * vh;
            continue;
        }
        let row_stride = row_stride(band, tile_w);
        for ly in 0..vh {
            let row_base = ly * row_stride;
            for lx in 0..vw {
                let idx = counter;
                counter += 1;
                if !idx.is_multiple_of(stride) {
                    continue;
                }
                let raw = band.data.get_f64(row_base + lx);
                let val = apply_unscale_val(raw, unscale, sc, off);
                if val.is_finite() {
                    out.push(val);
                }
            }
        }
    }
    out
}

/// Sample a single value at integer overview pixel `(col, row)` from `CoarseBlockSample`.
fn sample_at_cog_px(
    cog: &OpenedCog,
    sample: &CoarseBlockSample,
    actual_band: u16,
    col_f: f64,
    row_f: f64,
    unscale: bool,
) -> Option<f64> {
    if !col_f.is_finite() || !row_f.is_finite() || col_f < 0.0 || row_f < 0.0 {
        return None;
    }
    let ifd = &cog.index.ifds[sample.ifd_idx];
    let col = col_f.floor() as u32;
    let row = row_f.floor() as u32;
    if col >= ifd.width || row >= ifd.height {
        return None;
    }
    let tx = col / ifd.tile_width.max(1);
    let ty = row / ifd.tile_height.max(1);
    let lx = (col % ifd.tile_width.max(1)) as usize;
    let ly = (row % ifd.tile_height.max(1)) as usize;
    let pos = sample
        .tile_coords
        .iter()
        .position(|&(x, y)| x == tx && y == ty)?;
    let band = sample.band_at(pos, actual_band)?;
    if band.stats.all_nodata || lx >= band.width as usize || ly >= band.height as usize {
        return None;
    }
    let tile_w = ifd.tile_width as usize;
    let row_stride = row_stride(band, tile_w);
    let raw = band.data.get_f64(ly * row_stride + lx);
    let (sc, off) = band_scale_offset(cog, actual_band);
    let val = apply_unscale_val(raw, unscale, sc, off);
    val.is_finite().then_some(val)
}

fn eval_channel_from_band_vals(ch: &AutoChannel, stack_vals: &[Option<f64>]) -> Option<f64> {
    let get = |b1: u16| -> Option<f64> {
        let v = stack_vals
            .get(usize::from(b1.saturating_sub(1)))
            .copied()
            .flatten()?;
        v.is_finite().then_some(v)
    };
    let out = match ch {
        AutoChannel::Band {
            stack_band_1based, ..
        } => return get(*stack_band_1based),
        AutoChannel::Spectral1 {
            expr, band_1based, ..
        } => f64::from(expr.eval1(get(*band_1based)? as f32)),
        AutoChannel::Spectral2 { expr, bands, .. } => {
            f64::from(expr.eval2(get(bands[0])? as f32, get(bands[1])? as f32))
        }
        AutoChannel::Spectral3 { expr, bands, .. } => f64::from(expr.eval3(
            get(bands[0])? as f32,
            get(bands[1])? as f32,
            get(bands[2])? as f32,
        )),
        AutoChannel::Spectral4 { expr, bands, .. } => f64::from(expr.eval4(
            get(bands[0])? as f32,
            get(bands[1])? as f32,
            get(bands[2])? as f32,
            get(bands[3])? as f32,
        )),
        AutoChannel::SarRgb {
            bands, component, ..
        } => {
            let p0 = get(bands[0])? as f32;
            let p1 = get(bands[1])? as f32;
            if p0 <= 0.0 || p1 <= 0.0 {
                return None;
            }
            let vv = 10.0 * p0.log10();
            let vh = 10.0 * p1.log10();
            match component {
                0 => f64::from(vv),
                1 => f64::from(vh),
                _ => f64::from(vv - vh),
            }
        }
        AutoChannel::Expr { prog, .. } => {
            let allow_missing = expr_has_where(prog);
            let max_b = prog.used_bands.iter().copied().max().unwrap_or(0) as usize;
            let mut args = vec![f32::NAN; max_b];
            let mut any_valid = false;
            for &b in &prog.used_bands {
                match get(b) {
                    Some(v) => {
                        args[usize::from(b - 1)] = v as f32;
                        any_valid = true;
                    }
                    None if allow_missing => {
                        args[usize::from(b - 1)] = f32::NAN;
                    }
                    None => return None,
                }
            }
            if !any_valid && !prog.used_bands.is_empty() {
                return None;
            }
            f64::from(prog.eval_by_band(&args))
        }
    };
    out.is_finite().then_some(out)
}

/// Sample finite channel values from preloaded coarse overview blocks.
///
/// `preloaded[i]` must correspond to `cogs[i]`. The returned samples are unsorted; sort them
/// (for example via [`super::AutoRescaleCache::get_or_sample`] or `slice::sort_by(f64::total_cmp)`)
/// before passing them to [`super::range_from_sketch`].
pub fn sample_channel_from_preloaded(
    ch: &AutoChannel,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    preloaded: &[CoarseBlockSample],
    unscale: bool,
) -> Result<Vec<f64>, TilerError> {
    if let AutoChannel::Band {
        stack_band_1based, ..
    } = ch
    {
        let (slot, actual_band) = resolve_stack_slot(*stack_band_1based, cogs, slot_bands)?;
        let Some(sample) = preloaded.get(slot) else {
            return Err(TilerError::BadRequest(format!(
                "preloaded sample slot {slot} out of range (have {} preloaded samples)",
                preloaded.len()
            )));
        };
        if sample.ifd_idx >= cogs[slot].index.ifds.len() {
            return Err(TilerError::BadRequest(format!(
                "preloaded sample IFD index {} out of range (COG has {} IFDs)",
                sample.ifd_idx,
                cogs[slot].index.ifds.len()
            )));
        }
        return Ok(sample_single_cog_band_values(
            &cogs[slot],
            sample,
            actual_band,
            unscale,
        ));
    }

    if cogs.is_empty() {
        return Err(TilerError::BadRequest("no COG datasets provided".into()));
    }

    let needed = ch.needed_stack_bands();
    let mut band_map: Vec<(u16, usize, u16)> = Vec::with_capacity(needed.len());
    for b in needed {
        let (slot, actual_b) = resolve_stack_slot(b, cogs, slot_bands)?;
        let Some(sample) = preloaded.get(slot) else {
            return Err(TilerError::BadRequest(format!(
                "preloaded sample slot {slot} out of range (have {} preloaded samples)",
                preloaded.len()
            )));
        };
        if sample.ifd_idx >= cogs[slot].index.ifds.len() {
            return Err(TilerError::BadRequest(format!(
                "preloaded sample IFD index {} out of range (COG has {} IFDs)",
                sample.ifd_idx,
                cogs[slot].index.ifds.len()
            )));
        }
        band_map.push((b, slot, actual_b));
    }

    // Use the first referenced COG's coarsest sample as the driving pixel grid.
    let ref_slot = band_map.first().map_or(0, |&(_, s, _)| s);
    let Some(ref_cog) = cogs.get(ref_slot) else {
        return Err(TilerError::BadRequest(format!(
            "COG slot {ref_slot} out of range (have {} COGs)",
            cogs.len()
        )));
    };
    let Some(ref_sample) = preloaded.get(ref_slot) else {
        return Err(TilerError::BadRequest(format!(
            "preloaded sample slot {ref_slot} out of range (have {} preloaded samples)",
            preloaded.len()
        )));
    };
    let Some(ref_ifd) = ref_cog.index.ifds.get(ref_sample.ifd_idx) else {
        return Err(TilerError::BadRequest(format!(
            "preloaded sample IFD index {} out of range (COG has {} IFDs)",
            ref_sample.ifd_idx,
            ref_cog.index.ifds.len()
        )));
    };
    let ref_tile_w = ref_ifd.tile_width as usize;

    let first_actual = band_map.first().map_or(1, |&(_, _, ab)| ab);
    let total_px = sample_pixel_count(ref_ifd, ref_sample, first_actual);
    if total_px == 0 {
        return Ok(Vec::new());
    }
    let stride = total_px.div_ceil(MAX_SKETCH_SAMPLES);

    let same_grid_all = band_map.iter().all(|&(_, s, _)| {
        let s_ifd = &cogs[s].index.ifds[preloaded[s].ifd_idx];
        preloaded[s].tile_coords == ref_sample.tile_coords
            && same_source_grid(&cogs[s].index, s_ifd, &ref_cog.index, ref_ifd)
    });

    // For heterogeneous grids/CRSes, build CrsModel projections for exact geographic pairing
    // instead of pairing raw normalized (u_norm, v_norm) pixel coordinates.
    let mut slot_crs_models: Vec<Option<(cogzilla_proj::CrsModel, bool)>> = vec![None; cogs.len()];
    if !same_grid_all {
        let ref_crs = cogzilla_proj::CrsModel::from_geokeys(&ref_cog.index.geo_keys)
            .map_err(|_| {
                TilerError::BadRequest(
                    "auto-rescale sampling requires valid CRS georeferencing across heterogeneous-grid COGs".into(),
                )
            })?;
        slot_crs_models[ref_slot] = Some((ref_crs, true));
        for &(_, slot, _) in &band_map {
            if slot_crs_models[slot].is_none() {
                let same_crs = geo_keys_match(&cogs[slot].index.geo_keys, &ref_cog.index.geo_keys);
                let s_crs = cogzilla_proj::CrsModel::from_geokeys(&cogs[slot].index.geo_keys)
                    .map_err(|_| {
                        TilerError::BadRequest(
                            "auto-rescale sampling requires valid CRS georeferencing across heterogeneous-grid COGs".into(),
                        )
                    })?;
                slot_crs_models[slot] = Some((s_crs, same_crs));
            }
        }
    }

    let allow_missing = matches!(
        ch,
        AutoChannel::Expr { prog, .. } if expr_has_where(prog)
    );
    let max_stack_b = band_map.iter().map(|&(sb, _, _)| sb).max().unwrap_or(0) as usize;
    let mut stack_vals = vec![None; max_stack_b];
    let mut out = Vec::with_capacity(total_px.min(MAX_SKETCH_SAMPLES));
    let mut counter = 0usize;

    for (pos, &(tx, ty)) in ref_sample.tile_coords.iter().enumerate() {
        let Some(ref_band) = ref_sample.band_at(pos, first_actual) else {
            continue;
        };
        let (vw, vh) = sample_extent(ref_ifd, (tx, ty), ref_band);
        if ref_band.stats.all_nodata {
            counter += vw * vh;
            continue;
        }
        let row_stride = row_stride(ref_band, ref_tile_w);
        for ly in 0..vh {
            let row_base = ly * row_stride;
            for lx in 0..vw {
                let idx = counter;
                counter += 1;
                if !idx.is_multiple_of(stride) {
                    continue;
                }
                stack_vals.fill(None);
                let mut ok = true;
                if same_grid_all {
                    for &(sb, slot, actual_b) in &band_map {
                        let Some(band) = preloaded[slot].band_at(pos, actual_b) else {
                            if allow_missing {
                                continue;
                            }
                            ok = false;
                            break;
                        };
                        let raw = band.data.get_f64(row_base + lx);
                        let (sc, off) = band_scale_offset(&cogs[slot], actual_b);
                        let val = apply_unscale_val(raw, unscale, sc, off);
                        if !val.is_finite() {
                            if allow_missing {
                                continue;
                            }
                            ok = false;
                            break;
                        }
                        stack_vals[usize::from(sb - 1)] = Some(val);
                    }
                } else {
                    let g_col = (tx * ref_ifd.tile_width) as f64 + (lx as f64) + 0.5;
                    let g_row = (ty * ref_ifd.tile_height) as f64 + (ly as f64) + 0.5;
                    let (rx, ry) = ref_ifd.pixel_to_crs_pt(g_col, g_row);
                    let Some((ref_crs, _)) = slot_crs_models[ref_slot].as_ref() else {
                        continue;
                    };
                    let mut lonlat_cached: Option<(f64, f64)> = None;
                    for &(sb, slot, actual_b) in &band_map {
                        let Some((slot_crs, same_crs)) = slot_crs_models[slot].as_ref() else {
                            if allow_missing {
                                continue;
                            }
                            ok = false;
                            break;
                        };
                        let (sx, sy) = if *same_crs {
                            (rx, ry)
                        } else {
                            let (lon, lat) = match lonlat_cached {
                                Some(ll) => ll,
                                None => {
                                    let ll = ref_crs.to_lonlat_deg_raw(rx, ry);
                                    lonlat_cached = Some(ll);
                                    ll
                                }
                            };
                            if !lon.is_finite() || !lat.is_finite() {
                                if allow_missing {
                                    continue;
                                }
                                ok = false;
                                break;
                            }
                            slot_crs.from_lonlat_deg_raw(lon, lat)
                        };
                        let slot_ifd = &cogs[slot].index.ifds[preloaded[slot].ifd_idx];
                        let (scol, srow) = if slot == ref_slot {
                            (g_col, g_row)
                        } else {
                            slot_ifd.crs_to_pixel_pt(sx, sy)
                        };
                        let Some(val) = sample_at_cog_px(
                            &cogs[slot],
                            &preloaded[slot],
                            actual_b,
                            scol,
                            srow,
                            unscale,
                        ) else {
                            if allow_missing {
                                continue;
                            }
                            ok = false;
                            break;
                        };
                        stack_vals[usize::from(sb - 1)] = Some(val);
                    }
                }
                if ok && let Some(v) = eval_channel_from_band_vals(ch, &stack_vals) {
                    out.push(v);
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
