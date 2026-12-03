//! Pure COG overview-backed quantile sketch sampling for percentile rescaling.

use std::sync::Arc;

use cogzilla_io::{CoarseBlockSample, OpenedCog};
use cogzilla_kernel::{ExprProgram, SpectralExpr};

use super::{MAX_SKETCH_SAMPLES, apply_unscale_val};
use crate::error::TilerError;
use crate::bbox::grid::{affines_match, geo_keys_match};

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
    let sc = cog.index.scales.get(i).copied().unwrap_or(1.0) as f64;
    let off = cog.index.offsets.get(i).copied().unwrap_or(0.0) as f64;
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
            | Self::SarRgb { fallback, .. }
            | Self::Expr { fallback, .. } => *fallback,
        }
    }

    pub fn needed_stack_bands(&self) -> Vec<u16> {
        match self {
            Self::Band { stack_band_1based, .. } => vec![*stack_band_1based],
            Self::Spectral1 { band_1based, .. } => vec![*band_1based],
            Self::Spectral2 { bands, .. } | Self::SarRgb { bands, .. } => bands.to_vec(),
            Self::Spectral3 { bands, .. } => bands.to_vec(),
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
            Self::Spectral1 { expr, band_1based, .. } => format!("sp1:{expr:?}:b{band_1based}"),
            Self::Spectral2 { expr, bands, .. } => format!("sp2:{expr:?}:{}:{}", bands[0], bands[1]),
            Self::Spectral3 { expr, bands, .. } => {
                format!("sp3:{expr:?}:{}:{}:{}", bands[0], bands[1], bands[2])
            }
            Self::SarRgb { bands, component, .. } => {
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
            return Err(TilerError::BadRequest(format!(
                "band {stack_band_1based} out of range (dataset has {} bands)",
                cogs.len()
            )));
        }
        let actual_band = slot_bands
            .and_then(|s| s.get(slot).copied())
            .unwrap_or(1);
        let max_b = cogs[slot]
            .index
            .ifds
            .first()
            .ok_or_else(|| TilerError::BadRequest("dataset COG has no IFDs".into()))?
            .samples_per_pixel;
        if actual_band == 0 || actual_band > max_b {
            return Err(TilerError::BadRequest(format!(
                "band {actual_band} out of range (dataset has {max_b} bands)"
            )));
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
            return Err(TilerError::BadRequest(format!(
                "band {stack_band_1based} out of range (dataset has {max_b} bands)"
            )));
        }
        Ok((0, stack_band_1based))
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
    let mut total_px = 0usize;
    for pos in 0..sample.tile_coords.len() {
        if let Some(band) = sample.band_at(pos, actual_band) {
            total_px += (band.width as usize) * (band.height as usize);
        }
    }
    if total_px == 0 {
        return Vec::new();
    }
    let stride = (total_px / MAX_SKETCH_SAMPLES).max(1);
    let (sc, off) = band_scale_offset(cog, actual_band);
    let mut out = Vec::with_capacity(total_px.min(MAX_SKETCH_SAMPLES));
    let mut counter = 0usize;

    for pos in 0..sample.tile_coords.len() {
        let Some(band) = sample.band_at(pos, actual_band) else {
            continue;
        };
        if band.stats.all_nodata {
            counter += (band.width as usize) * (band.height as usize);
            continue;
        }
        let vw = band.width as usize;
        let vh = band.height as usize;
        let row_stride = if tile_w > 0 && vh * tile_w <= band.data.len() {
            tile_w
        } else {
            vw
        };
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
                    if out.len() >= MAX_SKETCH_SAMPLES {
                        return out;
                    }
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
    let pos = sample.tile_coords.iter().position(|&(x, y)| x == tx && y == ty)?;
    let band = sample.band_at(pos, actual_band)?;
    if band.stats.all_nodata || lx >= band.width as usize || ly >= band.height as usize {
        return None;
    }
    let tile_w = ifd.tile_width as usize;
    let vh = band.height as usize;
    let row_stride = if tile_w > 0 && vh * tile_w <= band.data.len() {
        tile_w
    } else {
        band.width as usize
    };
    let raw = band.data.get_f64(ly * row_stride + lx);
    let (sc, off) = band_scale_offset(cog, actual_band);
    let val = apply_unscale_val(raw, unscale, sc, off);
    val.is_finite().then_some(val)
}

fn eval_channel_from_band_vals(ch: &AutoChannel, stack_vals: &[Option<f64>]) -> Option<f64> {
    let get = |b1: u16| -> Option<f64> {
        let v = stack_vals.get(usize::from(b1.saturating_sub(1))).copied().flatten()?;
        v.is_finite().then_some(v)
    };
    let out = match ch {
        AutoChannel::Band { stack_band_1based, .. } => return get(*stack_band_1based),
        AutoChannel::Spectral1 { expr, band_1based, .. } => {
            f64::from(expr.eval1(get(*band_1based)? as f32))
        }
        AutoChannel::Spectral2 { expr, bands, .. } => {
            f64::from(expr.eval2(get(bands[0])? as f32, get(bands[1])? as f32))
        }
        AutoChannel::Spectral3 { expr, bands, .. } => f64::from(expr.eval3(
            get(bands[0])? as f32,
            get(bands[1])? as f32,
            get(bands[2])? as f32,
        )),
        AutoChannel::SarRgb { bands, component, .. } => {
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
            let allow_missing = prog.ops.contains(&cogzilla_kernel::expr_vm::Op::Where);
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
            f64::from(prog.eval(&args))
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
    if let AutoChannel::Band { stack_band_1based, .. } = ch {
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

    let mut total_px = 0usize;
    let first_actual = band_map.first().map_or(1, |&(_, _, ab)| ab);
    for pos in 0..ref_sample.tile_coords.len() {
        if let Some(band) = ref_sample.band_at(pos, first_actual) {
            total_px += (band.width as usize) * (band.height as usize);
        }
    }
    if total_px == 0 {
        return Ok(Vec::new());
    }
    let stride = (total_px / MAX_SKETCH_SAMPLES).max(1);

    let same_grid_all = band_map.iter().all(|&(_, s, _)| {
        let s_ifd = &cogs[s].index.ifds[preloaded[s].ifd_idx];
        s_ifd.width == ref_ifd.width
            && s_ifd.height == ref_ifd.height
            && s_ifd.tile_width == ref_ifd.tile_width
            && s_ifd.tile_height == ref_ifd.tile_height
            && preloaded[s].tile_coords == ref_sample.tile_coords
            && geo_keys_match(
                &cogs[s].index.geo_keys,
                &ref_cog.index.geo_keys,
            )
            && affines_match(&s_ifd.pixel_to_crs, &ref_ifd.pixel_to_crs)
    });

    // For heterogeneous grids/CRSes, build CrsModel projections for exact geographic pairing
    // instead of pairing raw normalized (u_norm, v_norm) pixel coordinates.
    let mut slot_crs_models: Vec<Option<(cogzilla_proj::CrsModel, bool)>> = vec![None; cogs.len()];
    if !same_grid_all {
        let ref_crs = cogzilla_proj::CrsModel::from_geo_keys(&ref_cog.index.geo_keys)
            .map_err(|_| {
                TilerError::BadRequest(
                    "auto-rescale sampling requires valid CRS georeferencing across heterogeneous-grid COGs".into(),
                )
            })?;
        slot_crs_models[ref_slot] = Some((ref_crs, true));
        for &(_, slot, _) in &band_map {
            if slot_crs_models[slot].is_none() {
                let same_crs = geo_keys_match(
                    &cogs[slot].index.geo_keys,
                    &ref_cog.index.geo_keys,
                );
                let s_crs = cogzilla_proj::CrsModel::from_geo_keys(&cogs[slot].index.geo_keys)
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
        AutoChannel::Expr { prog, .. } if prog.ops.contains(&cogzilla_kernel::expr_vm::Op::Where)
    );
    let max_stack_b = band_map.iter().map(|&(sb, _, _)| sb).max().unwrap_or(0) as usize;
    let mut stack_vals = vec![None; max_stack_b];
    let mut out = Vec::with_capacity(total_px.min(MAX_SKETCH_SAMPLES));
    let mut counter = 0usize;

    for (pos, &(tx, ty)) in ref_sample.tile_coords.iter().enumerate() {
        let Some(ref_band) = ref_sample.band_at(pos, first_actual) else {
            continue;
        };
        let vw = ref_band.width as usize;
        let vh = ref_band.height as usize;
        if ref_band.stats.all_nodata {
            counter += vw * vh;
            continue;
        }
        let row_stride = if ref_tile_w > 0 && vh * ref_tile_w <= ref_band.data.len() {
            ref_tile_w
        } else {
            vw
        };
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
                    let (rx, ry) = ref_ifd.pixel_to_crs.forward(g_col, g_row);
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
                                    let ll = ref_crs.to_lonlat_deg(rx, ry);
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
                            slot_crs.from_lonlat_deg(lon, lat)
                        };
                        let slot_ifd = &cogs[slot].index.ifds[preloaded[slot].ifd_idx];
                        let (scol, srow) = slot_ifd.crs_to_pixel.forward(sx, sy);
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
                    if out.len() >= MAX_SKETCH_SAMPLES {
                        return Ok(out);
                    }
                }
            }
        }
    }
    Ok(out)
}


#[cfg(test)]
mod tests {
    use super::super::*;
    use super::{CoarseBlockSample, ExprProgram, OpenedCog, SpectralExpr};

    #[test]
    fn quantile_from_sorted_matches_linear_interpolation() {
        let vals = [0.0, 10.0, 20.0, 30.0, 40.0];
        assert!((quantile_from_sorted(&vals, 0.0) - 0.0).abs() < 1e-12);
        assert!((quantile_from_sorted(&vals, 25.0) - 10.0).abs() < 1e-12);
        assert!((quantile_from_sorted(&vals, 50.0) - 20.0).abs() < 1e-12);
        assert!((quantile_from_sorted(&vals, 100.0) - 40.0).abs() < 1e-12);
        assert!((quantile_from_sorted(&vals, 12.5) - 5.0).abs() < 1e-12);
    }

    #[test]
    fn quantile_empty_sketch_uses_fallback() {
        let (lo, hi) = range_from_sketch(&[], 2.0, 98.0, (0.0, 65535.0));
        assert_eq!((lo, hi), (0.0, 65535.0));
    }

    fn synthetic_cog(id: u64, samples_per_pixel: u16) -> Arc<OpenedCog> {
        use cogzilla_raster::SampleType;
        use cogzilla_tiff::{
            Affine2D, BlockLayout, ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta,
            PlanarConfig, Predictor,
        };

        let pixel_to_crs = Affine2D::from_gdal([0.0, 1.0, 0.0, 16.0, 0.0, -1.0]);
        let ifd = IfdMeta {
            width: 16,
            height: 16,
            tile_width: 16,
            tile_height: 16,
            tiles_across: 1,
            tiles_down: 1,
            samples_per_pixel,
            sample_type: SampleType::Uint8,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: vec![],
            is_stripped: false,
            layout: BlockLayout {
                tile_width: 16,
                tile_height: 16,
                sample_type: SampleType::Uint8,
                samples_per_pixel,
                planar_config: PlanarConfig::Chunky,
                compression: Compression::None,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: 1,
                extra_samples: vec![],
                jpeg_tables: None,
                is_stripped: false,
            },
            tile_offsets: vec![256].into_boxed_slice(),
            tile_byte_counts: vec![256].into_boxed_slice(),
            jpeg_tables: None,
            pixel_to_crs,
            crs_to_pixel: pixel_to_crs.invert().unwrap(),
            gcp_poly: None,
            mask_ifd: None,
        };
        let index = CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            main_ifd_offset: 8,
            ifd_offsets: vec![8],
            geo_keys: GeoKeys::default(),
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            color_map: None,
            scales: vec![1.0; usize::from(samples_per_pixel)],
            offsets: vec![0.0; usize::from(samples_per_pixel)],
            scales_f64: vec![1.0; usize::from(samples_per_pixel)],
            offsets_f64: vec![0.0; usize::from(samples_per_pixel)],
            band_descriptions: vec![],
            band_metadata: vec![],
            is_georeferenced: true,
            has_geo_transform: true,
            has_rpc: false,
            rpc: None,
            gcp_residual_px: None,
            ifds: vec![ifd].into(),
        };
        Arc::new(OpenedCog::from_index(id, "mem://auto_rescale_test.tif", index))
    }

    fn synthetic_empty_ifd_cog(id: u64) -> Arc<OpenedCog> {
        use cogzilla_tiff::{ByteOrder, CogIndex, GeoKeys};

        let index = CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            main_ifd_offset: 8,
            ifd_offsets: vec![],
            geo_keys: GeoKeys::default(),
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            color_map: None,
            scales: vec![],
            offsets: vec![],
            scales_f64: vec![],
            offsets_f64: vec![],
            band_descriptions: vec![],
            band_metadata: vec![],
            is_georeferenced: false,
            has_geo_transform: false,
            has_rpc: false,
            rpc: None,
            gcp_residual_px: None,
            ifds: Vec::new().into(),
        };
        Arc::new(OpenedCog::from_index(id, "mem://empty_ifd_test.tif", index))
    }

    fn empty_preloaded(ifd_idx: usize) -> CoarseBlockSample {
        CoarseBlockSample {
            ifd_idx,
            tile_coords: Vec::new(),
            planar: false,
            planes: Vec::new(),
            tiles: Vec::new(),
        }
    }

    #[test]
    fn auto_channel_cache_key_separates_none_and_some_zero_nodata() {
        let ch = AutoChannel::Band {
            stack_band_1based: 1,
            fallback: (0.0, 255.0),
            cache_tag: "b1".into(),
        };
        let k_none = ch.cache_key("sig", false, None);
        let k_zero = ch.cache_key("sig", false, Some(0.0));
        assert_ne!(k_none, k_zero);

        let sp = AutoChannel::Spectral2 {
            expr: SpectralExpr::NormalizedDiff,
            bands: [1, 2],
            fallback: (-1.0, 1.0),
        };
        assert_ne!(
            sp.cache_key("sig", true, None),
            sp.cache_key("sig", true, Some(0.0))
        );
    }

    #[test]
    fn resolve_stack_slot_empty_cogs_returns_err() {
        let err = resolve_stack_slot(1, &[], None).expect_err("empty cogs must return Err");
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[test]
    fn sample_channel_from_preloaded_empty_cogs_and_oob_preloaded_return_err() {
        let band_ch = AutoChannel::Band {
            stack_band_1based: 1,
            fallback: (0.0, 255.0),
            cache_tag: "b1".into(),
        };
        // Empty cogs
        assert!(matches!(
            sample_channel_from_preloaded(&band_ch, &[], None, &[], false),
            Err(TilerError::BadRequest(_))
        ));

        // 1 COG, empty preloaded
        let c1 = synthetic_cog(1, 1);
        assert!(matches!(
            sample_channel_from_preloaded(&band_ch, &[Arc::clone(&c1)], None, &[], false),
            Err(TilerError::BadRequest(_))
        ));

        // 2 COGs, slot 1 out of bounds in preloaded (len 1)
        let c2 = synthetic_cog(2, 1);
        let band2_ch = AutoChannel::Band {
            stack_band_1based: 2,
            fallback: (0.0, 255.0),
            cache_tag: "b2".into(),
        };
        assert!(matches!(
            sample_channel_from_preloaded(
                &band2_ch,
                &[Arc::clone(&c1), Arc::clone(&c2)],
                None,
                &[empty_preloaded(0)],
                false,
            ),
            Err(TilerError::BadRequest(_))
        ));

        // Multi-band spectral channel with OOB preloaded
        let sp_ch = AutoChannel::Spectral2 {
            expr: SpectralExpr::NormalizedDiff,
            bands: [1, 2],
            fallback: (-1.0, 1.0),
        };
        assert!(matches!(
            sample_channel_from_preloaded(
                &sp_ch,
                &[Arc::clone(&c1), Arc::clone(&c2)],
                None,
                &[empty_preloaded(0)],
                false,
            ),
            Err(TilerError::BadRequest(_))
        ));

        // Constant expression (empty used_bands) with empty cogs and with empty preloaded
        let const_prog = ExprProgram::compile("42").unwrap();
        let const_ch = AutoChannel::Expr {
            raw: "42".into(),
            prog: const_prog,
            fallback: (0.0, 100.0),
        };
        assert!(matches!(
            sample_channel_from_preloaded(&const_ch, &[], None, &[], false),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            sample_channel_from_preloaded(&const_ch, &[Arc::clone(&c1)], None, &[], false),
            Err(TilerError::BadRequest(_))
        ));
    }

    #[test]
    fn empty_ifd_cog_and_oob_sample_ifd_idx_return_err() {
        let c1 = synthetic_cog(1, 2);
        let empty = synthetic_empty_ifd_cog(2);

        // Empty-IFD COG in resolve_stack_slot (single-COG and multi-COG branches)
        assert!(matches!(
            resolve_stack_slot(1, &[Arc::clone(&empty)], None),
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            resolve_stack_slot(2, &[Arc::clone(&c1), Arc::clone(&empty)], None),
            Err(TilerError::BadRequest(_))
        ));

        // Out-of-bounds sample.ifd_idx (1 on a 1-IFD COG) across Band, Spectral2, and constant Expr
        let band_ch = AutoChannel::Band {
            stack_band_1based: 1,
            fallback: (0.0, 255.0),
            cache_tag: "b1".into(),
        };
        assert!(matches!(
            sample_channel_from_preloaded(
                &band_ch,
                &[Arc::clone(&c1)],
                None,
                &[empty_preloaded(1)],
                false,
            ),
            Err(TilerError::BadRequest(_))
        ));

        let sp_ch = AutoChannel::Spectral2 {
            expr: SpectralExpr::NormalizedDiff,
            bands: [1, 2],
            fallback: (-1.0, 1.0),
        };
        assert!(matches!(
            sample_channel_from_preloaded(
                &sp_ch,
                &[Arc::clone(&c1)],
                None,
                &[empty_preloaded(1)],
                false,
            ),
            Err(TilerError::BadRequest(_))
        ));

        let const_prog = ExprProgram::compile("42").unwrap();
        let const_ch = AutoChannel::Expr {
            raw: "42".into(),
            prog: const_prog,
            fallback: (0.0, 100.0),
        };
        assert!(matches!(
            sample_channel_from_preloaded(
                &const_ch,
                &[Arc::clone(&c1)],
                None,
                &[empty_preloaded(1)],
                false,
            ),
            Err(TilerError::BadRequest(_))
        ));
    }

    #[test]
    fn auto_channel_band_cache_key_discriminates_stack_band_even_with_same_tag() {
        let b1 = AutoChannel::Band {
            stack_band_1based: 1,
            fallback: (0.0, 255.0),
            cache_tag: String::new(),
        };
        let b2 = AutoChannel::Band {
            stack_band_1based: 2,
            fallback: (0.0, 255.0),
            cache_tag: String::new(),
        };
        assert_ne!(b1.cache_key("sig", false, None), b2.cache_key("sig", false, None));
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn singleflight_16_way_coalesces_to_one_sample_call() {
        use std::sync::atomic::{AtomicU64, Ordering};

        let cache = Arc::new(AutoRescaleCache::new());
        let calls = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let c = Arc::clone(&cache);
            let n = Arc::clone(&calls);
            handles.push(tokio::spawn(async move {
                c.get_or_sample("k1".into(), || async move {
                    n.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                    Ok(vec![100.0, 0.0, 50.0, f64::NAN])
                })
                .await
                .unwrap()
            }));
        }
        for h in handles {
            let sk = h.await.unwrap();
            assert_eq!(&*sk, &[0.0, 50.0, 100.0]);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
