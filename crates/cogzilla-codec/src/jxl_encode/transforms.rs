//! Modular transforms: palette, YCoCg-R, reference-band subtraction, and visual prequantization.

use super::*;

pub(super) struct ChannelPlane {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) samples: Vec<i32>,
}

/// Total IEEE-754 / integer monotone ordering key so sorted `Palette` entries form a smooth
/// monotonic curve (`-Inf < -finite < -0.0 < +0.0 < +finite < +Inf < NaNs`).
#[inline]
pub(super) fn monotone_sort_key(raw: i32, bit_depth: JxlBitDepth) -> u64 {
    match bit_depth {
        JxlBitDepth::Float32 => {
            let bits = raw as u32;
            let is_nan = (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0;
            if is_nan {
                // Place all distinct NaNs at the very end, ordered deterministically by bit pattern.
                0x1_0000_0000u64 | u64::from(bits)
            } else if (bits & 0x8000_0000) != 0 {
                u64::from(!bits)
            } else {
                u64::from(bits ^ 0x8000_0000)
            }
        }
        JxlBitDepth::Float16 => {
            let bits = (raw as u32) & 0xFFFF;
            let is_nan = (bits & 0x7C00) == 0x7C00 && (bits & 0x03FF) != 0;
            if is_nan {
                0x1_0000_0000u64 | u64::from(bits)
            } else if (bits & 0x8000) != 0 {
                u64::from((!bits) & 0xFFFF)
            } else {
                u64::from(bits ^ 0x8000)
            }
        }
        JxlBitDepth::Uint8 | JxlBitDepth::Uint12 | JxlBitDepth::Uint16 => {
            (i64::from(raw) - i64::from(i32::MIN)) as u64
        }
    }
}

/// Attempt a 1-channel lossless `Palette` transform when the distinct value count `D` is small
/// enough and its estimated bit cost beats direct spatial prediction.
pub(super) fn try_single_channel_palette(
    plane: &[i32],
    width: u32,
    height: u32,
    bit_depth: JxlBitDepth,
) -> Option<(SubimageTransform, Vec<ChannelPlane>)> {
    let npix = plane.len();
    if npix < 64 {
        return None;
    }
    // ISO/IEC 18181-1 `Palette.nb_colours` supports up to `5376 + 65535 = 70_911`.
    let max_pal = if bit_depth == JxlBitDepth::Float32 {
        npix.clamp(2, 70_911)
    } else if bit_depth == JxlBitDepth::Uint8 {
        64.min(npix / 4)
    } else {
        (npix / 2).clamp(2, 16_384)
    };
    if max_pal < 2 {
        return None;
    }

    // Fast open-addressed hash table (power-of-two size >= 2 * max_pal).
    let cap = (max_pal * 2 + 1).next_power_of_two();
    let mask = cap - 1;
    const EMPTY: u32 = u32::MAX;
    let mut slot_idx = vec![EMPTY; cap];
    let mut keys = Vec::with_capacity(max_pal.min(1024));

    for &v in plane {
        let ku = v as u32;
        let mut h = (ku.wrapping_mul(0x9E37_79B1)) as usize & mask;
        loop {
            let entry = slot_idx[h];
            if entry == EMPTY {
                if keys.len() >= max_pal {
                    return None;
                }
                slot_idx[h] = keys.len() as u32;
                keys.push(v);
                break;
            }
            if keys[entry as usize] == v {
                break;
            }
            h = (h + 1) & mask;
        }
    }

    let d = keys.len();
    if d < 2 {
        // Constant plane: direct single-symbol leaf encodes in ~25 bytes without Palette header.
        return None;
    }

    keys.sort_unstable_by_key(|&v| monotone_sort_key(v, bit_depth));

    // Rebuild hash map -> sorted rank `0..d`.
    slot_idx.fill(EMPTY);
    for (rank, &v) in keys.iter().enumerate() {
        let mut h = ((v as u32).wrapping_mul(0x9E37_79B1)) as usize & mask;
        while slot_idx[h] != EMPTY {
            h = (h + 1) & mask;
        }
        slot_idx[h] = rank as u32;
    }

    let mut indices = Vec::with_capacity(npix);
    for &v in plane {
        let mut h = ((v as u32).wrapping_mul(0x9E37_79B1)) as usize & mask;
        loop {
            let rank = slot_idx[h];
            if keys[rank as usize] == v {
                indices.push(rank as i32);
                break;
            }
            h = (h + 1) & mask;
        }
    }

    // Estimate bit cost: Palette deltas (after power-of-two trailing-zero shift) + 2D index
    // gradient residuals vs direct 2D residuals.
    let pal_tz = channel_trailing_zeros(&keys);
    let mut pal_bits: u64 = 128; // transform header overhead
    let mut prev = 0i32;
    for &k in &keys {
        let diff = k.wrapping_sub(prev) >> pal_tz;
        pal_bits += residual_bit_cost(diff);
        prev = k;
    }
    let raw_idx_bits = estimate_plane_grad_bits(&indices, width, height);
    // Account for `SelfCorrecting` Weighted Predictor beating `ClampedGradient` on the integer
    // index grid (`planes[1]`), especially vs raw `Float32` where WP is unavailable.
    let idx_bits = if bit_depth == JxlBitDepth::Float32 {
        (raw_idx_bits * 86) / 100
    } else {
        raw_idx_bits
    };
    let direct_bits = estimate_plane_grad_bits(plane, width, height);

    if pal_bits + idx_bits >= (direct_bits * 97) / 100 {
        return None;
    }

    Some((
        SubimageTransform::Palette {
            num_c: 1,
            nb_colours: d as u32,
        },
        vec![
            ChannelPlane {
                width: d as u32,
                height: 1,
                samples: keys,
            },
            ChannelPlane {
                width,
                height,
                samples: indices,
            },
        ],
    ))
}

/// Attempt a 3- or 4-channel lossless `Palette` transform (`D <= 256` distinct pixel tuples,
/// e.g. categorical rasters, colormapped PNG-style tiles, contour/vector overlays).
pub(super) fn try_multichannel_u8_palette(
    channels: &[Vec<i32>],
    width: u32,
    height: u32,
) -> Option<(SubimageTransform, Vec<ChannelPlane>)> {
    let num_c = channels.len();
    if !matches!(num_c, 3 | 4) {
        return None;
    }
    let npix = channels[0].len();
    if npix < 64 {
        return None;
    }
    const MAX_COLORS: usize = 256;
    const CAP: usize = 1024;
    const MASK: usize = CAP - 1;
    const EMPTY: u16 = u16::MAX;

    let mut slot_idx = [EMPTY; CAP];
    let mut slot_key = [0u32; CAP];
    let mut tuples: Vec<[u8; 4]> = Vec::with_capacity(64);

    let c0 = &channels[0];
    let c1 = &channels[1];
    let c2 = &channels[2];
    let c3 = channels.get(3);

    for i in 0..npix {
        let a = c3.map_or(255u8, |v| v[i] as u8);
        let packed = (u32::from(c0[i] as u8))
            | (u32::from(c1[i] as u8) << 8)
            | (u32::from(c2[i] as u8) << 16)
            | (u32::from(a) << 24);
        let mut h = (packed.wrapping_mul(0x9E37_79B1) >> 22) as usize & MASK;
        loop {
            let entry = slot_idx[h];
            if entry == EMPTY {
                if tuples.len() >= MAX_COLORS {
                    return None;
                }
                slot_idx[h] = tuples.len() as u16;
                slot_key[h] = packed;
                tuples.push([c0[i] as u8, c1[i] as u8, c2[i] as u8, a]);
                break;
            }
            if slot_key[h] == packed {
                break;
            }
            h = (h + 1) & MASK;
        }
    }

    let d = tuples.len();
    if d < 2 {
        return None;
    }

    // Sort palette entries by (A, Luma, Co, Cg) for smooth palette deltas and spatial indices.
    tuples.sort_unstable_by_key(|&[r, g, b, a]| {
        let luma = (u16::from(r) + 2 * u16::from(g) + u16::from(b)) >> 2;
        (a, luma, r, b)
    });

    slot_idx.fill(EMPTY);
    for (rank, &[r, g, b, a]) in tuples.iter().enumerate() {
        let packed =
            u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16) | (u32::from(a) << 24);
        let mut h = (packed.wrapping_mul(0x9E37_79B1) >> 22) as usize & MASK;
        while slot_idx[h] != EMPTY {
            h = (h + 1) & MASK;
        }
        slot_idx[h] = rank as u16;
        slot_key[h] = packed;
    }

    let mut indices = Vec::with_capacity(npix);
    for i in 0..npix {
        let a = c3.map_or(255u8, |v| v[i] as u8);
        let packed = (u32::from(c0[i] as u8))
            | (u32::from(c1[i] as u8) << 8)
            | (u32::from(c2[i] as u8) << 16)
            | (u32::from(a) << 24);
        let mut h = (packed.wrapping_mul(0x9E37_79B1) >> 22) as usize & MASK;
        while slot_key[h] != packed {
            h = (h + 1) & MASK;
        }
        indices.push(i32::from(slot_idx[h]));
    }

    let mut pal_samples = Vec::with_capacity(d * num_c);
    let mut pal_bits: u64 = 160;
    for comp in 0..num_c {
        let mut prev = 0i32;
        for tup in &tuples {
            let v = i32::from(tup[comp]);
            pal_samples.push(v);
            pal_bits += residual_bit_cost(v - prev);
            prev = v;
        }
    }

    let idx_bits = estimate_plane_grad_bits(&indices, width, height);
    let direct_bits: u64 = channels
        .iter()
        .map(|ch| estimate_plane_grad_bits(ch, width, height))
        .sum();
    if pal_bits + idx_bits >= (direct_bits * 92) / 100 {
        return None;
    }

    Some((
        SubimageTransform::Palette {
            num_c: num_c as u32,
            nb_colours: d as u32,
        },
        vec![
            ChannelPlane {
                width: d as u32,
                height: num_c as u32,
                samples: pal_samples,
            },
            ChannelPlane {
                width,
                height,
                samples: indices,
            },
        ],
    ))
}

/// Decide whether lossless `YCoCg-R` (`rct_type = 6`) beats identity RGB on the first 3 channels.
pub(super) fn should_use_ycocgr(channels: &[Vec<i32>], width: u32, height: u32) -> bool {
    if channels.len() < 3 {
        return false;
    }
    let w = width as usize;
    let h = height as usize;
    let step_y = (h / 16).max(1);
    let mut rgb_cost = 0u64;
    let mut ycocg_cost = 0u64;

    let r_ch = &channels[0];
    let g_ch = &channels[1];
    let b_ch = &channels[2];

    for y in (1..h).step_by(step_y) {
        let row = y * w;
        let prow = (y - 1) * w;
        for x in 1..w {
            let idx = row + x;
            let w_idx = row + x - 1;
            let n_idx = prow + x;
            let nw_idx = prow + x - 1;

            for ch in [r_ch, g_ch, b_ch] {
                let pred = grad_i32(ch[n_idx], ch[w_idx], ch[nw_idx]);
                rgb_cost += residual_bit_cost(ch[idx].wrapping_sub(pred));
            }

            let (y0, co0, cg0) = forward_ycocgr_pixel(r_ch[idx], g_ch[idx], b_ch[idx]);
            let (yw, cow, cgw) = forward_ycocgr_pixel(r_ch[w_idx], g_ch[w_idx], b_ch[w_idx]);
            let (yn, con, cgn) = forward_ycocgr_pixel(r_ch[n_idx], g_ch[n_idx], b_ch[n_idx]);
            let (ynw, conw, cgnw) = forward_ycocgr_pixel(r_ch[nw_idx], g_ch[nw_idx], b_ch[nw_idx]);

            ycocg_cost += residual_bit_cost(y0 - grad_i32(yn, yw, ynw));
            ycocg_cost += residual_bit_cost(co0 - grad_i32(con, cow, conw));
            ycocg_cost += residual_bit_cost(cg0 - grad_i32(cgn, cgw, cgnw));
        }
    }
    if h <= 1 || w <= 1 {
        // Fallback 1D check on tiny 1xN / Nx1 strips
        for i in 1..r_ch.len() {
            rgb_cost += residual_bit_cost(r_ch[i] - r_ch[i - 1])
                + residual_bit_cost(g_ch[i] - g_ch[i - 1])
                + residual_bit_cost(b_ch[i] - b_ch[i - 1]);
            let (y0, co0, cg0) = forward_ycocgr_pixel(r_ch[i], g_ch[i], b_ch[i]);
            let (y1, co1, cg1) = forward_ycocgr_pixel(r_ch[i - 1], g_ch[i - 1], b_ch[i - 1]);
            ycocg_cost += residual_bit_cost(y0 - y1)
                + residual_bit_cost(co0 - co1)
                + residual_bit_cost(cg0 - cg1);
        }
    }
    ycocg_cost < rgb_cost
}

/// Forward `YCoCg-R` matching `jxl-modular/src/transform/rct.rs:164-169`:
/// Inverse in `jxl-oxide`:
/// `tmp = a - (c >> 1); e = c + tmp; f = tmp - (b >> 1); d = f + b;`
/// where `(d, e, f) = (R, G, B)` and `(a, b, c) = (Y, Co, Cg)`.
#[inline(always)]
pub(super) const fn forward_ycocgr_pixel(r: i32, g: i32, b: i32) -> (i32, i32, i32) {
    let co = r - b;
    let tmp = b + (co >> 1);
    let cg = g - tmp;
    let y = tmp + (cg >> 1);
    (y, co, cg)
}

/// Decide whether subtracting reference band `ref_ch` from `target_ch` (`Rct { rct_type: 1 }`)
/// lowers 2D `Gradient` residual cost by at least 3%.
pub(super) fn should_subtract_ref_band(
    target_ch: &[i32],
    ref_ch: &[i32],
    width: u32,
    height: u32,
) -> bool {
    let w = width as usize;
    let h = height as usize;
    if w < 2 || h < 2 {
        return false;
    }
    let step_y = (h / 16).max(1);
    let mut raw_cost = 0u64;
    let mut diff_cost = 0u64;
    for y in (1..h).step_by(step_y) {
        let row = y * w;
        let prow = (y - 1) * w;
        for x in 1..w {
            let idx = row + x;
            let w_idx = row + x - 1;
            let n_idx = prow + x;
            let nw_idx = prow + x - 1;

            let raw_pred = grad_i32(target_ch[n_idx], target_ch[w_idx], target_ch[nw_idx]);
            raw_cost += residual_bit_cost(target_ch[idx].wrapping_sub(raw_pred));

            let d0 = target_ch[idx].wrapping_sub(ref_ch[idx]);
            let dw = target_ch[w_idx].wrapping_sub(ref_ch[w_idx]);
            let dn = target_ch[n_idx].wrapping_sub(ref_ch[n_idx]);
            let dnw = target_ch[nw_idx].wrapping_sub(ref_ch[nw_idx]);
            diff_cost += residual_bit_cost(d0.wrapping_sub(grad_i32(dn, dw, dnw)));
        }
    }
    diff_cost * 100 < raw_cost * 97
}

#[inline(always)]
pub(super) fn quant_deadzone_snap(val: i32, pred: i32, step: i32, dead: i32) -> i32 {
    let diff = val - pred;
    if diff.abs() <= dead {
        pred
    } else if diff > 0 {
        pred + ((diff + (step >> 1)) / step) * step
    } else {
        pred - (((-diff) + (step >> 1)) / step) * step
    }
}

/// Drift-free causal 2D near-lossless pre-filter for 8-bit visual color channels (`q_step > 1`).
///
/// Guarantees:
/// - Every pixel's reconstructed RGB/luma stays strictly within `±(q_step / 2)` of the input
///   and inside `0..=255`.
/// - Straight-alpha transparent pixels (`a == 0`) remain bit-exact `0` (`RGB == 0`), avoiding
///   any transparent-boundary residual bleed while preserving lossless alpha and full downstream
///   `Palette` / `YCoCg-R` / `SelfCorrecting` / `LZ77` / `rANS` compression.
pub(super) fn prequantize_visual_u8_channels(
    raw_channels: &[Vec<i32>],
    width: u32,
    height: u32,
    color_channels: usize,
    has_alpha: bool,
    q_step: u32,
) -> Vec<Vec<i32>> {
    let npix = (width as usize) * (height as usize);
    let step = (q_step as i32).max(2);
    let max_err = (step / 2).max(1);
    let alpha = has_alpha.then(|| raw_channels[raw_channels.len() - 1].as_slice());

    let mut out = raw_channels.to_vec();
    if color_channels >= 3
        && raw_channels.len() >= 3
        && should_use_ycocgr(raw_channels, width, height)
    {
        let step_c = (step * 3) / 2;
        let dead_c = (step_c / 2).max(max_err);
        let mut st_y = ChannelPredictorState::new(width, false);
        let mut st_co = ChannelPredictorState::new(width, false);
        let mut st_cg = ChannelPredictorState::new(width, false);

        for idx in 0..npix {
            let (py, _) = st_y.step_properties(0);
            let (pco, _) = st_co.step_properties(1);
            let (pcg, _) = st_cg.step_properties(2);
            let pred_y = st_y.predict(PredictorId::Gradient, None);
            let pred_co = st_co.predict(PredictorId::Gradient, None);
            let pred_cg = st_cg.predict(PredictorId::Gradient, None);

            let (rq, gq, bq) = if alpha.is_some_and(|a| a[idx] == 0) {
                (0, 0, 0)
            } else {
                let r = raw_channels[0][idx];
                let g = raw_channels[1][idx];
                let b = raw_channels[2][idx];
                let (yt, cot, cgt) = forward_ycocgr_pixel(r, g, b);
                let yq = quant_deadzone_snap(yt, pred_y, step, max_err);
                let coq = quant_deadzone_snap(cot, pred_co, step_c, dead_c);
                let cgq = quant_deadzone_snap(cgt, pred_cg, step_c, dead_c);
                let tmp = yq - (cgq >> 1);
                let gi = cgq + tmp;
                let bi = tmp - (coq >> 1);
                let ri = bi + coq;
                (
                    ri.clamp((r - max_err).max(0), (r + max_err).min(255)),
                    gi.clamp((g - max_err).max(0), (g + max_err).min(255)),
                    bi.clamp((b - max_err).max(0), (b + max_err).min(255)),
                )
            };
            out[0][idx] = rq;
            out[1][idx] = gq;
            out[2][idx] = bq;
            let (yr, cor, cgr) = forward_ycocgr_pixel(rq, gq, bq);
            st_y.record(py[9], None, yr);
            st_co.record(pco[9], None, cor);
            st_cg.record(pcg[9], None, cgr);
        }
    } else {
        for (ch_idx, ch_out) in out.iter_mut().enumerate().take(color_channels) {
            let mut st = ChannelPredictorState::new(width, false);
            for (idx, slot) in ch_out.iter_mut().enumerate() {
                let (p, _) = st.step_properties(ch_idx as u32);
                let pred = st.predict(PredictorId::Gradient, None);
                let vq = if alpha.is_some_and(|a| a[idx] == 0) {
                    0
                } else {
                    let v = *slot;
                    quant_deadzone_snap(v, pred, step, max_err)
                        .clamp((v - max_err).max(0), (v + max_err).min(255))
                };
                *slot = vq;
                st.record(p[9], None, vq);
            }
        }
    }
    out
}
