struct MosaicParams {
    width: u32,
    height: u32,
    plane_stride: u32,
    num_scenes: u32,
    /// 0=First, 1=Highest, 2=Lowest, 3=Mean, 4=Median, 5=Stdev, 6=Count, 7=Percentile, 8=Iqr, 9=Medoid
    method: u32,
    /// For multi-band entries: element stride between band stacks (`num_scenes * plane_stride`, aligned for DirectBands).
    band_stride: u32,
    /// Normalized quantile `q` in `[0, 1]` for `method == 7u` (`Percentile`).
    quantile: f32,
    num_bands: u32,
    rescale_min: f32,
    rescale_max: f32,
    inv_range_255: f32,
    nodata_merged: u32,
    _pad3: f32,
    rescale_min_g: f32,
    rescale_max_g: f32,
    inv_range_255_g: f32,
    rescale_min_b: f32,
    rescale_max_b: f32,
    inv_range_255_b: f32,
    _pad4: f32,
}

@group(0) @binding(0) var<uniform> params: MosaicParams;
/// Stacked scene planes: scene s of band b at offset b * params.band_stride + s * params.plane_stride
@group(0) @binding(1) var<storage, read> scene_planes: array<f32>;
@group(0) @binding(2) var<storage, read> cmap_lut: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst_words: array<u32>;

fn interp_sorted_quantile(vals: ptr<function, array<f32, 32>>, count: u32, q: f32) -> f32 {
    if (count == 1u) {
        return (*vals)[0];
    }
    let pos = clamp(q, 0.0, 1.0) * f32(count - 1u);
    let lo = u32(floor(pos));
    let hi = min(u32(ceil(pos)), count - 1u);
    let frac = pos - f32(lo);
    let v_lo = (*vals)[lo];
    let v_hi = (*vals)[hi];
    // Sign-aware linear interpolation: avoids `(v_hi - v_lo)` overflow on opposite-sign extremes (e.g. ±3e38)
    // even under Metal fast-math (which rewrites `a*(1-t)+b*t` back into `a+t*(b-a)`).
    if ((v_lo < 0.0) == (v_hi < 0.0)) {
        return v_lo + frac * (v_hi - v_lo);
    }
    let half_lo = v_lo * 0.5;
    let half_hi = v_hi * 0.5;
    return 2.0 * (half_lo + frac * (half_hi - half_lo));
}

fn select_pixel_at(base_off: u32, px_idx: u32) -> f32 {
    let n = min(params.num_scenes, 32u);

    if (params.method == 0u) {
        // First
        for (var s: u32 = 0u; s < n; s = s + 1u) {
            let v = scene_planes[base_off + s * params.plane_stride + px_idx];
            if (!is_nan_f32(v)) {
                return v;
            }
        }
        return nan_f32();
    }

    if (params.method == 1u) {
        // Highest
        var best = -3.4028234e38;
        var count: u32 = 0u;
        for (var s: u32 = 0u; s < n; s = s + 1u) {
            let v = scene_planes[base_off + s * params.plane_stride + px_idx];
            if (!is_nan_f32(v)) {
                if (count == 0u || v > best) {
                    best = v;
                }
                count += 1u;
            }
        }
        return select(nan_f32(), best, count > 0u);
    }

    if (params.method == 2u) {
        // Lowest
        var best = 3.4028234e38;
        var count: u32 = 0u;
        for (var s: u32 = 0u; s < n; s = s + 1u) {
            let v = scene_planes[base_off + s * params.plane_stride + px_idx];
            if (!is_nan_f32(v)) {
                if (count == 0u || v < best) {
                    best = v;
                }
                count += 1u;
            }
        }
        return select(nan_f32(), best, count > 0u);
    }

    if (params.method == 3u) {
        // Mean: Welford online mean with per-term scaling so 4+ scenes near ±3.4e38 never overflow to Inf.
        var mean = 0.0;
        var inf_bits = 0u;
        var count: u32 = 0u;
        for (var s: u32 = 0u; s < n; s = s + 1u) {
            let v = scene_planes[base_off + s * params.plane_stride + px_idx];
            if (!is_nan_f32(v) && !is_finite_f32(v)) {
                let bits = bitcast<u32>(v);
                if (inf_bits != 0u && bits != inf_bits) { return nan_f32(); }
                inf_bits = bits;
            } else if (is_finite_f32(v)) {
                count += 1u;
                let inv_c = 1.0 / f32(count);
                mean = mean + (v * inv_c - mean * inv_c);
            }
        }
        if (inf_bits != 0u) { return bitcast<f32>(inf_bits); }
        return select(nan_f32(), mean, count > 0u);
    }

    if (params.method == 4u || params.method == 7u || params.method == 8u || params.method == 9u) {
        // Median / Percentile / IQR / 1-band Medoid (in-register insertion sort over up to 32 valid values)
        var vals: array<f32, 32>;
        var count: u32 = 0u;
        for (var s: u32 = 0u; s < n; s = s + 1u) {
            let v = scene_planes[base_off + s * params.plane_stride + px_idx];
            if (!is_nan_f32(v) && (params.method == 4u || is_finite_f32(v))) {
                var j = count;
                while (j > 0u && vals[j - 1u] > v) {
                    vals[j] = vals[j - 1u];
                    j -= 1u;
                }
                vals[j] = v;
                count += 1u;
            }
        }
        if (count == 0u) {
            return nan_f32();
        }
        if (params.method == 4u) {
            let mid = count >> 1u;
            if ((count & 1u) == 1u) {
                return vals[mid];
            }
            let a = vals[mid - 1u];
            let b = vals[mid];
            if (!is_finite_f32(a) || !is_finite_f32(b)) { return (a + b) * 0.5; }
            // Same-sign: `a + 0.5 * (b - a)` avoids Metal fast-math factoring `0.5*a + 0.5*b` into `0.5*(a+b)`.
            // Opposite-sign: `a + b` cannot overflow.
            if ((a < 0.0) == (b < 0.0)) {
                return a + 0.5 * (b - a);
            }
            return (a + b) * 0.5;
        }
        if (params.method == 7u) {
            return interp_sorted_quantile(&vals, count, params.quantile);
        }
        if (params.method == 8u) {
            // Symmetric quartiles: interpolate the two widths instead
            // of subtracting two independently rounded absolute values.
            let last = count - 1u;
            let i = last / 4u;
            let j = min(i + 1u, last);
            let frac = f32(last % 4u) * 0.25;
            let scale = moment_scale(max(abs(vals[i]), abs(vals[last - i])));
            let outer = vals[last - i] / scale - vals[i] / scale;
            let inner = vals[last - j] / scale - vals[j] / scale;
            return ((1.0 - frac) * outer + frac * inner) * scale;
        }
        // params.method == 9u (1-band Medoid): earliest original scene equal to a central order
        // statistic (exact tie-break without float-rounded median drift, #1684).
        let mid = count >> 1u;
        if ((count & 1u) == 1u) {
            return vals[mid];
        }
        let lo = vals[mid - 1u];
        let hi = vals[mid];
        for (var s: u32 = 0u; s < n; s = s + 1u) {
            let v = scene_planes[base_off + s * params.plane_stride + px_idx];
            if (is_finite_f32(v) && (v == lo || v == hi)) {
                return v;
            }
        }
        return lo;
    }

    if (params.method == 5u) {
        // Stdev (Welford's online algorithm for numerical stability in f32)
        var peak = 0.0;
        for (var s = 0u; s < n; s++) {
            let v = scene_planes[base_off + s * params.plane_stride + px_idx];
            if (is_finite_f32(v)) { peak = max(peak, abs(v)); }
        }
        let scale = moment_scale(peak);
        var anchor = 0.0;
        var mean = 0.0;
        var m2 = 0.0;
        var count: u32 = 0u;
        for (var s: u32 = 0u; s < n; s = s + 1u) {
            let v = scene_planes[base_off + s * params.plane_stride + px_idx];
            if (is_nan_f32(v)) { continue; }
            if (!is_finite_f32(v)) { return nan_f32(); }
            if (count == 0u) { anchor = v / scale; }
            let shifted = v / scale - anchor;
            count += 1u;
            let delta = shifted - mean;
            mean += delta / f32(count);
            let delta2 = shifted - mean;
            m2 += delta * delta2;
        }
        if (count == 0u) {
            return nan_f32();
        }
        return sqrt(max(m2 / f32(count), 0.0)) * scale;
    }

    if (params.method == 6u) {
        // Count
        var count: u32 = 0u;
        for (var s: u32 = 0u; s < n; s = s + 1u) {
            let v = scene_planes[base_off + s * params.plane_stride + px_idx];
            if (!is_nan_f32(v)) {
                count += 1u;
            }
        }
        return f32(count);
    }

    return nan_f32();
}

fn select_pixel(px_idx: u32) -> f32 {
    return select_pixel_at(0u, px_idx);
}

@compute @workgroup_size(16, 16, 1)
fn mosaic_select_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.width || py >= params.height) {
        return;
    }
    let idx = py * params.width + px;
    dst_words[idx] = bitcast<u32>(select_pixel(idx));
}

@compute @workgroup_size(16, 16, 1)
fn mosaic_select_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.width || py >= params.height) {
        return;
    }
    let idx = py * params.width + px;
    let val = select_pixel(idx);
    if (!is_finite_f32(val)) {
        dst_words[idx] = 0u;
    } else {
        let scaled = rescale_u8(val, params.rescale_min, params.rescale_max, params.inv_range_255);
        dst_words[idx] = cmap_lut[scaled];
    }
}

@compute @workgroup_size(16, 16, 1)
fn mosaic_select_indexed_u8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word_x = gid.x;
    let py = gid.y;
    let words_per_row = (params.width + 3u) / 4u;
    if (word_x >= words_per_row || py >= params.height) {
        return;
    }
    let base_x = word_x * 4u;
    let row_off = py * params.width;
    var packed: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let px = base_x + k;
        if (px < params.width) {
            let val = select_pixel(row_off + px);
            var idx: u32 = 0u;
            if (is_finite_f32(val)) {
                idx = quantize_nodata_indexed_u8(
                    val,
                    params.rescale_min,
                    params.rescale_max,
                    params.inv_range_255,
                    params.nodata_merged,
                );
            }
            packed = packed | ((idx & 0xffu) << (k * 8u));
        }
    }
    dst_words[py * words_per_row + word_x] = packed;
}

fn medoid_select_scene(px_idx: u32, nb: u32) -> i32 {
    let n = min(params.num_scenes, 32u);
    if (n == 0u || nb == 0u) {
        return -1;
    }
    // All-B-band validity: a scene participates in marginal medians and candidate selection
    // only when every band at this pixel is finite.
    var valid_mask: u32 = 0u;
    for (var s: u32 = 0u; s < n; s = s + 1u) {
        var all_ok = true;
        for (var b: u32 = 0u; b < nb; b = b + 1u) {
            let v = scene_planes[b * params.band_stride + s * params.plane_stride + px_idx];
            if (!is_finite_f32(v)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            valid_mask = valid_mask | (1u << s);
        }
    }
    if (valid_mask == 0u) {
        return -1;
    }
    var dists: array<f32, 32>;
    for (var s: u32 = 0u; s < n; s = s + 1u) {
        dists[s] = 0.0;
    }
    // Reuse a single 32-float sort register array across all B bands.
    var vals: array<f32, 32>;
    for (var b: u32 = 0u; b < nb; b = b + 1u) {
        let band_off = b * params.band_stride;
        var count: u32 = 0u;
        for (var s: u32 = 0u; s < n; s = s + 1u) {
            if ((valid_mask & (1u << s)) != 0u) {
                let v = scene_planes[band_off + s * params.plane_stride + px_idx];
                var j = count;
                while (j > 0u && vals[j - 1u] > v) {
                    vals[j] = vals[j - 1u];
                    j -= 1u;
                }
                vals[j] = v;
                count += 1u;
            }
        }
        let lo = vals[(count - 1u) / 2u];
        let hi = vals[count / 2u];
        for (var s: u32 = 0u; s < n; s = s + 1u) {
            if ((valid_mask & (1u << s)) != 0u) {
                let v = scene_planes[band_off + s * params.plane_stride + px_idx];
                // Expand (0.5*(v-lo) + 0.5*(v-hi))^2 so Metal fast-math cannot factor v - 0.5*(lo + hi).
                let d_lo = v - lo;
                let d_hi = v - hi;
                dists[s] = dists[s] + 0.25 * (d_lo * d_lo + 2.0 * d_lo * d_hi + d_hi * d_hi);
            }
        }
    }
    var best_d = 0.0;
    var best_s: u32 = 0u;
    var found = false;
    for (var s: u32 = 0u; s < n; s = s + 1u) {
        if ((valid_mask & (1u << s)) != 0u) {
            let d = dists[s];
            // Strict `<` ensures earliest scene in stack order wins exact distance ties.
            if (!found || d < best_d) {
                best_d = d;
                best_s = s;
                found = true;
            }
        }
    }
    return select(-1, i32(best_s), found);
}

@compute @workgroup_size(16, 16, 1)
fn mosaic_select_medoid_bands(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.width || py >= params.height) {
        return;
    }
    let idx = py * params.width + px;
    let nb = params.num_bands;
    let best_s = medoid_select_scene(idx, nb);
    if (best_s < 0) {
        let nan_bits = bitcast<u32>(nan_f32());
        for (var b: u32 = 0u; b < nb; b = b + 1u) {
            dst_words[b * params.plane_stride + idx] = nan_bits;
        }
        return;
    }
    let s = u32(best_s);
    for (var b: u32 = 0u; b < nb; b = b + 1u) {
        let v = scene_planes[b * params.band_stride + s * params.plane_stride + idx];
        dst_words[b * params.plane_stride + idx] = bitcast<u32>(v);
    }
}

@compute @workgroup_size(16, 16, 1)
fn mosaic_select_rgb_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.width || py >= params.height) {
        return;
    }
    let idx = py * params.width + px;
    if (params.method == 9u) {
        let best_s = medoid_select_scene(idx, 3u);
        if (best_s < 0) {
            dst_words[idx] = 0u;
            return;
        }
        let s = u32(best_s);
        let r = scene_planes[s * params.plane_stride + idx];
        let g = scene_planes[params.band_stride + s * params.plane_stride + idx];
        let b = scene_planes[2u * params.band_stride + s * params.plane_stride + idx];
        let r8 = rescale_u8(r, params.rescale_min, params.rescale_max, params.inv_range_255);
        let g8 = rescale_u8(g, params.rescale_min_g, params.rescale_max_g, params.inv_range_255_g);
        let b8 = rescale_u8(b, params.rescale_min_b, params.rescale_max_b, params.inv_range_255_b);
        dst_words[idx] = r8 | (g8 << 8u) | (b8 << 16u) | 0xff000000u;
        return;
    }
    let r = select_pixel_at(0u, idx);
    let g = select_pixel_at(params.band_stride, idx);
    let b = select_pixel_at(2u * params.band_stride, idx);
    let r_ok = is_finite_f32(r);
    let g_ok = is_finite_f32(g);
    let b_ok = is_finite_f32(b);
    if (!r_ok && !g_ok && !b_ok) {
        dst_words[idx] = 0u;
        return;
    }
    let r_val = select(0.0, r, r_ok);
    let g_val = select(0.0, g, g_ok);
    let b_val = select(0.0, b, b_ok);
    let r8 = rescale_u8(r_val, params.rescale_min, params.rescale_max, params.inv_range_255);
    let g8 = rescale_u8(g_val, params.rescale_min_g, params.rescale_max_g, params.inv_range_255_g);
    let b8 = rescale_u8(b_val, params.rescale_min_b, params.rescale_max_b, params.inv_range_255_b);
    dst_words[idx] = r8 | (g8 << 8u) | (b8 << 16u) | 0xff000000u;
}
