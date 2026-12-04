fn sample_checked(band: u32, x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(params.src_w) || y >= i32(params.src_h)) {
        return nan_f32();
    }
    return bands_slab[band * params.band_stride + u32(y) * params.src_stride + u32(x)];
}

fn sample_bilinear_raw(band: u32, u: f32, v: f32) -> f32 {
    let x0_f = floor(u);
    let y0_f = floor(v);
    let x0 = i32(x0_f);
    let y0 = i32(y0_f);
    let fx = u - x0_f;
    let fy = v - y0_f;

    let v00 = sample_checked(band, x0, y0);
    let v10 = sample_checked(band, x0 + 1, y0);
    let v01 = sample_checked(band, x0, y0 + 1);
    let v11 = sample_checked(band, x0 + 1, y0 + 1);

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let w_lim = i32(params.src_w);
    let h_lim = i32(params.src_h);
    let in0x = x0 >= 0 && x0 < w_lim;
    let in1x = x0 + 1 >= 0 && x0 + 1 < w_lim;
    let in0y = y0 >= 0 && y0 < h_lim;
    let in1y = y0 + 1 >= 0 && y0 + 1 < h_lim;

    var sum = 0.0;
    var wsum = 0.0;
    var wtot = 0.0;
    if (in0x && in0y) { wtot += w00; if (!is_nan_f32(v00)) { sum += v00 * w00; wsum += w00; } }
    if (in1x && in0y) { wtot += w10; if (!is_nan_f32(v10)) { sum += v10 * w10; wsum += w10; } }
    if (in0x && in1y) { wtot += w01; if (!is_nan_f32(v01)) { sum += v01 * w01; wsum += w01; } }
    if (in1x && in1y) { wtot += w11; if (!is_nan_f32(v11)) { sum += v11 * w11; wsum += w11; } }

    if (wsum >= 0.5 * wtot && wsum > 1e-6) {
        return sum / wsum;
    }
    return nan_f32();
}

fn sample_cubic(band: u32, u: f32, v: f32) -> f32 {
    if (!in_sample_extent(u, v)) {
        return nan_f32();
    }
    let x0_f = floor(u);
    let y0_f = floor(v);
    let x0 = i32(x0_f);
    let y0 = i32(y0_f);
    let wx = cubic_weights(u - x0_f);
    let wy = cubic_weights(v - y0_f);

    var acc = 0.0;
    for (var j: i32 = 0; j < 4; j = j + 1) {
        let ry = y0 + j - 1;
        var row_acc = 0.0;
        for (var i: i32 = 0; i < 4; i = i + 1) {
            let s = sample_checked(band, x0 + i - 1, ry);
            if (is_nan_f32(s)) {
                return sample_bilinear_raw(band, u, v);
            }
            row_acc += s * wx[i];
        }
        acc += row_acc * wy[j];
    }
    return acc;
}

fn sample_lanczos3(band: u32, u: f32, v: f32) -> f32 {
    if (!in_sample_extent(u, v)) {
        return nan_f32();
    }
    let x0_f = floor(u);
    let y0_f = floor(v);
    let x0 = i32(x0_f);
    let y0 = i32(y0_f);
    let fx = u - x0_f;
    let fy = v - y0_f;

    var wx: array<f32, 6>;
    var wy: array<f32, 6>;
    for (var k: i32 = 0; k < 6; k = k + 1) {
        let d = f32(k - 2);
        wx[k] = lanczos3_weight(d - fx);
        wy[k] = lanczos3_weight(d - fy);
    }

    var sum = 0.0;
    var wsum = 0.0;
    for (var j: i32 = 0; j < 6; j = j + 1) {
        let ry = y0 + j - 2;
        let wyj = wy[j];
        for (var i: i32 = 0; i < 6; i = i + 1) {
            let s = sample_checked(band, x0 + i - 2, ry);
            if (!is_nan_f32(s)) {
                let w = wx[i] * wyj;
                sum += s * w;
                wsum += w;
            }
        }
    }

    if (wsum >= 0.5) {
        return sum / wsum;
    }
    return sample_bilinear_raw(band, u, v);
}

fn sample_band(band: u32, u: f32, v: f32) -> f32 {
    if (params.resample_mode == 0u) {
        if (!in_sample_extent(u, v)) {
            return nan_f32();
        }
        return sample_bilinear_raw(band, u, v);
    } else if (params.resample_mode == 1u) {
        return sample_cubic(band, u, v);
    } else if (params.resample_mode == 3u) {
        if (!in_sample_extent(u, v)) {
            return nan_f32();
        }
        return sample_checked(band, i32(floor(u + 0.5)), i32(floor(v + 0.5)));
    } else {
        return sample_lanczos3(band, u, v);
    }
}

/// Evaluate widened GDAL convolution on a single band of a multiband slab for `(sx, sy) in [1.0, 4.0]`
/// (host dispatch declines scales `> 4.0` to CPU; `min(s, 4.0)` is a defensive bounds guard for
/// `wx_buf: array<f32, 32>`).
fn sample_widened_band_pass(band: u32, mode: u32, u: f32, v: f32, sx: f32, sy: f32) -> vec2<f32> {
    let sx_c = min(sx, 4.0);
    let sy_c = min(sy, 4.0);
    let r = conv_kernel_radius(mode);
    let rx = r * sx_c;
    let ry = r * sy_c;
    let inv_sx = 1.0 / sx_c;
    let inv_sy = 1.0 / sy_c;
    let x0 = i32(floor(u - rx)) + 1;
    let x1 = i32(ceil(u + rx)) - 1;
    let y0 = i32(floor(v - ry)) + 1;
    let y1 = i32(ceil(v + ry)) - 1;
    let w_lim = i32(params.src_w);
    let h_lim = i32(params.src_h);
    let b_off = band * params.band_stride;

    var wx_buf: array<f32, 32>;
    let x_lo = max(x0, 0);
    let x_hi = min(x1, min(w_lim - 1, x_lo + 31));
    var wxs = 0.0;
    var in_wx = 0.0;
    for (var x: i32 = x0; x <= x1; x = x + 1) {
        let wx = conv_kernel_weight(mode, (f32(x) - u) * inv_sx);
        wxs += wx;
        if (x >= x_lo && x <= x_hi) {
            in_wx += wx;
            wx_buf[u32(x - x_lo)] = wx;
        }
    }

    var wys = 0.0;
    var in_wy = 0.0;
    var sum = 0.0;
    var wsum = 0.0;
    for (var y: i32 = y0; y <= y1; y = y + 1) {
        let wy = conv_kernel_weight(mode, (f32(y) - v) * inv_sy);
        wys += wy;
        if (y < 0 || y >= h_lim) {
            continue;
        }
        in_wy += wy;
        let row_off = b_off + u32(y) * params.src_stride;
        var rs = 0.0;
        var rw = 0.0;
        for (var x: i32 = x_lo; x <= x_hi; x = x + 1) {
            let s = bands_slab[row_off + u32(x)];
            if (!is_nan_f32(s)) {
                let wx = wx_buf[u32(x - x_lo)];
                rs += s * wx;
                rw += wx;
            }
        }
        sum += rs * wy;
        wsum += rw * wy;
    }

    let wtot = wxs * wys;
    let in_wtot = in_wx * in_wy;
    if (mode == 0u) {
        if (wsum >= 0.5 * in_wtot && wsum > 1e-6) {
            return vec2<f32>(sum / wsum, 1.0);
        }
        return vec2<f32>(nan_f32(), 1.0);
    }
    if (wsum >= 0.5 * wtot && wsum > 1e-6) {
        return vec2<f32>(sum / wsum, 1.0);
    }
    return vec2<f32>(nan_f32(), 0.0);
}

fn sample_widened_band(band: u32, mode: u32, u: f32, v: f32, sx: f32, sy: f32) -> f32 {
    if (!in_sample_extent(u, v)) {
        return nan_f32();
    }
    if (mode == 3u) {
        return sample_checked(band, i32(floor(u + 0.5)), i32(floor(v + 0.5)));
    }
    let res = sample_widened_band_pass(band, mode, u, v, sx, sy);
    if (res.y > 0.5) {
        return res.x;
    }
    return sample_widened_band_pass(band, 0u, u, v, sx, sy).x;
}

/// Fused 3-band RGB widened sampler: precomputes 1D horizontal weights once per pixel into
/// `wx_buf` and accumulates R, G, B simultaneously in registers.
fn sample_widened_rgb(mode: u32, u: f32, v: f32, sx: f32, sy: f32) -> vec3<f32> {
    if (!in_sample_extent(u, v)) {
        return vec3<f32>(nan_f32(), nan_f32(), nan_f32());
    }
    if (mode == 3u) {
        let ix = i32(floor(u + 0.5));
        let iy = i32(floor(v + 0.5));
        return vec3<f32>(
            sample_checked(0u, ix, iy),
            sample_checked(1u, ix, iy),
            sample_checked(2u, ix, iy),
        );
    }
    let sx_c = min(sx, 4.0);
    let sy_c = min(sy, 4.0);
    let r = conv_kernel_radius(mode);
    let rx = r * sx_c;
    let ry = r * sy_c;
    let inv_sx = 1.0 / sx_c;
    let inv_sy = 1.0 / sy_c;
    let x0 = i32(floor(u - rx)) + 1;
    let x1 = i32(ceil(u + rx)) - 1;
    let y0 = i32(floor(v - ry)) + 1;
    let y1 = i32(ceil(v + ry)) - 1;
    let w_lim = i32(params.src_w);
    let h_lim = i32(params.src_h);
    let b1 = params.band_stride;
    let b2 = 2u * params.band_stride;

    var wx_buf: array<f32, 32>;
    let x_lo = max(x0, 0);
    let x_hi = min(x1, min(w_lim - 1, x_lo + 31));
    var wxs = 0.0;
    var in_wx = 0.0;
    for (var x: i32 = x0; x <= x1; x = x + 1) {
        let wx = conv_kernel_weight(mode, (f32(x) - u) * inv_sx);
        wxs += wx;
        if (x >= x_lo && x <= x_hi) {
            in_wx += wx;
            wx_buf[u32(x - x_lo)] = wx;
        }
    }

    var wys = 0.0;
    var in_wy = 0.0;
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var wsum = vec3<f32>(0.0, 0.0, 0.0);
    for (var y: i32 = y0; y <= y1; y = y + 1) {
        let wy = conv_kernel_weight(mode, (f32(y) - v) * inv_sy);
        wys += wy;
        if (y < 0 || y >= h_lim) {
            continue;
        }
        in_wy += wy;
        let row_off = u32(y) * params.src_stride;
        var rs = vec3<f32>(0.0, 0.0, 0.0);
        var rw = vec3<f32>(0.0, 0.0, 0.0);
        for (var x: i32 = x_lo; x <= x_hi; x = x + 1) {
            let wx = wx_buf[u32(x - x_lo)];
            let idx = row_off + u32(x);
            let s0 = bands_slab[idx];
            let s1 = bands_slab[b1 + idx];
            let s2 = bands_slab[b2 + idx];
            if (!is_nan_f32(s0)) { rs.x += s0 * wx; rw.x += wx; }
            if (!is_nan_f32(s1)) { rs.y += s1 * wx; rw.y += wx; }
            if (!is_nan_f32(s2)) { rs.z += s2 * wx; rw.z += wx; }
        }
        sum += rs * wy;
        wsum += rw * wy;
    }

    let wtot = wxs * wys;
    let in_wtot = in_wx * in_wy;
    var out = vec3<f32>(nan_f32(), nan_f32(), nan_f32());
    if (mode == 0u) {
        if (wsum.x >= 0.5 * in_wtot && wsum.x > 1e-6) { out.x = sum.x / wsum.x; }
        if (wsum.y >= 0.5 * in_wtot && wsum.y > 1e-6) { out.y = sum.y / wsum.y; }
        if (wsum.z >= 0.5 * in_wtot && wsum.z > 1e-6) { out.z = sum.z / wsum.z; }
        return out;
    }
    if (wsum.x >= 0.5 * wtot && wsum.x > 1e-6) { out.x = sum.x / wsum.x; } else { out.x = sample_widened_band_pass(0u, 0u, u, v, sx, sy).x; }
    if (wsum.y >= 0.5 * wtot && wsum.y > 1e-6) { out.y = sum.y / wsum.y; } else { out.y = sample_widened_band_pass(1u, 0u, u, v, sx, sy).x; }
    if (wsum.z >= 0.5 * wtot && wsum.z > 1e-6) { out.z = sum.z / wsum.z; } else { out.z = sample_widened_band_pass(2u, 0u, u, v, sx, sy).x; }
    return out;
}