struct TerrainParams {
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    dst_w: u32,
    dst_h: u32,
    /// Resample mode: 0 = Bilinear, 1 = Cubic, 2 = Lanczos3
    resample_mode: u32,
    /// Algorithm: 0 = Hillshade, 1 = Slope, 2 = Aspect, 3 = Terrarium, 4 = TerrainRgb, 5 = MultidirectionalHillshade, 6 = ShadedRelief, 7 = Curvature, 8 = Tri, 9 = Roughness, 10 = Tpi(r=1), 11 = Svf, 12 = Openness, 13 = Shadows, 14 = Contours, 15 = Tpi(r=2..32)
    alg_mode: u32,
    /// Coordinate mode: 0 = Separable1D, 1 = Grid2D (17x17), 2 = Exact2D (dst_w * dst_h)
    coord_mode: u32,
    /// Inverse pixel sizes in the grid's own units (slope and aspect), or physical ground metres.
    inv_dx: f32,
    inv_dy: f32,
    z_factor: f32,
    sun_e: f32,
    sun_n: f32,
    sun_u: f32,
    rescale_min: f32,
    inv_range_255: f32,
    inv_range_254: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
    horizon_radius: u32,
    horizon_dirs: u32,
    penumbra_deg: f32,
    ambient_svf: f32,
    formula_flags: u32,
    saturation: f32,
    /// Algorithm sub-mode from DemAlgorithm::gpu_submode(): curvature kind (0..=4), openness kind (0/1), or normalize flag (0/1 for tri/roughness/tpi).
    alg_submode: u32,
    _pad5: u32,
}

@group(0) @binding(0) var<uniform> params: TerrainParams;
@group(0) @binding(1) var<storage, read> src_slab: array<f32>;
@group(0) @binding(2) var<storage, read> u_coords: array<f32>;
@group(0) @binding(3) var<storage, read> v_coords: array<f32>;
@group(0) @binding(4) var<storage, read> cmap_lut: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst_words: array<u32>;
@group(0) @binding(6) var<storage, read> aux_words: array<u32>;

const RAD_TO_DEG: f32 = 57.29577951308232;

// 18x18 workgroup shared memory tile for 16x16 workgroup + 1-pixel halo (324 floats = 1.3 KiB).
// Also reused by `tpi_horiz_pass` (`256 + 2*32 = 320 <= 324` floats).
var<workgroup> shared_elev: array<f32, 324>;
// For packed IndexedU8 output (4 pixels per u32) inside a 16x16 workgroup (1 KiB).
var<workgroup> shared_idx: array<u32, 256>;
// Two-pass separable TPI(r=2..32) vertical accumulation tiles: 16 x (16 + 2*32) = 1280 cells (10 KiB).
// Total workgroup storage in terrain.wgsl: 12.27 KiB <= 16 KiB limit.
var<workgroup> tpi_sh_sum: array<f32, 1280>;
var<workgroup> tpi_sh_cnt: array<u32, 1280>;

fn sample_elev(u: f32, v: f32) -> f32 {
    return sample_mode_1band(params.resample_mode, u, v);
}

fn eval_uv_extrap(ix: i32, iy: i32) -> vec2<f32> {
    return eval_uv_extrap_r(ix, iy);
}

// numpy's gradient, as TiTiler takes it: the centred difference over two pixels, or the
// one-sided difference over one where a neighbour is missing (NaN or infinite).
fn dem_gradient(lo: f32, c: f32, hi: f32) -> f32 {
    // A neighbour that is NaN or infinite is missing.
    let lo_nan = !is_finite_f32(lo);
    let hi_nan = !is_finite_f32(hi);
    if (!lo_nan && !hi_nan) {
        return 0.5 * (hi - lo);
    }
    if (lo_nan && !hi_nan) {
        return hi - c;
    }
    if (!lo_nan && hi_nan) {
        return c - lo;
    }
    return 0.0;
}

fn eval_multidir_dot(gx: f32, gy: f32) -> f32 {
    let nx = -params.z_factor * gx;
    let ny = params.z_factor * gy;
    let r_sq = nx * nx + ny * ny;
    var weighted_p: f32 = 0.0;
    if (r_sq > 1e-24) {
        let s2: f32 = 0.7071067811865475;
        let inv_r_sq = 1.0 / r_sq;
        let p0 = -s2 * (nx + ny);
        let p1 = -nx;
        let p2 = s2 * (ny - nx);
        let p3 = ny;
        let w0 = 1.0 - p0 * p0 * inv_r_sq;
        let w1 = 1.0 - p1 * p1 * inv_r_sq;
        let w2 = 1.0 - p2 * p2 * inv_r_sq;
        let w3 = 1.0 - p3 * p3 * inv_r_sq;
        weighted_p = 0.5 * (w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3);
    }
    return (weighted_p * params.sun_e + params.sun_u) / sqrt(r_sq + 1.0);
}

fn srgb_to_linear_ch(u: u32) -> f32 {
    let c = f32(u) * (1.0 / 255.0);
    if (c <= 0.04045) {
        return c * (1.0 / 12.92);
    }
    return pow((c + 0.055) * (1.0 / 1.055), 2.4);
}

fn linear_to_srgb_ch(c_in: f32) -> u32 {
    let c = clamp(c_in, 0.0, 1.0);
    var s: f32;
    if (c <= 0.0031308) {
        s = c * 12.92;
    } else {
        s = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    }
    return u32(clamp(s * 255.0 + 0.5, 0.0, 255.0));
}

fn oklab_modulate_rgba8(word: u32, dot: f32, flat_dot: f32, blend_in: f32) -> u32 {
    let blend = clamp(blend_in, 0.0, 1.0);
    if (blend <= 0.0) {
        return word;
    }
    let lr = srgb_to_linear_ch(word & 0xffu);
    let lg = srgb_to_linear_ch((word >> 8u) & 0xffu);
    let lb = srgb_to_linear_ch((word >> 16u) & 0xffu);

    let l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb;
    let m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb;
    let s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb;

    let l_ = pow(max(l, 0.0), 1.0 / 3.0);
    let m_ = pow(max(m, 0.0), 1.0 / 3.0);
    let s_ = pow(max(s, 0.0), 1.0 / 3.0);

    let l_ok = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    let a_ok = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    let b_ok = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;

    let delta = dot - flat_dot;
    var rel: f32;
    if (delta >= 0.0) {
        rel = delta / max(1.0 - flat_dot, 1e-4);
    } else {
        rel = delta / max(1.0 + flat_dot, 1e-4);
    }
    rel = clamp(rel, -1.0, 1.0);

    var l_new: f32;
    if (rel >= 0.0) {
        l_new = l_ok + (1.0 - l_ok) * rel * blend * 0.65;
    } else {
        l_new = l_ok * (1.0 + rel * blend * 0.85);
    }
    l_new = clamp(l_new, 0.0, 1.0);

    let l_p = l_new + 0.3963377774 * a_ok + 0.2158037573 * b_ok;
    let m_p = l_new - 0.1055613458 * a_ok - 0.0638541728 * b_ok;
    let s_p = l_new - 0.0894841775 * a_ok - 1.2914855480 * b_ok;

    let l3 = l_p * l_p * l_p;
    let m3 = m_p * m_p * m_p;
    let s3 = s_p * s_p * s_p;

    var or_ = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3;
    var og = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3;
    var ob = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3;

    let g_gray = clamp(l_new * l_new * l_new, 0.0, 1.0);
    var t: f32 = 1.0;
    if (or_ < 0.0) {
        t = min(t, g_gray / max(g_gray - or_, 1e-6));
    } else if (or_ > 1.0) {
        t = min(t, (1.0 - g_gray) / max(or_ - g_gray, 1e-6));
    }
    if (og < 0.0) {
        t = min(t, g_gray / max(g_gray - og, 1e-6));
    } else if (og > 1.0) {
        t = min(t, (1.0 - g_gray) / max(og - g_gray, 1e-6));
    }
    if (ob < 0.0) {
        t = min(t, g_gray / max(g_gray - ob, 1e-6));
    } else if (ob > 1.0) {
        t = min(t, (1.0 - g_gray) / max(ob - g_gray, 1e-6));
    }
    if (t < 1.0) {
        let tc = max(t, 0.0);
        or_ = g_gray + tc * (or_ - g_gray);
        og = g_gray + tc * (og - g_gray);
        ob = g_gray + tc * (ob - g_gray);
    }

    let r8 = linear_to_srgb_ch(or_);
    let g8 = linear_to_srgb_ch(og);
    let b8 = linear_to_srgb_ch(ob);
    return r8 | (g8 << 8u) | (b8 << 16u) | 0xff000000u;
}

fn eval_dem_from_shared(lx: u32, ly: u32) -> f32 {
    let cx = lx + 1u;
    let cy = ly + 1u;
    let z_c = shared_elev[cy * 18u + cx];
    if (!is_finite_f32(z_c)) {
        return nan_f32();
    }

    let n = shared_elev[(cy - 1u) * 18u + cx];
    let w = shared_elev[cy * 18u + cx - 1u];
    let e = shared_elev[cy * 18u + cx + 1u];
    let s = shared_elev[(cy + 1u) * 18u + cx];

    // Per pixel, East-going and South-going.
    let gx = dem_gradient(w, z_c, e);
    let gy = dem_gradient(n, z_c, s);
    let dz_dx = gx * params.inv_dx;
    let dz_dy = gy * params.inv_dy;

    if (params.alg_mode == 0u) {
        // TiTiler's hillshade [0, 255]: lit from the gradient per pixel, written as
        // 255 * (shaded + 1) / 2. An exact square root, since levels are truncated.
        let nx = -params.z_factor * gx;
        let ny = params.z_factor * gy;
        let dot = (nx * params.sun_e + ny * params.sun_n + params.sun_u) / sqrt(nx * nx + ny * ny + 1.0);
        return trunc(clamp(dot * 127.5 + 127.5, 0.0, 255.0));
    } else if (params.alg_mode == 1u) {
        // Slope in degrees [0, 90]
        let grad = sqrt(dz_dx * dz_dx + dz_dy * dz_dy) * params.z_factor;
        return atan(grad) * RAD_TO_DEG;
    } else if (params.alg_mode == 2u) {
        // Aspect in degrees [0, 360) clockwise from North
        if (abs(dz_dx) < 1e-12 && abs(dz_dy) < 1e-12) {
            return nan_f32();
        }
        var bearing = atan2(-dz_dx, dz_dy) * RAD_TO_DEG;
        if (bearing < 0.0) {
            bearing += 360.0;
        }
        return bearing;
    } else if (params.alg_mode == 5u) {
        // Four-azimuth aspect-weighted multidirectional hillshade (225, 270, 315, 360 deg).
        // Aspect-free closed form w_i = 1 - p_i^2 / r^2 avoids 0/0 NaN on flat terrain.
        let dot = eval_multidir_dot(gx, gy);
        return trunc(clamp(dot * 127.5 + 127.5, 0.0, 255.0));
    } else if (params.alg_mode == 7u) {
        // Surface curvature (m^-1); alg_submode: 0=mean, 1=profile, 2=planform, 3=tangential, 4=gaussian.
        let nw = shared_elev[(cy - 1u) * 18u + cx - 1u];
        let ne = shared_elev[(cy - 1u) * 18u + cx + 1u];
        let sw = shared_elev[(cy + 1u) * 18u + cx - 1u];
        let se = shared_elev[(cy + 1u) * 18u + cx + 1u];

        let zf = params.z_factor;
        let idx = params.inv_dx;
        let idy = params.inv_dy;
        let p = zf * dz_dx;
        let q = -zf * dz_dy;
        var z_xx = 0.0;
        if (is_finite_f32(w) && is_finite_f32(e)) {
            z_xx = zf * ((e - z_c) + (w - z_c)) * idx * idx;
        }
        var z_yy = 0.0;
        if (is_finite_f32(n) && is_finite_f32(s)) {
            z_yy = zf * ((n - z_c) + (s - z_c)) * idy * idy;
        }
        var z_xy = 0.0;
        if (is_finite_f32(nw) && is_finite_f32(ne) && is_finite_f32(sw) && is_finite_f32(se)) {
            z_xy = zf * 0.25 * ((ne - nw) - (se - sw)) * idx * idy;
        }
        if (!is_finite_f32(z_xx) || !is_finite_f32(z_yy) || !is_finite_f32(z_xy) || !is_finite_f32(p) || !is_finite_f32(q)) {
            return nan_f32();
        }
        let s2 = p * p + q * q;
        let w1 = 1.0 + s2;
        if (params.alg_submode == 0u) {
            return ((1.0 + q * q) * z_xx - 2.0 * p * q * z_xy + (1.0 + p * p) * z_yy) / (2.0 * w1 * sqrt(w1));
        } else if (params.alg_submode == 1u) {
            if (s2 < 1e-18) {
                return 0.0;
            }
            return (p * p * z_xx + 2.0 * p * q * z_xy + q * q * z_yy) / (s2 * w1 * sqrt(w1));
        } else if (params.alg_submode == 2u) {
            if (s2 < 1e-18) {
                return 0.0;
            }
            return (q * q * z_xx - 2.0 * p * q * z_xy + p * p * z_yy) / (s2 * sqrt(s2));
        } else if (params.alg_submode == 3u) {
            if (s2 < 1e-18) {
                return 0.0;
            }
            return (q * q * z_xx - 2.0 * p * q * z_xy + p * p * z_yy) / (s2 * sqrt(w1));
        } else if (params.alg_submode == 4u) {
            return (z_xx * z_yy - z_xy * z_xy) / (w1 * w1);
        } else {
            return nan_f32();
        }
    } else if (params.alg_mode == 8u) {
        // Riley (1999) / gdaldem TRI: sqrt(sum_{i=1..8} (z_i - z_c)^2) with coastline scaling.
        let nw = shared_elev[(cy - 1u) * 18u + cx - 1u];
        let ne = shared_elev[(cy - 1u) * 18u + cx + 1u];
        let sw = shared_elev[(cy + 1u) * 18u + cx - 1u];
        let se = shared_elev[(cy + 1u) * 18u + cx + 1u];
        var sum_sq: f32 = 0.0;
        var cnt: u32 = 0u;
        let nbrs = array<f32, 8>(nw, n, ne, w, e, sw, s, se);
        for (var i: u32 = 0u; i < 8u; i += 1u) {
            let v = nbrs[i];
            if (is_finite_f32(v)) {
                let d = v - z_c;
                sum_sq += d * d;
                cnt += 1u;
            }
        }
        if (cnt == 0u) {
            return 0.0;
        }
        var raw: f32 = sqrt(sum_sq);
        if (cnt != 8u) {
            raw = sqrt(sum_sq * (8.0 / f32(cnt)));
        }
        if (params.alg_submode == 1u) {
            return raw * 0.5 * (params.inv_dx + params.inv_dy);
        }
        return raw;
    } else if (params.alg_mode == 9u) {
        // GDALRoughnessAlg: max_9 - min_9 over all finite cells in the 3x3 window (including z_c).
        let nw = shared_elev[(cy - 1u) * 18u + cx - 1u];
        let ne = shared_elev[(cy - 1u) * 18u + cx + 1u];
        let sw = shared_elev[(cy + 1u) * 18u + cx - 1u];
        let se = shared_elev[(cy + 1u) * 18u + cx + 1u];
        var lo: f32 = z_c;
        var hi: f32 = z_c;
        let nbrs = array<f32, 8>(nw, n, ne, w, e, sw, s, se);
        for (var i: u32 = 0u; i < 8u; i += 1u) {
            let v = nbrs[i];
            if (is_finite_f32(v)) {
                lo = min(lo, v);
                hi = max(hi, v);
            }
        }
        let raw = hi - lo;
        if (params.alg_submode == 1u) {
            return raw * 0.5 * (params.inv_dx + params.inv_dy);
        }
        return raw;
    } else if (params.alg_mode == 10u) {
        // GDALTPIAlg (r=1): z_c - mean(8 finite neighbors), excluding z_c.
        let nw = shared_elev[(cy - 1u) * 18u + cx - 1u];
        let ne = shared_elev[(cy - 1u) * 18u + cx + 1u];
        let sw = shared_elev[(cy + 1u) * 18u + cx - 1u];
        let se = shared_elev[(cy + 1u) * 18u + cx + 1u];
        var sum: f32 = 0.0;
        var cnt: u32 = 0u;
        let nbrs = array<f32, 8>(nw, n, ne, w, e, sw, s, se);
        for (var i: u32 = 0u; i < 8u; i += 1u) {
            let v = nbrs[i];
            if (is_finite_f32(v)) {
                sum += v;
                cnt += 1u;
            }
        }
        if (cnt == 0u) {
            return 0.0;
        }
        let raw = z_c - sum / f32(cnt);
        if (params.alg_submode == 1u) {
            return raw * 0.5 * (params.inv_dx + params.inv_dy);
        }
        return raw;
    } else {
        return nan_f32();
    }
}

fn load_shared_tile(wg_id: vec3<u32>, lid: vec3<u32>) {
    let base_x = i32(wg_id.x * 16u) - 1;
    let base_y = i32(wg_id.y * 16u) - 1;
    let flat = lid.y * 16u + lid.x;

    // 256 threads cooperatively fill 324 (18x18) elements in <= 2 iterations.
    var idx = flat;
    loop {
        if (idx >= 324u) {
            break;
        }
        let ty = idx / 18u;
        let tx = idx - ty * 18u;
        let uv = eval_uv_extrap(base_x + i32(tx), base_y + i32(ty));
        shared_elev[idx] = sample_elev(uv.x, uv.y);
        idx += 256u;
    }
    workgroupBarrier();
}

fn eval_shaded_relief_rgba8(lx: u32, ly: u32, apply_formula: bool) -> u32 {
    let cx = lx + 1u;
    let cy = ly + 1u;
    let z_c = shared_elev[cy * 18u + cx];
    if (!is_finite_f32(z_c)) {
        return 0u;
    }

    let scaled = clamp((z_c - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
    let base_rgba = cmap_lut[u32(scaled)];

    let n = shared_elev[(cy - 1u) * 18u + cx];
    let w = shared_elev[cy * 18u + cx - 1u];
    let e = shared_elev[cy * 18u + cx + 1u];
    let s = shared_elev[(cy + 1u) * 18u + cx];
    let gx = dem_gradient(w, z_c, e);
    let gy = dem_gradient(n, z_c, s);

    var dot: f32;
    if (params.alg_mode == 6u && params._pad2 > 0.5) {
        dot = eval_multidir_dot(gx, gy);
    } else {
        let nx = -params.z_factor * gx;
        let ny = params.z_factor * gy;
        dot = (nx * params.sun_e + ny * params.sun_n + params.sun_u) / sqrt(nx * nx + ny * ny + 1.0);
    }
    let modulated = oklab_modulate_rgba8(base_rgba, dot, params.sun_u, params._pad1);
    if (!apply_formula || (params.formula_flags & 3u) == 0u) {
        return modulated;
    }
    var r = modulated & 0xffu;
    var g = (modulated >> 8u) & 0xffu;
    var b = (modulated >> 16u) & 0xffu;
    if ((params.formula_flags & 1u) != 0u) {
        r = cmap_lut[256u + r] & 0xffu;
        g = (cmap_lut[256u + g] >> 8u) & 0xffu;
        b = (cmap_lut[256u + b] >> 16u) & 0xffu;
    }
    if ((params.formula_flags & 2u) != 0u) {
        let sat_rgb = apply_lch_sat(r, g, b, params.saturation);
        r = sat_rgb.x;
        g = sat_rgb.y;
        b = sat_rgb.z;
    }
    return r | (g << 8u) | (b << 16u) | 0xff000000u;
}

/// Fused resample + 18x18 shared-memory Horn 3x3 + hypsometric colormap + OKLab shading + ColorFormula -> RGBA8.
@compute @workgroup_size(16, 16, 1)
fn dem_shaded_relief_rgba8(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    load_shared_tile(wg_id, lid);

    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    dst_words[py * params.dst_w + px] = eval_shaded_relief_rgba8(lid.x, lid.y, true);
}

/// Fused resample + 18x18 shared-memory Horn 3x3 + hypsometric colormap + OKLab shading -> 3 planar f32 RGB bands.
@compute @workgroup_size(16, 16, 1)
fn dem_shaded_relief_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    load_shared_tile(wg_id, lid);

    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let plane_pix = params.dst_w * params.dst_h;
    let pix = py * params.dst_w + px;
    let word = eval_shaded_relief_rgba8(lid.x, lid.y, false);
    if ((word & 0xff000000u) == 0u) {
        let nan_bits = bitcast<u32>(nan_f32());
        dst_words[pix] = nan_bits;
        dst_words[plane_pix + pix] = nan_bits;
        dst_words[2u * plane_pix + pix] = nan_bits;
    } else {
        dst_words[pix] = bitcast<u32>(f32(word & 0xffu));
        dst_words[plane_pix + pix] = bitcast<u32>(f32((word >> 8u) & 0xffu));
        dst_words[2u * plane_pix + pix] = bitcast<u32>(f32((word >> 16u) & 0xffu));
    }
}

/// Fused resample + 18x18 shared-memory Horn 3x3 (Hillshade / Slope / Aspect) -> RGBA8.
@compute @workgroup_size(16, 16, 1)
fn dem_horn_rgba8(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    load_shared_tile(wg_id, lid);

    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }

    let val = eval_dem_from_shared(lid.x, lid.y);
    if (!is_finite_f32(val)) {
        dst_words[py * params.dst_w + px] = 0u;
    } else {
        let scaled = clamp((val - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
        dst_words[py * params.dst_w + px] = cmap_lut[u32(scaled)];
    }
}

/// Fused resample + 18x18 shared-memory Horn 3x3 (Hillshade / Slope / Aspect) -> raw f32.
@compute @workgroup_size(16, 16, 1)
fn dem_horn_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    load_shared_tile(wg_id, lid);

    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }

    let val = eval_dem_from_shared(lid.x, lid.y);
    dst_words[py * params.dst_w + px] = bitcast<u32>(val);
}

/// Fused resample + 18x18 shared-memory Horn 3x3 -> packed IndexedU8 (4 pixels per u32, 4x smaller readback).
@compute @workgroup_size(16, 16, 1)
fn dem_horn_indexed_u8(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    load_shared_tile(wg_id, lid);

    let px = gid.x;
    let py = gid.y;
    var q: u32 = 0u;
    if (px < params.dst_w && py < params.dst_h) {
        let val = eval_dem_from_shared(lid.x, lid.y);
        if (is_finite_f32(val)) {
            let scaled = clamp((val - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
            q = max(1u, u32(scaled));
        }
    }
    shared_idx[lid.y * 16u + lid.x] = q;
    workgroupBarrier();

    // Every 4th lane packs 4 horizontal bytes into 1 u32 word and writes coalesced.
    if ((lid.x & 3u) == 0u && py < params.dst_h) {
        let word_x = px >> 2u;
        let words_per_row = (params.dst_w + 3u) >> 2u;
        if (word_x < words_per_row) {
            let base = lid.y * 16u + lid.x;
            let p0 = shared_idx[base];
            let p1 = shared_idx[base + 1u];
            let p2 = shared_idx[base + 2u];
            let p3 = shared_idx[base + 3u];
            dst_words[py * words_per_row + word_x] =
                (p0 & 0xffu) | ((p1 & 0xffu) << 8u) | ((p2 & 0xffu) << 16u) | ((p3 & 0xffu) << 24u);
        }
    }
}

fn eval_terrain_rgb_u32(elev: f32) -> u32 {
    if (params.alg_mode == 3u) {
        // Terrarium: split integer/fractional before +32768 to avoid f32 ULP rounding at [32768, 65536).
        let ec = clamp(elev, -32768.0, 32767.99609375);
        let ef = floor(ec);
        let vi = u32(i32(ef) + 32768);
        let r = (vi >> 8u) & 0xffu;
        let g = vi & 0xffu;
        let b = u32(clamp(floor((ec - ef) * 256.0), 0.0, 255.0)) & 0xffu;
        return r | (g << 8u) | (b << 16u) | (0xffu << 24u);
    } else if (params.alg_mode == 4u) {
        // Mapbox Terrain-RGB: split integer/fractional via `trunc` before +10000 to avoid f32 ULP
        // rounding near 10000 (ULP = 1/1024) on both positive (+0.0499 -> 100000) and negative
        // (-0.05 -> 99999) inputs.
        let et = trunc(elev);
        let base = (et + 10000.0) * 10.0;
        // Exact FastTwoSum for `10.0 * rem = 8.0 * rem + 2.0 * rem` so non-FMA backends
        // (Lavapipe) match CPU f64 round-half-up identically on decimal half-steps (-0.05f32 -> 99999).
        let rem = elev - et;
        let r8 = 8.0 * rem;
        let r2 = 2.0 * rem;
        let r10 = r8 + r2;
        let r10_err = r2 - (r10 - r8);
        let r10_half = r10 + 0.5;
        let frac = floor(r10_half) - select(0.0, 1.0, r10_half == floor(r10_half) && r10_err < 0.0);
        let enc = u32(clamp(base + frac, 0.0, 16777215.0));
        let r = (enc >> 16u) & 0xffu;
        let g = (enc >> 8u) & 0xffu;
        let b = enc & 0xffu;
        return r | (g << 8u) | (b << 16u) | (0xffu << 24u);
    } else if (params.alg_mode == 14u) {
        // Contours: black contour lines at multiples of increment (_pad1) with thickness (_pad2)
        // over Terrain colormap [minz = rescale_min, maxz].
        let inc = params._pad1;
        let thick = params._pad2;
        if (inc > 0.0 && thick > 0.0) {
            var rem = elev - inc * floor(elev / inc);
            if (rem < 0.0) {
                rem += inc;
            }
            if (rem < thick) {
                return 0xff000000u;
            }
        }
        let scaled = clamp((elev - params.rescale_min) * params.inv_range_254 + 1.0, 1.0, 255.0);
        return cmap_lut[u32(scaled)];
    } else {
        return 0u;
    }
}

/// What a sample with no elevation is written as. Terrarium (alg_mode == 3) and Terrain-RGB
/// (alg_mode == 4) write the encoding of `_pad1` metres, opaque, when `_pad2` says a
/// `nodata_height` was asked for. Otherwise the pixel is transparent black. Mirrors
/// `terrain_missing_rgba` on the CPU.
fn terrain_missing_u32() -> u32 {
    if ((params.alg_mode == 3u || params.alg_mode == 4u) && params._pad2 > 0.5) {
        return eval_terrain_rgb_u32(params._pad1);
    }
    return 0u;
}

/// Fused resample -> Terrarium RGB (alg_mode == 3), Mapbox Terrain-RGB (alg_mode == 4), or Contours (alg_mode == 11) packed RGBA8.
@compute @workgroup_size(16, 16, 1)
fn dem_terrain_rgb(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }

    let uv = eval_uv(px, py);
    let elev = sample_elev(uv.x, uv.y);
    let out_idx = py * params.dst_w + px;
    if (!is_finite_f32(elev)) {
        dst_words[out_idx] = terrain_missing_u32();
        return;
    }
    dst_words[out_idx] = eval_terrain_rgb_u32(elev);
}

/// Fused resample -> Terrarium / Terrain-RGB / Contours as 3 planar f32 RGB bands.
@compute @workgroup_size(16, 16, 1)
fn dem_terrain_rgb_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }

    let uv = eval_uv(px, py);
    let elev = sample_elev(uv.x, uv.y);
    let plane_pix = params.dst_w * params.dst_h;
    let pix = py * params.dst_w + px;
    var height = elev;
    if (!is_finite_f32(elev)) {
        // A `nodata_height` (see `terrain_missing_u32`) is written as data; otherwise NaN.
        if ((params.alg_mode == 3u || params.alg_mode == 4u) && params._pad2 > 0.5) {
            height = params._pad1;
        } else {
            let nan_bits = bitcast<u32>(nan_f32());
            dst_words[pix] = nan_bits;
            dst_words[plane_pix + pix] = nan_bits;
            dst_words[2u * plane_pix + pix] = nan_bits;
            return;
        }
    }
    let word = eval_terrain_rgb_u32(height);
    dst_words[pix] = bitcast<u32>(f32(word & 0xffu));
    dst_words[plane_pix + pix] = bitcast<u32>(f32((word >> 8u) & 0xffu));
    dst_words[2u * plane_pix + pix] = bitcast<u32>(f32((word >> 16u) & 0xffu));
}

// ---- Two-pass separable shared-memory multi-scale TPI (radius = 2..=32, alg_mode == 12u) ----

/// Pass 1: horizontal sliding-window Neumaier sum + count across `(dst_h + 2*r)` rows.
/// Writes interleaved `(bitcast<u32>(h_sum), h_cnt)` into `dst_words` (bound to `aux_buf`).
@compute @workgroup_size(256, 1, 1)
fn tpi_horiz_pass(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let r_u = clamp(u32(round(params._pad2)), 2u, 32u);
    let r = i32(r_u);
    let span = 256u + 2u * r_u;
    let base_x = i32(wg_id.x * 256u) - r;
    let iy = i32(wg_id.y) - r;

    var idx = lid.x;
    loop {
        if (idx >= span) {
            break;
        }
        let uv = eval_uv_extrap_r(base_x + i32(idx), iy);
        shared_elev[idx] = sample_elev(uv.x, uv.y);
        idx += 256u;
    }
    workgroupBarrier();

    let px = gid.x;
    let ry = wg_id.y;
    if (px >= params.dst_w || ry >= params.dst_h + 2u * r_u) {
        return;
    }

    let win = 2u * r_u + 1u;
    var s = 0.0;
    var c = 0.0;
    var cnt = 0u;
    for (var k: u32 = 0u; k < win; k += 1u) {
        let v = shared_elev[lid.x + k];
        if (is_finite_f32(v)) {
            let t = s + v;
            if (abs(s) >= abs(v)) {
                c += (s - t) + v;
            } else {
                c += (v - t) + s;
            }
            s = t;
            cnt += 1u;
        }
    }
    let cell_idx = ry * params.dst_w + px;
    dst_words[2u * cell_idx] = bitcast<u32>(s + c);
    dst_words[2u * cell_idx + 1u] = cnt;
}

fn load_tpi_vert_tile(wg_id: vec3<u32>, lid: vec3<u32>, r: u32) {
    let total = (16u + 2u * r) * 16u;
    let rh = params.dst_h + 2u * r;
    let base_px = wg_id.x * 16u;
    let base_ry = wg_id.y * 16u;

    var idx = lid.y * 16u + lid.x;
    loop {
        if (idx >= total) {
            break;
        }
        let ty = idx / 16u;
        let tx = idx - ty * 16u;
        let gx = base_px + tx;
        let gry = base_ry + ty;
        var hs = 0.0;
        var hc = 0u;
        if (gx < params.dst_w && gry < rh) {
            let cell_idx = gry * params.dst_w + gx;
            hs = bitcast<f32>(aux_words[2u * cell_idx]);
            hc = aux_words[2u * cell_idx + 1u];
        }
        tpi_sh_sum[idx] = hs;
        tpi_sh_cnt[idx] = hc;
        idx += 256u;
    }
    workgroupBarrier();
}

fn eval_tpi_from_vert(px: u32, py: u32, lx: u32, ly: u32, r: u32) -> f32 {
    if (!(params.alg_mode == 15u)) {
        return nan_f32();
    }
    let uv = eval_uv(px, py);
    let z_c = sample_elev(uv.x, uv.y);
    if (!is_finite_f32(z_c)) {
        return nan_f32();
    }
    let win = 2u * r + 1u;
    var s = 0.0;
    var c = 0.0;
    var cnt = 0u;
    for (var k: u32 = 0u; k < win; k += 1u) {
        let idx = (ly + k) * 16u + lx;
        let v = tpi_sh_sum[idx];
        let hc = tpi_sh_cnt[idx];
        let d = v - f32(hc) * z_c;
        let t = s + d;
        if (abs(s) >= abs(d)) {
            c += (s - t) + d;
        } else {
            c += (d - t) + s;
        }
        s = t;
        cnt += hc;
    }
    if (cnt <= 1u) {
        return 0.0;
    }
    let raw = -(s + c) / f32(cnt - 1u);
    if (params.alg_submode == 1u) {
        return raw * params._pad3;
    }
    return raw;
}

/// Pass 2: vertical TPI(r=2..32) reduction -> RGBA8.
@compute @workgroup_size(16, 16, 1)
fn tpi_vert_rgba8(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let r = clamp(u32(round(params._pad2)), 2u, 32u);
    load_tpi_vert_tile(wg_id, lid, r);

    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let val = eval_tpi_from_vert(px, py, lid.x, lid.y, r);
    if (!is_finite_f32(val)) {
        dst_words[py * params.dst_w + px] = 0u;
    } else {
        let scaled = clamp((val - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
        dst_words[py * params.dst_w + px] = cmap_lut[u32(scaled)];
    }
}

/// Pass 2: vertical TPI(r=2..32) reduction -> raw f32.
@compute @workgroup_size(16, 16, 1)
fn tpi_vert_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let r = clamp(u32(round(params._pad2)), 2u, 32u);
    load_tpi_vert_tile(wg_id, lid, r);

    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let val = eval_tpi_from_vert(px, py, lid.x, lid.y, r);
    dst_words[py * params.dst_w + px] = bitcast<u32>(val);
}

/// Pass 2: vertical TPI(r=2..32) reduction -> packed IndexedU8.
@compute @workgroup_size(16, 16, 1)
fn tpi_vert_indexed_u8(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let r = clamp(u32(round(params._pad2)), 2u, 32u);
    load_tpi_vert_tile(wg_id, lid, r);

    let px = gid.x;
    let py = gid.y;
    var q: u32 = 0u;
    if (px < params.dst_w && py < params.dst_h) {
        let val = eval_tpi_from_vert(px, py, lid.x, lid.y, r);
        if (is_finite_f32(val)) {
            let scaled = clamp((val - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
            q = max(1u, u32(scaled));
        }
    }
    shared_idx[lid.y * 16u + lid.x] = q;
    workgroupBarrier();

    if ((lid.x & 3u) == 0u && py < params.dst_h) {
        let word_x = px >> 2u;
        let words_per_row = (params.dst_w + 3u) >> 2u;
        if (word_x < words_per_row) {
            let base = lid.y * 16u + lid.x;
            let p0 = shared_idx[base];
            let p1 = shared_idx[base + 1u];
            let p2 = shared_idx[base + 2u];
            let p3 = shared_idx[base + 3u];
            dst_words[py * words_per_row + word_x] =
                (p0 & 0xffu) | ((p1 & 0xffu) << 8u) | ((p2 & 0xffu) << 16u) | ((p3 & 0xffu) << 24u);
        }
    }
}

const TAU_F32: f32 = 6.283185307179586;

fn eval_uv_extrap_f32(sx: f32, sy: f32) -> vec2<f32> {
    let x0 = i32(floor(sx));
    let y0 = i32(floor(sy));
    let fx = sx - f32(x0);
    let fy = sy - f32(y0);
    if (fx < 1e-5 && fy < 1e-5) {
        return eval_uv_extrap(x0, y0);
    }
    let uv00 = eval_uv_extrap(x0, y0);
    let uv10 = eval_uv_extrap(x0 + 1, y0);
    let uv01 = eval_uv_extrap(x0, y0 + 1);
    let uv11 = eval_uv_extrap(x0 + 1, y0 + 1);
    let top = mix(uv00, uv10, fx);
    let bot = mix(uv01, uv11, fx);
    return mix(top, bot, fy);
}

/// Unified horizon ray-marcher for `svf` (11), `openness` (12), and `shadows` (13).
/// Keeping a single `eval_uv_extrap_f32` + `sample_elev` call site avoids 4x shader IR
/// blowup in software Vulkan JITs (e.g. Mesa Lavapipe), where inlining `sample_mode_1band`
/// four times inside nested loops pushed first-dispatch compilation past wgpu's 60s wait ceiling.
fn eval_horizon_pixel(px: u32, py: u32) -> f32 {
    let uv_c = eval_uv(px, py);
    let z_c = sample_elev(uv_c.x, uv_c.y);
    if (!is_finite_f32(z_c)) {
        return nan_f32();
    }
    let is_svf = params.alg_mode == 11u;
    var is_openness = false;
    var is_neg = false;
    if (params.alg_mode == 12u) {
        is_openness = true;
        let is_pos = params.alg_submode == 0u;
        is_neg = params.alg_submode == 1u;
        if (!is_pos && !is_neg) {
            return nan_f32();
        }
    }
    let is_shadow = params.alg_mode == 13u;
    if (!is_svf && !is_openness && !is_shadow) {
        return nan_f32();
    }
    let altitude_deg = params._pad2;
    let penumbra_deg = params.penumbra_deg;
    if (is_shadow && altitude_deg <= 0.0 && (penumbra_deg <= 1e-4 || altitude_deg <= -0.5 * penumbra_deg)) {
        return 0.0;
    }

    let dx_m = 1.0 / max(params.inv_dx, 1e-9);
    let dy_m = 1.0 / max(params.inv_dy, 1e-9);
    let d_count = select(max(params.horizon_dirs, 1u), 1u, is_shadow);
    let radius = params.horizon_radius;
    var accum: f32 = 0.0;
    var shadow_max_tan: f32 = 0.0;

    for (var d: u32 = 0u; d < d_count; d += 1u) {
        let az = select(f32(d) * (TAU_F32 / f32(d_count)), params._pad3, is_shadow);
        let vx = sin(az) * params.inv_dx;
        let vy = -cos(az) * params.inv_dy;
        let max_v = max(max(abs(vx), abs(vy)), 1e-12);
        let step_x = vx / max_v;
        let step_y = vy / max_v;
        let ds_m = max(length(vec2<f32>(step_x * dx_m, step_y * dy_m)), 1e-9);

        var extreme: f32 = select(0.0, select(-1e30, 1e30, is_neg), is_openness);
        var has_valid: bool = false;
        for (var k: u32 = 1u; k <= radius; k += 1u) {
            let kf = f32(k);
            let uv = eval_uv_extrap_f32(f32(px) + kf * step_x, f32(py) + kf * step_y);
            let z_k = sample_elev(uv.x, uv.y);
            if (!is_finite_f32(z_k)) {
                if (is_openness) {
                    continue;
                }
                break;
            }
            let slope_tan = params.z_factor * (z_k - z_c) / (kf * ds_m);
            if (is_openness && is_neg) {
                extreme = min(extreme, slope_tan);
            } else {
                extreme = max(extreme, slope_tan);
            }
            has_valid = true;
        }

        if (is_svf) {
            if (extreme > 0.0) {
                accum += extreme * inverseSqrt(1.0 + extreme * extreme);
            }
        } else if (is_openness) {
            var deg: f32 = 90.0;
            if (has_valid) {
                let theta = atan(extreme) * RAD_TO_DEG;
                deg = select(90.0 - theta, 90.0 + theta, is_neg);
            }
            accum += deg;
        } else {
            shadow_max_tan = extreme;
        }
    }

    if (is_svf) {
        return clamp(1.0 - accum / f32(d_count), 0.0, 1.0);
    }
    if (is_openness) {
        return clamp(accum / f32(d_count), 0.0, 180.0);
    }
    if (penumbra_deg <= 1e-4) {
        let tan_alt = tan(altitude_deg * (1.0 / RAD_TO_DEG));
        if (shadow_max_tan > tan_alt) {
            return 0.0;
        }
        return 1.0;
    }
    let horizon_deg = atan(max(shadow_max_tan, 0.0)) * RAD_TO_DEG;
    let lo = altitude_deg - 0.5 * penumbra_deg;
    let hi = altitude_deg + 0.5 * penumbra_deg;
    let t = clamp((horizon_deg - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
    return 1.0 - t * t * (3.0 - 2.0 * t);
}

fn oklab_modulate_rgba8_horizon(
    word: u32,
    dot_in: f32,
    flat_dot: f32,
    blend_in: f32,
    shadow_lit: f32,
    cast_shadows: bool,
    svf: f32,
    ambient_svf_in: f32,
) -> u32 {
    let blend = clamp(blend_in, 0.0, 1.0);
    let amb = clamp(ambient_svf_in, 0.0, 1.0);
    if (!cast_shadows && amb <= 0.0) {
        return oklab_modulate_rgba8(word, dot_in, flat_dot, blend);
    }
    if (blend <= 0.0 && amb <= 0.0) {
        return word;
    }

    var dot = dot_in;
    if (cast_shadows) {
        let shadow_target = min(dot, -0.25);
        dot = shadow_target + (dot - shadow_target) * clamp(shadow_lit, 0.0, 1.0);
    }

    let lr = srgb_to_linear_ch(word & 0xffu);
    let lg = srgb_to_linear_ch((word >> 8u) & 0xffu);
    let lb = srgb_to_linear_ch((word >> 16u) & 0xffu);

    let l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb;
    let m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb;
    let s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb;

    let l_ = pow(max(l, 0.0), 1.0 / 3.0);
    let m_ = pow(max(m, 0.0), 1.0 / 3.0);
    let s_ = pow(max(s, 0.0), 1.0 / 3.0);

    let l_ok = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    let a_ok = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    let b_ok = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;

    var l_new = l_ok;
    if (blend > 0.0) {
        let delta = dot - flat_dot;
        var rel: f32;
        if (delta >= 0.0) {
            rel = delta / max(1.0 - flat_dot, 1e-4);
        } else {
            rel = delta / max(1.0 + flat_dot, 1e-4);
        }
        rel = clamp(rel, -1.0, 1.0);
        if (rel >= 0.0) {
            l_new = l_ok + (1.0 - l_ok) * rel * blend * 0.65;
        } else {
            l_new = l_ok * (1.0 + rel * blend * 0.85);
        }
    }
    if (amb > 0.0) {
        let svf_factor = 1.0 - amb * (1.0 - clamp(svf, 0.0, 1.0));
        l_new = l_new * svf_factor;
    }
    l_new = clamp(l_new, 0.0, 1.0);

    let l_p = l_new + 0.3963377774 * a_ok + 0.2158037573 * b_ok;
    let m_p = l_new - 0.1055613458 * a_ok - 0.0638541728 * b_ok;
    let s_p = l_new - 0.0894841775 * a_ok - 1.2914855480 * b_ok;

    let l3 = l_p * l_p * l_p;
    let m3 = m_p * m_p * m_p;
    let s3 = s_p * s_p * s_p;

    var or_ = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3;
    var og = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3;
    var ob = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3;

    let g_gray = clamp(l_new * l_new * l_new, 0.0, 1.0);
    var t: f32 = 1.0;
    if (or_ < 0.0) {
        t = min(t, g_gray / max(g_gray - or_, 1e-6));
    } else if (or_ > 1.0) {
        t = min(t, (1.0 - g_gray) / max(or_ - g_gray, 1e-6));
    }
    if (og < 0.0) {
        t = min(t, g_gray / max(g_gray - og, 1e-6));
    } else if (og > 1.0) {
        t = min(t, (1.0 - g_gray) / max(og - g_gray, 1e-6));
    }
    if (ob < 0.0) {
        t = min(t, g_gray / max(g_gray - ob, 1e-6));
    } else if (ob > 1.0) {
        t = min(t, (1.0 - g_gray) / max(ob - g_gray, 1e-6));
    }
    if (t < 1.0) {
        let tc = max(t, 0.0);
        or_ = g_gray + tc * (or_ - g_gray);
        og = g_gray + tc * (og - g_gray);
        ob = g_gray + tc * (ob - g_gray);
    }

    let r8 = linear_to_srgb_ch(or_);
    let g8 = linear_to_srgb_ch(og);
    let b8 = linear_to_srgb_ch(ob);
    return r8 | (g8 << 8u) | (b8 << 16u) | 0xff000000u;
}

/// Global/L1-cached horizon ray-marching (`svf`, `openness`, `shadows`) -> RGBA8.
@compute @workgroup_size(16, 16, 1)
fn dem_horizon_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let val = eval_horizon_pixel(px, py);
    if (!is_finite_f32(val)) {
        dst_words[py * params.dst_w + px] = 0u;
    } else {
        let scaled = clamp((val - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
        dst_words[py * params.dst_w + px] = cmap_lut[u32(scaled)];
    }
}

/// Global/L1-cached horizon ray-marching (`svf`, `openness`, `shadows`) -> raw f32.
@compute @workgroup_size(16, 16, 1)
fn dem_horizon_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let val = eval_horizon_pixel(px, py);
    dst_words[py * params.dst_w + px] = bitcast<u32>(val);
}

/// Global/L1-cached horizon ray-marching -> packed IndexedU8 (4 pixels per u32).
@compute @workgroup_size(16, 16, 1)
fn dem_horizon_indexed_u8(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let px = gid.x;
    let py = gid.y;
    var q: u32 = 0u;
    if (px < params.dst_w && py < params.dst_h) {
        let val = eval_horizon_pixel(px, py);
        if (is_finite_f32(val)) {
            let scaled = clamp((val - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
            q = max(1u, u32(scaled));
        }
    }
    shared_idx[lid.y * 16u + lid.x] = q;
    workgroupBarrier();

    if ((lid.x & 3u) == 0u && py < params.dst_h) {
        let word_x = px >> 2u;
        let words_per_row = (params.dst_w + 3u) >> 2u;
        if (word_x < words_per_row) {
            let base = lid.y * 16u + lid.x;
            let p0 = shared_idx[base];
            let p1 = shared_idx[base + 1u];
            let p2 = shared_idx[base + 2u];
            let p3 = shared_idx[base + 3u];
            dst_words[py * words_per_row + word_x] =
                (p0 & 0xffu) | ((p1 & 0xffu) << 8u) | ((p2 & 0xffu) << 16u) | ((p3 & 0xffu) << 24u);
        }
    }
}

/// Global/L1-cached fused shaded relief with cast shadows & SVF ambient occlusion -> RGBA8.
@compute @workgroup_size(16, 16, 1)
fn dem_shaded_relief_horizon_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let uv_c = eval_uv(px, py);
    let z_c = sample_elev(uv_c.x, uv_c.y);
    if (!is_finite_f32(z_c)) {
        dst_words[py * params.dst_w + px] = 0u;
        return;
    }
    let scaled = clamp((z_c - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
    let base_rgba = cmap_lut[u32(scaled)];

    let ix = i32(px);
    let iy = i32(py);
    var offs = array<vec2<i32>, 4>(
        vec2<i32>(0, -1),
        vec2<i32>(-1, 0),
        vec2<i32>(1, 0),
        vec2<i32>(0, 1),
    );
    var nbr = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var i: u32 = 0u; i < 4u; i += 1u) {
        let uv_i = eval_uv_extrap(ix + offs[i].x, iy + offs[i].y);
        nbr[i] = sample_elev(uv_i.x, uv_i.y);
    }
    let gx = dem_gradient(nbr[1], z_c, nbr[2]);
    let gy = dem_gradient(nbr[0], z_c, nbr[3]);

    var dot: f32;
    if (params.alg_mode == 6u && params._pad2 > 0.5) {
        dot = eval_multidir_dot(gx, gy);
    } else {
        let nx = -params.z_factor * gx;
        let ny = params.z_factor * gy;
        dot = (nx * params.sun_e + ny * params.sun_n + params.sun_u) / sqrt(nx * nx + ny * ny + 1.0);
    }

    let cast_shadows = (params.horizon_dirs & 0x100u) != 0u;
    let svf_dirs = max(params.horizon_dirs & 0xffu, 1u);
    let do_svf = params.ambient_svf > 0.0;
    let alt_deg = asin(clamp(params.sun_u, -1.0, 1.0)) * RAD_TO_DEG;
    let penumbra_deg = params.penumbra_deg;
    let shadow_early_zero =
        cast_shadows && alt_deg <= 0.0 && (penumbra_deg <= 1e-4 || alt_deg <= -0.5 * penumbra_deg);
    let do_shadow_ray = cast_shadows && !shadow_early_zero;
    let shadow_count = select(0u, 1u, do_shadow_ray);
    let svf_count = select(0u, svf_dirs, do_svf);
    let total_rays = shadow_count + svf_count;

    var shadow_lit: f32 = select(1.0, 0.0, shadow_early_zero);
    var svf: f32 = 1.0;

    if (total_rays > 0u) {
        let dx_m = 1.0 / max(params.inv_dx, 1e-9);
        let dy_m = 1.0 / max(params.inv_dy, 1e-9);
        let radius = params.horizon_radius;
        var sum_sin: f32 = 0.0;
        var shadow_max_tan: f32 = 0.0;
        for (var r: u32 = 0u; r < total_rays; r += 1u) {
            let is_shadow_ray = r < shadow_count;
            let az = select(
                f32(r - shadow_count) * (TAU_F32 / f32(svf_dirs)),
                params._pad3,
                is_shadow_ray,
            );
            let vx = sin(az) * params.inv_dx;
            let vy = -cos(az) * params.inv_dy;
            let max_v = max(max(abs(vx), abs(vy)), 1e-12);
            let step_x = vx / max_v;
            let step_y = vy / max_v;
            let ds_m = max(length(vec2<f32>(step_x * dx_m, step_y * dy_m)), 1e-9);
            var max_tan: f32 = 0.0;
            for (var k: u32 = 1u; k <= radius; k += 1u) {
                let kf = f32(k);
                let uv = eval_uv_extrap_f32(f32(px) + kf * step_x, f32(py) + kf * step_y);
                let z_k = sample_elev(uv.x, uv.y);
                if (!is_finite_f32(z_k)) {
                    break;
                }
                let slope_tan = params.z_factor * (z_k - z_c) / (kf * ds_m);
                max_tan = max(max_tan, slope_tan);
            }
            if (is_shadow_ray) {
                shadow_max_tan = max_tan;
            } else if (max_tan > 0.0) {
                sum_sin += max_tan * inverseSqrt(1.0 + max_tan * max_tan);
            }
        }
        if (do_shadow_ray) {
            if (penumbra_deg <= 1e-4) {
                let tan_alt = tan(alt_deg * (1.0 / RAD_TO_DEG));
                shadow_lit = select(1.0, 0.0, shadow_max_tan > tan_alt);
            } else {
                let horizon_deg = atan(max(shadow_max_tan, 0.0)) * RAD_TO_DEG;
                let lo = alt_deg - 0.5 * penumbra_deg;
                let hi = alt_deg + 0.5 * penumbra_deg;
                let t = clamp((horizon_deg - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
                shadow_lit = 1.0 - t * t * (3.0 - 2.0 * t);
            }
        }
        if (do_svf) {
            svf = clamp(1.0 - sum_sin / f32(svf_dirs), 0.0, 1.0);
        }
    }

    dst_words[py * params.dst_w + px] = oklab_modulate_rgba8_horizon(
        base_rgba,
        dot,
        params.sun_u,
        params._pad1,
        shadow_lit,
        cast_shadows,
        svf,
        params.ambient_svf,
    );
}
