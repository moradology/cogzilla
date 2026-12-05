struct ExprParams {
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    band_stride: u32,
    dst_w: u32,
    dst_h: u32,
    num_bands: u32,
    num_instrs: u32,
    /// 0 = Bilinear, 1 = Cubic, 2 = Lanczos3
    resample_mode: u32,
    /// Bit 0: apply RGB LUT, Bit 1: apply LCH saturation, Bit 2: Lupton asinh stretch
    formula_flags: u32,
    /// 0 = Separable1D, 1 = Grid2D (17x17 bilinear), 2 = Exact2D (dst_w * dst_h)
    coord_mode: u32,
    _pad1: u32,
    rescale_min: f32,
    inv_range_255: f32,
    _pad0: u32,
    saturation: f32,
    rgb_min: vec4<f32>,
    rgb_inv_255: vec4<f32>,
    rgb_nodata_fill: vec4<f32>,
    scale_x: f32,
    scale_y: f32,
    _pad2: u32,
    _pad3: u32,
}

@group(0) @binding(0) var<uniform> params: ExprParams;
/// Stacked planar f32 slabs: band b at offset b * params.band_stride
@group(0) @binding(1) var<storage, read> bands_slab: array<f32>;
@group(0) @binding(2) var<storage, read> u_coords: array<f32>;
@group(0) @binding(3) var<storage, read> v_coords: array<f32>;
@group(0) @binding(4) var<storage, read> instrs: array<GpuInstr>;
/// 256 packed RGBA8 u32 entries (for expr colormap) OR 256 packed RGB-LUT u32 entries (r_lut | g_lut<<8 | b_lut<<16)
@group(0) @binding(5) var<storage, read> lut_u32: array<u32>;
@group(0) @binding(6) var<storage, read_write> dst_words: array<u32>;

fn sample_band_expr(band: u32, u: f32, v: f32) -> f32 {
    if (params.scale_x > 1.0 || params.scale_y > 1.0) {
        return sample_widened_band(band, params.resample_mode, u, v, params.scale_x, params.scale_y);
    }
    return sample_band(band, u, v);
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

fn eval_expr_vm(u: f32, v: f32) -> f32 {
    var bvals: array<f32, EXPR_VM_MAX_BANDS>;
    let nb = min(params.num_bands, EXPR_VM_MAX_BANDS);
    for (var b: u32 = 0u; b < EXPR_VM_MAX_BANDS; b = b + 1u) {
        if (b < nb) {
            bvals[b] = sample_band_expr(b, u, v);
        } else {
            bvals[b] = nan_f32();
        }
    }
    return eval_expr_vm_range(&bvals, 0u, params.num_instrs);
}

@compute @workgroup_size(16, 16, 1)
fn expr_eval_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let uv = eval_uv(px, py);
    let out_idx = py * params.dst_w + px;
    if (!is_finite_f32(uv.x) || !is_finite_f32(uv.y)) {
        dst_words[out_idx] = 0u;
        return;
    }
    let val = eval_expr_vm(uv.x, uv.y);
    if (is_nan_f32(val)) {
        dst_words[out_idx] = 0u;
    } else {
        let scaled = clamp((val - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
        dst_words[out_idx] = lut_u32[u32(scaled)];
    }
}

@compute @workgroup_size(16, 16, 1)
fn expr_eval_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let uv = eval_uv(px, py);
    if (!is_finite_f32(uv.x) || !is_finite_f32(uv.y)) {
        dst_words[py * params.dst_w + px] = bitcast<u32>(nan_f32());
        return;
    }
    let val = eval_expr_vm(uv.x, uv.y);
    dst_words[py * params.dst_w + px] = bitcast<u32>(val);
}

@compute @workgroup_size(16, 16, 1)
fn expr_eval_indexed_u8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word_x = gid.x;
    let py = gid.y;
    let words_per_row = (params.dst_w + 3u) / 4u;
    if (word_x >= words_per_row || py >= params.dst_h) {
        return;
    }

    let base_x = word_x * 4u;
    var packed: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let px = base_x + k;
        if (px < params.dst_w) {
            let uv = eval_uv(px, py);
            var idx: u32 = 0u;
            if (is_finite_f32(uv.x) && is_finite_f32(uv.y)) {
                let val = eval_expr_vm(uv.x, uv.y);
                if (!is_nan_f32(val)) {
                    let scaled = clamp((val - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
                    idx = max(1u, u32(scaled));
                }
            }
            packed = packed | ((idx & 0xffu) << (k * 8u));
        }
    }
    dst_words[py * words_per_row + word_x] = packed;
}

fn eval_lupton_rgb(vr: f32, vg: f32, vb: f32) -> vec3<f32> {
    let rl = max(vr - params.rgb_min.x, 0.0);
    let gl = max(vg - params.rgb_min.y, 0.0);
    let bl = max(vb - params.rgb_min.z, 0.0);
    let q = max(params.rgb_inv_255.x, 1e-6);
    let stretch = max(params.rgb_inv_255.y, 1e-6);
    let i_val = (rl + gl + bl) * (1.0 / 3.0);
    var rf = 0.0;
    var gf = 0.0;
    var bf = 0.0;
    if (i_val > 0.0) {
        let qi = q * i_val;
        let x = qi / stretch;
        let ax = select(log(2.0 * x), log(x + sqrt(x * x + 1.0)), x < 1e12);
        let s = ax / qi;
        rf = rl * s;
        gf = gl * s;
        bf = bl * s;
        let m = max(rf, max(gf, bf));
        if (m > 1.0) {
            let inv_m = 1.0 / m;
            rf *= inv_m;
            gf *= inv_m;
            bf *= inv_m;
        }
    }
    return vec3<f32>(
        floor(clamp(rf * 255.0, 0.0, 255.0) + 0.5),
        floor(clamp(gf * 255.0, 0.0, 255.0) + 0.5),
        floor(clamp(bf * 255.0, 0.0, 255.0) + 0.5),
    );
}

fn pack_rgb_formula(vr: f32, vg: f32, vb: f32) -> u32 {
    var r: u32;
    var g: u32;
    var b: u32;
    if ((params.formula_flags & 4u) != 0u) {
        let lup = eval_lupton_rgb(vr, vg, vb);
        r = u32(lup.x);
        g = u32(lup.y);
        b = u32(lup.z);
    } else {
        r = u32(clamp((vr - params.rgb_min.x) * params.rgb_inv_255.x, 0.0, 255.0));
        g = u32(clamp((vg - params.rgb_min.y) * params.rgb_inv_255.y, 0.0, 255.0));
        b = u32(clamp((vb - params.rgb_min.z) * params.rgb_inv_255.z, 0.0, 255.0));
    }

    if ((params.formula_flags & 1u) != 0u) {
        r = lut_u32[r] & 0xffu;
        g = (lut_u32[g] >> 8u) & 0xffu;
        b = (lut_u32[b] >> 16u) & 0xffu;
    }
    if ((params.formula_flags & 2u) != 0u) {
        let sat_rgb = apply_lch_sat(r, g, b, params.saturation);
        r = sat_rgb.x;
        g = sat_rgb.y;
        b = sat_rgb.z;
    }

    return r | (g << 8u) | (b << 16u) | (0xffu << 24u);
}

/// Fused 3-band RGB resample -> per-channel rescale -> Gamma/Sigmoidal LUT -> LCH Saturation -> RGBA8.
@compute @workgroup_size(16, 16, 1)
fn rgb_color_formula_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }

    let uv = eval_uv(px, py);
    var vr: f32;
    var vg: f32;
    var vb: f32;
    if (params.scale_x > 1.0 || params.scale_y > 1.0) {
        let rgb = sample_widened_rgb(params.resample_mode, uv.x, uv.y, params.scale_x, params.scale_y);
        vr = rgb.x;
        vg = rgb.y;
        vb = rgb.z;
    } else {
        vr = sample_band(0u, uv.x, uv.y);
        vg = sample_band(1u, uv.x, uv.y);
        vb = sample_band(2u, uv.x, uv.y);
    }
    let out_idx = py * params.dst_w + px;

    let r_ok = is_finite_f32(vr);
    let g_ok = is_finite_f32(vg);
    let b_ok = is_finite_f32(vb);
    if (!r_ok && !g_ok && !b_ok) {
        dst_words[out_idx] = 0u;
        return;
    }

    let r_val = select(params.rgb_nodata_fill.x, vr, r_ok);
    let g_val = select(params.rgb_nodata_fill.y, vg, g_ok);
    let b_val = select(params.rgb_nodata_fill.z, vb, b_ok);
    dst_words[out_idx] = pack_rgb_formula(r_val, g_val, b_val);
}

/// Fused Dual-Pol SAR False-Color RGB ([VV_dB, VH_dB, VV_dB - VH_dB]) -> rescale ->
/// Gamma/Sigmoidal LUT -> CIE LCH Saturation -> RGBA8.
@compute @workgroup_size(16, 16, 1)
fn sar_rgb_color_formula_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }

    let uv = eval_uv(px, py);
    let p_vv = sample_band(0u, uv.x, uv.y);
    let p_vh = sample_band(1u, uv.x, uv.y);
    let out_idx = py * params.dst_w + px;

    if (!is_finite_f32(p_vv) || !is_finite_f32(p_vh) || p_vv <= 0.0 || p_vh <= 0.0) {
        dst_words[out_idx] = 0u;
        return;
    }

    let vv = 10.0 * log(p_vv) * INV_LN10;
    let vh = 10.0 * log(p_vh) * INV_LN10;
    let diff = vv - vh;

    dst_words[out_idx] = pack_rgb_formula(vv, vh, diff);
}

/// Fused Dual-Pol SAR False-Color dB ([VV_dB, VH_dB, VV_dB - VH_dB]) -> 3 planar f32 bands.
@compute @workgroup_size(16, 16, 1)
fn sar_rgb_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let uv = eval_uv(px, py);
    let plane_pix = params.dst_w * params.dst_h;
    let pix = py * params.dst_w + px;
    let p_vv = sample_band(0u, uv.x, uv.y);
    let p_vh = sample_band(1u, uv.x, uv.y);
    var vv = nan_f32();
    var vh = nan_f32();
    var diff = nan_f32();
    if (is_finite_f32(p_vv) && p_vv > 0.0) {
        vv = 10.0 * log(p_vv) * INV_LN10;
    }
    if (is_finite_f32(p_vh) && p_vh > 0.0) {
        vh = 10.0 * log(p_vh) * INV_LN10;
    }
    if (is_finite_f32(vv) && is_finite_f32(vh)) {
        diff = vv - vh;
    }
    dst_words[pix] = bitcast<u32>(vv);
    dst_words[plane_pix + pix] = bitcast<u32>(vh);
    dst_words[2u * plane_pix + pix] = bitcast<u32>(diff);
}

/// Fused 3-expression CustomExprRgb (`[prog_r, prog_g, prog_b]`) -> rescale ->
/// Gamma/Sigmoidal LUT -> CIE LCH Saturation -> RGBA8.
/// `params.num_instrs` packs `len_r | (len_g << 8u) | (len_b << 16u)`.
@compute @workgroup_size(16, 16, 1)
fn expr_rgb_color_formula_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }

    let uv = eval_uv(px, py);
    let out_idx = py * params.dst_w + px;
    if (!is_finite_f32(uv.x) || !is_finite_f32(uv.y)) {
        dst_words[out_idx] = 0u;
        return;
    }
    var bvals: array<f32, EXPR_VM_MAX_BANDS>;
    let nb = min(params.num_bands, EXPR_VM_MAX_BANDS);
    for (var b: u32 = 0u; b < EXPR_VM_MAX_BANDS; b = b + 1u) {
        if (b < nb) {
            bvals[b] = sample_band(b, uv.x, uv.y);
        } else {
            bvals[b] = nan_f32();
        }
    }

    let len0 = params.num_instrs & 0xffu;
    let len1 = (params.num_instrs >> 8u) & 0xffu;
    let len2 = (params.num_instrs >> 16u) & 0xffu;
    let vr = eval_expr_vm_range(&bvals, 0u, len0);
    let vg = eval_expr_vm_range(&bvals, len0, len0 + len1);
    let vb = eval_expr_vm_range(&bvals, len0 + len1, len0 + len1 + len2);

    let r_ok = is_finite_f32(vr);
    let g_ok = is_finite_f32(vg);
    let b_ok = is_finite_f32(vb);
    if (!r_ok && !g_ok && !b_ok) {
        dst_words[out_idx] = 0u;
        return;
    }

    let r_val = select(params.rgb_nodata_fill.x, vr, r_ok);
    let g_val = select(params.rgb_nodata_fill.y, vg, g_ok);
    let b_val = select(params.rgb_nodata_fill.z, vb, b_ok);
    dst_words[out_idx] = pack_rgb_formula(r_val, g_val, b_val);
}

/// Multi-band planar `(num_bands, dst_h, dst_w)` Float32 resampling for scientific `.npy` / `.tif`
/// ML tensor cubes (3D Z-dispatch over `gid.z in 0..params.num_bands`).
@compute @workgroup_size(16, 16, 1)
fn multiband_resample_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    let band = gid.z;
    if (px >= params.dst_w || py >= params.dst_h || band >= params.num_bands) {
        return;
    }
    let uv = eval_uv(px, py);
    let val = sample_band(band, uv.x, uv.y);
    let plane_pix = params.dst_w * params.dst_h;
    dst_words[band * plane_pix + py * params.dst_w + px] = bitcast<u32>(val);
}

/// Planar `(3, dst_h, dst_w)` Float32 evaluation for 3-expression `CustomExprRgb` `.npy` / `.tif`.
@compute @workgroup_size(16, 16, 1)
fn expr_rgb_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let uv = eval_uv(px, py);
    let plane_pix = params.dst_w * params.dst_h;
    let pix = py * params.dst_w + px;
    if (!is_finite_f32(uv.x) || !is_finite_f32(uv.y)) {
        let nan_bits = bitcast<u32>(nan_f32());
        dst_words[pix] = nan_bits;
        dst_words[plane_pix + pix] = nan_bits;
        dst_words[2u * plane_pix + pix] = nan_bits;
        return;
    }
    var bvals: array<f32, EXPR_VM_MAX_BANDS>;
    let nb = min(params.num_bands, EXPR_VM_MAX_BANDS);
    for (var b: u32 = 0u; b < EXPR_VM_MAX_BANDS; b = b + 1u) {
        if (b < nb) {
            bvals[b] = sample_band(b, uv.x, uv.y);
        } else {
            bvals[b] = nan_f32();
        }
    }
    let len0 = params.num_instrs & 0xffu;
    let len1 = (params.num_instrs >> 8u) & 0xffu;
    let len2 = (params.num_instrs >> 16u) & 0xffu;
    let vr = eval_expr_vm_range(&bvals, 0u, len0);
    let vg = eval_expr_vm_range(&bvals, len0, len0 + len1);
    let vb = eval_expr_vm_range(&bvals, len0 + len1, len0 + len1 + len2);
    dst_words[pix] = bitcast<u32>(vr);
    dst_words[plane_pix + pix] = bitcast<u32>(vg);
    dst_words[2u * plane_pix + pix] = bitcast<u32>(vb);
}

/// Planar `(3, dst_h, dst_w)` Float32 evaluation for Lupton `asinh` RGB stretch `.npy` / `.f32`.
@compute @workgroup_size(16, 16, 1)
fn lupton_rgb_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let uv = eval_uv(px, py);
    let plane_pix = params.dst_w * params.dst_h;
    let pix = py * params.dst_w + px;
    var vr: f32;
    var vg: f32;
    var vb: f32;
    if (params.scale_x > 1.0 || params.scale_y > 1.0) {
        let rgb = sample_widened_rgb(params.resample_mode, uv.x, uv.y, params.scale_x, params.scale_y);
        vr = rgb.x;
        vg = rgb.y;
        vb = rgb.z;
    } else {
        vr = sample_band(0u, uv.x, uv.y);
        vg = sample_band(1u, uv.x, uv.y);
        vb = sample_band(2u, uv.x, uv.y);
    }
    let r_ok = is_finite_f32(vr);
    let g_ok = is_finite_f32(vg);
    let b_ok = is_finite_f32(vb);
    if (!r_ok && !g_ok && !b_ok) {
        let nan_bits = bitcast<u32>(nan_f32());
        dst_words[pix] = nan_bits;
        dst_words[plane_pix + pix] = nan_bits;
        dst_words[2u * plane_pix + pix] = nan_bits;
        return;
    }
    let r_val = select(params.rgb_nodata_fill.x, vr, r_ok);
    let g_val = select(params.rgb_nodata_fill.y, vg, g_ok);
    let b_val = select(params.rgb_nodata_fill.z, vb, b_ok);
    let lup = eval_lupton_rgb(r_val, g_val, b_val);
    dst_words[pix] = bitcast<u32>(lup.x);
    dst_words[plane_pix + pix] = bitcast<u32>(lup.y);
    dst_words[2u * plane_pix + pix] = bitcast<u32>(lup.z);
}

/// 1:1 source-pixel ExprVM evaluation -> intermediate `GpuSlab` (`dst_words` of size `src_w * src_h`),
/// matching `cogzilla_kernel::band_math_blocks` (NaN if any band is NaN, else `band_math_nan_to_num`).
@compute @workgroup_size(16, 16, 1)
fn expr_eval_slab_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.src_w || py >= params.src_h) {
        return;
    }
    var bvals: array<f32, EXPR_VM_MAX_BANDS>;
    let nb = min(params.num_bands, EXPR_VM_MAX_BANDS);
    var missing = false;
    for (var b: u32 = 0u; b < EXPR_VM_MAX_BANDS; b = b + 1u) {
        if (b < nb) {
            let v = bands_slab[b * params.band_stride + py * params.src_stride + px];
            if (is_nan_f32(v)) {
                missing = true;
            }
            bvals[b] = v;
        } else {
            bvals[b] = nan_f32();
        }
    }
    var out_val: f32;
    if (missing) {
        out_val = nan_f32();
    } else {
        let v = eval_expr_vm_range(&bvals, 0u, params.num_instrs);
        if (is_finite_f32(v)) {
            out_val = v;
        } else if (is_nan_f32(v)) {
            out_val = 0.0;
        } else if (v > 0.0) {
            out_val = 3.402823466e+38;
        } else {
            out_val = -3.402823466e+38;
        }
    }
    dst_words[py * params.src_w + px] = bitcast<u32>(out_val);
}

// ============================================================================
// Dual-CoordPlan Pansharpening (`pansharpen_rgba8` / `pansharpen_f32`, #726/#806)
//   @group(0): MS 3- or 4-band slab `[R, G, B, (NIR)]` + MS CoordPlan + ExprParams
//   @group(1): PAN 1-band slab + PAN CoordPlan + PanParams
// ============================================================================

struct PanParams {
    pan_src_w: u32,
    pan_src_h: u32,
    pan_src_stride: u32,
    dst_w: u32,
    dst_h: u32,
    pan_resample_mode: u32,
    pan_coord_mode: u32,
    /// 0 = Brovey/Weighted multiplicative, 1 = IHS additive
    method: u32,
    has_nir: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    weights: vec4<f32>,
}

@group(1) @binding(0) var<uniform> pan_params: PanParams;
@group(1) @binding(1) var<storage, read> pan_slab: array<f32>;
@group(1) @binding(2) var<storage, read> pan_u_coords: array<f32>;
@group(1) @binding(3) var<storage, read> pan_v_coords: array<f32>;

fn eval_pan_uv(px: u32, py: u32) -> vec2<f32> {
    if (pan_params.pan_coord_mode == 0u) {
        return vec2<f32>(pan_u_coords[px], pan_v_coords[py]);
    } else if (pan_params.pan_coord_mode == 1u) {
        let gx_f = f32(px) * 16.0 / f32(pan_params.dst_w);
        let gy_f = f32(py) * 16.0 / f32(pan_params.dst_h);
        let gx = min(u32(gx_f), 15u);
        let gy = min(u32(gy_f), 15u);
        let tx = gx_f - f32(gx);
        let ty = gy_f - f32(gy);
        let r0 = gy * 17u + gx;
        let r1 = (gy + 1u) * 17u + gx;
        let u_l = pan_u_coords[r0] + (pan_u_coords[r1] - pan_u_coords[r0]) * ty;
        let u_r = pan_u_coords[r0 + 1u] + (pan_u_coords[r1 + 1u] - pan_u_coords[r0 + 1u]) * ty;
        let v_l = pan_v_coords[r0] + (pan_v_coords[r1] - pan_v_coords[r0]) * ty;
        let v_r = pan_v_coords[r0 + 1u] + (pan_v_coords[r1 + 1u] - pan_v_coords[r0 + 1u]) * ty;
        return vec2<f32>(u_l + (u_r - u_l) * tx, v_l + (v_r - v_l) * tx);
    } else if (pan_params.pan_coord_mode == 2u) {
        let idx = py * pan_params.dst_w + px;
        return vec2<f32>(pan_u_coords[idx], pan_v_coords[idx]);
    } else if (pan_params.pan_coord_mode == 3u) {
        let idx = py * pan_params.dst_w + px;
        let word = bitcast<u32>(pan_v_coords[idx >> 5u]);
        if ((word & (1u << (idx & 31u))) == 0u) {
            return vec2<f32>(nan_f32(), nan_f32());
        }
        return vec2<f32>(pan_u_coords[px], pan_u_coords[pan_params.dst_w + py]);
    } else {
        let idx = py * pan_params.dst_w + px;
        let word = bitcast<u32>(pan_v_coords[idx >> 5u]);
        if ((word & (1u << (idx & 31u))) == 0u) {
            return vec2<f32>(nan_f32(), nan_f32());
        }
        let gx_f = f32(px) * 16.0 / f32(pan_params.dst_w);
        let gy_f = f32(py) * 16.0 / f32(pan_params.dst_h);
        let gx = min(u32(gx_f), 15u);
        let gy = min(u32(gy_f), 15u);
        let tx = gx_f - f32(gx);
        let ty = gy_f - f32(gy);
        let r0 = gy * 17u + gx;
        let r1 = (gy + 1u) * 17u + gx;
        let u_l = pan_u_coords[r0] + (pan_u_coords[r1] - pan_u_coords[r0]) * ty;
        let u_r = pan_u_coords[r0 + 1u] + (pan_u_coords[r1 + 1u] - pan_u_coords[r0 + 1u]) * ty;
        let v_l = pan_u_coords[289u + r0] + (pan_u_coords[289u + r1] - pan_u_coords[289u + r0]) * ty;
        let v_r = pan_u_coords[289u + r0 + 1u] + (pan_u_coords[289u + r1 + 1u] - pan_u_coords[289u + r0 + 1u]) * ty;
        return vec2<f32>(u_l + (u_r - u_l) * tx, v_l + (v_r - v_l) * tx);
    }
}

fn pan_sample_checked(x: i32, y: i32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(pan_params.pan_src_w) || y >= i32(pan_params.pan_src_h)) {
        return nan_f32();
    }
    return pan_slab[u32(y) * pan_params.pan_src_stride + u32(x)];
}

fn pan_sample_bilinear_raw(u: f32, v: f32) -> f32 {
    let x0_f = floor(u);
    let y0_f = floor(v);
    let x0 = i32(x0_f);
    let y0 = i32(y0_f);
    let fx = u - x0_f;
    let fy = v - y0_f;

    let v00 = pan_sample_checked(x0, y0);
    let v10 = pan_sample_checked(x0 + 1, y0);
    let v01 = pan_sample_checked(x0, y0 + 1);
    let v11 = pan_sample_checked(x0 + 1, y0 + 1);

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    let w_lim = i32(pan_params.pan_src_w);
    let h_lim = i32(pan_params.pan_src_h);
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

fn pan_sample_cubic(u: f32, v: f32) -> f32 {
    if (!dims_contain_sample(u, v, pan_params.pan_src_w, pan_params.pan_src_h)) {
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
            let s = pan_sample_checked(x0 + i - 1, ry);
            if (is_nan_f32(s)) {
                return pan_sample_bilinear_raw(u, v);
            }
            row_acc += s * wx[i];
        }
        acc += row_acc * wy[j];
    }
    return acc;
}

fn pan_sample_lanczos3(u: f32, v: f32) -> f32 {
    if (!dims_contain_sample(u, v, pan_params.pan_src_w, pan_params.pan_src_h)) {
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
            let s = pan_sample_checked(x0 + i - 2, ry);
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
    return pan_sample_bilinear_raw(u, v);
}

fn sample_pan(u: f32, v: f32) -> f32 {
    if (pan_params.pan_resample_mode == 0u) {
        if (!dims_contain_sample(u, v, pan_params.pan_src_w, pan_params.pan_src_h)) {
            return nan_f32();
        }
        return pan_sample_bilinear_raw(u, v);
    } else if (pan_params.pan_resample_mode == 1u) {
        return pan_sample_cubic(u, v);
    } else if (pan_params.pan_resample_mode == 3u) {
        if (!dims_contain_sample(u, v, pan_params.pan_src_w, pan_params.pan_src_h)) {
            return nan_f32();
        }
        return pan_sample_checked(i32(floor(u + 0.5)), i32(floor(v + 0.5)));
    } else {
        return pan_sample_lanczos3(u, v);
    }
}

fn eval_pansharpen_pixel(px: u32, py: u32) -> vec3<f32> {
    let ms_uv = eval_uv(px, py);
    let pan_uv = eval_pan_uv(px, py);
    let r = sample_band(0u, ms_uv.x, ms_uv.y);
    let g = sample_band(1u, ms_uv.x, ms_uv.y);
    let b = sample_band(2u, ms_uv.x, ms_uv.y);
    var nir = 0.0;
    if (pan_params.has_nir != 0u) {
        nir = sample_band(3u, ms_uv.x, ms_uv.y);
    }
    let pan = sample_pan(pan_uv.x, pan_uv.y);

    if (!is_finite_f32(r)
        || !is_finite_f32(g)
        || !is_finite_f32(b)
        || !is_finite_f32(pan)
        || (pan_params.has_nir != 0u && !is_finite_f32(nir))) {
        return vec3<f32>(nan_f32(), nan_f32(), nan_f32());
    }

    let pseudo_pan = dot(pan_params.weights, vec4<f32>(r, g, b, nir));
    if (pan_params.method == 0u) {
        if (pseudo_pan <= 1e-6) {
            return vec3<f32>(max(r, 0.0), max(g, 0.0), max(b, 0.0));
        }
        let gain = pan / pseudo_pan;
        return vec3<f32>(r * gain, g * gain, b * gain);
    } else if (pan_params.method == 1u) {
        let delta = pan - pseudo_pan;
        if (r >= 0.0 && g >= 0.0 && b >= 0.0 && pan >= 0.0) {
            return vec3<f32>(max(r + delta, 0.0), max(g + delta, 0.0), max(b + delta, 0.0));
        }
        return vec3<f32>(r + delta, g + delta, b + delta);
    }
    return vec3<f32>(nan_f32(), nan_f32(), nan_f32());
}

/// Dual-CoordPlan fused pansharpening -> per-channel rescale -> ColorFormula -> RGBA8.
@compute @workgroup_size(16, 16, 1)
fn pansharpen_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let out_idx = py * params.dst_w + px;
    let rgb = eval_pansharpen_pixel(px, py);
    if (!is_finite_f32(rgb.x) || !is_finite_f32(rgb.y) || !is_finite_f32(rgb.z)) {
        dst_words[out_idx] = 0u;
        return;
    }
    dst_words[out_idx] = pack_rgb_formula(rgb.x, rgb.y, rgb.z);
}

/// Dual-CoordPlan fused pansharpening -> 3 planar f32 bands (`[R, G, B]`).
@compute @workgroup_size(16, 16, 1)
fn pansharpen_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let plane_pix = params.dst_w * params.dst_h;
    let pix = py * params.dst_w + px;
    let rgb = eval_pansharpen_pixel(px, py);
    dst_words[pix] = bitcast<u32>(rgb.x);
    dst_words[plane_pix + pix] = bitcast<u32>(rgb.y);
    dst_words[2u * plane_pix + pix] = bitcast<u32>(rgb.z);
}
