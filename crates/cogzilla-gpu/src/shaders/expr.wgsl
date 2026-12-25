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
    rescale_min: f32,
    rescale_max: f32,
    inv_range_255: f32,
    nodata_merged: u32,
    saturation: f32,
    rgb_min: vec4<f32>,
    rgb_max: vec4<f32>,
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
        let ix = nearest_coord(u);
        let iy = nearest_coord(v);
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
    // As in sample_bilinear_raw, equal taps return their value.
    var tap = vec3<f32>(nan_f32(), nan_f32(), nan_f32());
    var equal = vec3<bool>(true, true, true);
    for (var y: i32 = y0; y <= y1; y = y + 1) {
        let wy = conv_kernel_weight(mode, (f32(y) - v) * inv_sy);
        wys += wy;
        if (y < 0 || y >= h_lim) {
            continue;
        }
        in_wy += wy;
        // An infinite tap of zero weight must not make the sum NaN.
        if (wy == 0.0) { continue; }
        let row_off = u32(y) * params.src_stride;
        var rs = vec3<f32>(0.0, 0.0, 0.0);
        var rw = vec3<f32>(0.0, 0.0, 0.0);
        for (var x: i32 = x_lo; x <= x_hi; x = x + 1) {
            let wx = wx_buf[u32(x - x_lo)];
            if (wx == 0.0) { continue; }
            let idx = row_off + u32(x);
            let s0 = bands_slab[idx];
            let s1 = bands_slab[b1 + idx];
            let s2 = bands_slab[b2 + idx];
            if (!is_nan_f32(s0)) { equal.x = equal.x && (is_nan_f32(tap.x) || s0 == tap.x); tap.x = s0; rs.x += s0 * wx; rw.x += wx; }
            if (!is_nan_f32(s1)) { equal.y = equal.y && (is_nan_f32(tap.y) || s1 == tap.y); tap.y = s1; rs.y += s1 * wx; rw.y += wx; }
            if (!is_nan_f32(s2)) { equal.z = equal.z && (is_nan_f32(tap.z) || s2 == tap.z); tap.z = s2; rs.z += s2 * wx; rw.z += wx; }
        }
        sum += rs * wy;
        wsum += rw * wy;
    }

    let wtot = wxs * wys;
    let in_wtot = in_wx * in_wy;
    var out = vec3<f32>(nan_f32(), nan_f32(), nan_f32());
    if (mode == 0u) {
        let ix = nearest_coord(u);
        let iy = nearest_coord(v);
        if (positive_kernel_valid(wsum.x, in_wtot, sample_checked(0u, ix, iy))) { out.x = select(sum.x / wsum.x, tap.x, equal.x); }
        if (positive_kernel_valid(wsum.y, in_wtot, sample_checked(1u, ix, iy))) { out.y = select(sum.y / wsum.y, tap.y, equal.y); }
        if (positive_kernel_valid(wsum.z, in_wtot, sample_checked(2u, ix, iy))) { out.z = select(sum.z / wsum.z, tap.z, equal.z); }
        return out;
    }
    if (signed_kernel_valid(wsum.x, wtot)) { out.x = select(sum.x / wsum.x, tap.x, equal.x); } else { out.x = sample_widened_band_pass(0u, 0u, u, v, sx, sy).x; }
    if (signed_kernel_valid(wsum.y, wtot)) { out.y = select(sum.y / wsum.y, tap.y, equal.y); } else { out.y = sample_widened_band_pass(1u, 0u, u, v, sx, sy).x; }
    if (signed_kernel_valid(wsum.z, wtot)) { out.z = select(sum.z / wsum.z, tap.z, equal.z); } else { out.z = sample_widened_band_pass(2u, 0u, u, v, sx, sy).x; }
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
    if (!is_finite_f32(val)) {
        dst_words[out_idx] = 0u;
    } else {
        let scaled = rescale_u8(val, params.rescale_min, params.rescale_max, params.inv_range_255);
        dst_words[out_idx] = lut_u32[scaled];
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
                if (is_finite_f32(val)) {
                    idx = quantize_nodata_indexed_u8(
                        val,
                        params.rescale_min,
                        params.rescale_max,
                        params.inv_range_255,
                        params.nodata_merged,
                    );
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
    let max_c = max(rl, max(gl, bl));
    if (i_val > 0.0 && is_finite_f32(i_val)) {
        let qi = q * i_val;
        if (qi > 0.0 && is_finite_f32(qi)) {
            let x = qi / stretch;
            let ax = select(log(2.0 * x), log(x + sqrt(x * x + 1.0)), x < 1e12);
            let s = ax / qi;
            if (is_finite_f32(s)) {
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
        } else if (max_c > 0.0 && is_finite_f32(max_c)) {
            // Large finite inputs where q * i_val overflows f32 saturate to normalized ratios.
            let inv_m = 1.0 / max_c;
            rf = rl * inv_m;
            gf = gl * inv_m;
            bf = bl * inv_m;
        }
    } else if (max_c > 0.0 && is_finite_f32(max_c)) {
        // Large finite inputs where rl + gl + bl overflows f32 saturate to normalized ratios.
        let inv_m = 1.0 / max_c;
        rf = rl * inv_m;
        gf = gl * inv_m;
        bf = bl * inv_m;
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
        r = rescale_u8(vr, params.rgb_min.x, params.rgb_max.x, params.rgb_inv_255.x);
        g = rescale_u8(vg, params.rgb_min.y, params.rgb_max.y, params.rgb_inv_255.y);
        b = rescale_u8(vb, params.rgb_min.z, params.rgb_max.z, params.rgb_inv_255.z);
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

fn sample_rgb_3bands(uv: vec2<f32>) -> vec3<f32> {
    if (params.scale_x > 1.0 || params.scale_y > 1.0) {
        return sample_widened_rgb(params.resample_mode, uv.x, uv.y, params.scale_x, params.scale_y);
    }
    return vec3<f32>(sample_band(0u, uv.x, uv.y), sample_band(1u, uv.x, uv.y), sample_band(2u, uv.x, uv.y));
}

fn pack_rgb_formula_checked(rgb: vec3<f32>) -> u32 {
    let r_ok = is_finite_f32(rgb.x);
    let g_ok = is_finite_f32(rgb.y);
    let b_ok = is_finite_f32(rgb.z);
    if (!r_ok && !g_ok && !b_ok) {
        return 0u;
    }
    let r_val = select(params.rgb_nodata_fill.x, rgb.x, r_ok);
    let g_val = select(params.rgb_nodata_fill.y, rgb.y, g_ok);
    let b_val = select(params.rgb_nodata_fill.z, rgb.z, b_ok);
    return pack_rgb_formula(r_val, g_val, b_val);
}

fn write_planar_rgb_f32(pix: u32, rgb: vec3<f32>) {
    let plane_pix = params.dst_w * params.dst_h;
    dst_words[pix] = bitcast<u32>(rgb.x);
    dst_words[plane_pix + pix] = bitcast<u32>(rgb.y);
    dst_words[2u * plane_pix + pix] = bitcast<u32>(rgb.z);
}

fn eval_expr_rgb_triplet(uv: vec2<f32>) -> vec3<f32> {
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
    let rgb = vec3<f32>(
        eval_expr_vm_range(&bvals, 0u, len0),
        eval_expr_vm_range(&bvals, len0, len0 + len1),
        eval_expr_vm_range(&bvals, len0 + len1, len0 + len1 + len2),
    );
    let valid = is_finite_f32(rgb.x) && is_finite_f32(rgb.y) && is_finite_f32(rgb.z);
    return select(vec3<f32>(nan_f32()), rgb, valid);
}

/// Fused 3-band RGB resample -> per-channel rescale -> Gamma/Sigmoidal LUT -> LCH Saturation -> RGBA8.
@compute @workgroup_size(16, 16, 1)
fn rgb_color_formula_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    dst_words[py * params.dst_w + px] = pack_rgb_formula_checked(sample_rgb_3bands(eval_uv(px, py)));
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
    dst_words[out_idx] = pack_rgb_formula(vv, vh, vv - vh);
}

/// Fused Dual-Pol SAR False-Color dB ([VV_dB, VH_dB, VV_dB - VH_dB]) -> 3 planar f32 bands,
/// all NaN unless both polarizations are finite and positive.
@compute @workgroup_size(16, 16, 1)
fn sar_rgb_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let uv = eval_uv(px, py);
    let p_vv = sample_band(0u, uv.x, uv.y);
    let p_vh = sample_band(1u, uv.x, uv.y);
    var rgb = vec3<f32>(nan_f32());
    if (is_finite_f32(p_vv) && is_finite_f32(p_vh) && p_vv > 0.0 && p_vh > 0.0) {
        let vv = 10.0 * log(p_vv) * INV_LN10;
        let vh = 10.0 * log(p_vh) * INV_LN10;
        rgb = vec3<f32>(vv, vh, vv - vh);
    }
    write_planar_rgb_f32(py * params.dst_w + px, rgb);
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
    dst_words[out_idx] = pack_rgb_formula_checked(eval_expr_rgb_triplet(uv));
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
    let val = sample_band_expr(band, uv.x, uv.y);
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
    let pix = py * params.dst_w + px;
    if (!is_finite_f32(uv.x) || !is_finite_f32(uv.y)) {
        write_planar_rgb_f32(pix, vec3<f32>(nan_f32()));
        return;
    }
    write_planar_rgb_f32(pix, eval_expr_rgb_triplet(uv));
}

/// Planar `(3, dst_h, dst_w)` Float32 evaluation for Lupton `asinh` RGB stretch `.npy` / `.f32`.
@compute @workgroup_size(16, 16, 1)
fn lupton_rgb_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let pix = py * params.dst_w + px;
    let rgb = sample_rgb_3bands(eval_uv(px, py));
    let r_ok = is_finite_f32(rgb.x);
    let g_ok = is_finite_f32(rgb.y);
    let b_ok = is_finite_f32(rgb.z);
    if (!r_ok && !g_ok && !b_ok) {
        write_planar_rgb_f32(pix, vec3<f32>(nan_f32()));
        return;
    }
    let r_val = select(params.rgb_nodata_fill.x, rgb.x, r_ok);
    let g_val = select(params.rgb_nodata_fill.y, rgb.y, g_ok);
    let b_val = select(params.rgb_nodata_fill.z, rgb.z, b_ok);
    write_planar_rgb_f32(pix, eval_lupton_rgb(r_val, g_val, b_val));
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

fn sample_pan(u: f32, v: f32) -> f32 {
    return pan_sample_fixed_band(0u, pan_params.pan_resample_mode, u, v);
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
        if (pseudo_pan <= 0.0) {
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
    write_planar_rgb_f32(py * params.dst_w + px, eval_pansharpen_pixel(px, py));
}
