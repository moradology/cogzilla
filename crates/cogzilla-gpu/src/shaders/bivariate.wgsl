/// 2-band bivariate 256x256 RGBA8 LUT lookup (`bivariate_rgba8`).
/// Channel 0 (X) uses `params.rgb_min.x` / `params.rgb_inv_255.x`;
/// Channel 1 (Y) uses `params.rgb_min.y` / `params.rgb_inv_255.y`.
@compute @workgroup_size(16, 16, 1)
fn bivariate_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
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

    let vx = sample_band(0u, uv.x, uv.y);
    let vy = sample_band(1u, uv.x, uv.y);
    if (!is_finite_f32(vx) || !is_finite_f32(vy)) {
        dst_words[out_idx] = 0u;
        return;
    }

    let xi = u32(clamp((vx - params.rgb_min.x) * params.rgb_inv_255.x, 0.0, 255.0));
    let yi = u32(clamp((vy - params.rgb_min.y) * params.rgb_inv_255.y, 0.0, 255.0));
    dst_words[out_idx] = lut_u32[yi * 256u + xi];
}

/// 2-expression bivariate 256x256 RGBA8 LUT lookup (`expr_bivariate_rgba8`).
/// `params.num_instrs` packs `len_x | (len_y << 8u)`.
@compute @workgroup_size(16, 16, 1)
fn expr_bivariate_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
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

    var bvals: array<f32, 8>;
    let nb = min(params.num_bands, 8u);
    for (var b: u32 = 0u; b < nb; b = b + 1u) {
        bvals[b] = sample_band(b, uv.x, uv.y);
    }

    let len0 = params.num_instrs & 0xffu;
    let len1 = (params.num_instrs >> 8u) & 0xffu;
    let vx = eval_expr_vm_range(&bvals, 0u, len0);
    let vy = eval_expr_vm_range(&bvals, len0, len0 + len1);
    if (!is_finite_f32(vx) || !is_finite_f32(vy)) {
        dst_words[out_idx] = 0u;
        return;
    }

    let xi = u32(clamp((vx - params.rgb_min.x) * params.rgb_inv_255.x, 0.0, 255.0));
    let yi = u32(clamp((vy - params.rgb_min.y) * params.rgb_inv_255.y, 0.0, 255.0));
    dst_words[out_idx] = lut_u32[yi * 256u + xi];
}
