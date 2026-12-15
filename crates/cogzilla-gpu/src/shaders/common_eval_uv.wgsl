fn eval_uv(px: u32, py: u32) -> vec2<f32> {
    if (params.coord_mode == 0u) {
        return vec2<f32>(u_coords[px], v_coords[py]);
    } else if (params.coord_mode == 1u || params.coord_mode == 4u) {
        // Masked grids pack both 289-knot planes in u_coords.
        let masked = params.coord_mode == 4u;
        if (masked) {
            let idx = py * params.dst_w + px;
            let word = bitcast<u32>(v_coords[idx >> 5u]);
            if ((word & (1u << (idx & 31u))) == 0u) {
                return vec2<f32>(nan_f32(), nan_f32());
            }
        }
        let x = grid_axis(px, params.dst_w);
        let y = grid_axis(py, params.dst_h);
        let r0 = y.x * 17u + x.x;
        let r1 = r0 + 17u;
        let tx = f32(x.y) / f32(params.dst_w);
        let ty = f32(y.y) / f32(params.dst_h);
        let u_l = u_coords[r0] + (u_coords[r1] - u_coords[r0]) * ty;
        let u_r = u_coords[r0 + 1u] + (u_coords[r1 + 1u] - u_coords[r0 + 1u]) * ty;
        var v_l: f32;
        var v_r: f32;
        if (masked) {
            v_l = u_coords[289u + r0] + (u_coords[289u + r1] - u_coords[289u + r0]) * ty;
            v_r = u_coords[289u + r0 + 1u] + (u_coords[289u + r1 + 1u] - u_coords[289u + r0 + 1u]) * ty;
        } else {
            v_l = v_coords[r0] + (v_coords[r1] - v_coords[r0]) * ty;
            v_r = v_coords[r0 + 1u] + (v_coords[r1 + 1u] - v_coords[r0 + 1u]) * ty;
        }
        return vec2<f32>(u_l + (u_r - u_l) * tx, v_l + (v_r - v_l) * tx);
    } else if (params.coord_mode == 2u) {
        let idx = py * params.dst_w + px;
        return vec2<f32>(u_coords[idx], v_coords[idx]);
    } else if (params.coord_mode == 3u) {
        // SeparableMasked: u_coords = [u_cols (dst_w), v_rows (dst_h)], v_coords = 1-bit mask
        let idx = py * params.dst_w + px;
        let word = bitcast<u32>(v_coords[idx >> 5u]);
        if ((word & (1u << (idx & 31u))) == 0u) {
            return vec2<f32>(nan_f32(), nan_f32());
        }
        return vec2<f32>(u_coords[px], u_coords[params.dst_w + py]);
    } else {
        // coord_mode == 5u: 1:1 identity pixel grid for multi-pass post-processing
        return vec2<f32>(f32(px), f32(py));
    }
}

// A singleton axis has no step for extrapolation. Its halo is missing.
fn eval_uv_extrap_col(ix: i32, cy: u32) -> vec2<f32> {
    let w = i32(params.dst_w);
    if (ix < 0) {
        let u0 = eval_uv(0u, cy);
        if (w >= 2) {
            return u0 + f32(-ix) * (u0 - eval_uv(1u, cy));
        }
        return vec2<f32>(nan_f32());
    }
    if (ix >= w) {
        let u1 = eval_uv(u32(w - 1), cy);
        if (w >= 2) {
            return u1 + f32(ix - (w - 1)) * (u1 - eval_uv(u32(w - 2), cy));
        }
        return vec2<f32>(nan_f32());
    }
    return eval_uv(u32(ix), cy);
}

fn eval_uv_extrap_r(ix: i32, iy: i32) -> vec2<f32> {
    let h = i32(params.dst_h);
    if (iy < 0) {
        let uv0 = eval_uv_extrap_col(ix, 0u);
        if (h >= 2) {
            return uv0 + f32(-iy) * (uv0 - eval_uv_extrap_col(ix, 1u));
        }
        return vec2<f32>(nan_f32());
    }
    if (iy >= h) {
        let uv1 = eval_uv_extrap_col(ix, u32(h - 1));
        if (h >= 2) {
            return uv1 + f32(iy - (h - 1)) * (uv1 - eval_uv_extrap_col(ix, u32(h - 2)));
        }
        return vec2<f32>(nan_f32());
    }
    return eval_uv_extrap_col(ix, u32(iy));
}

// Quotient and remainder of i * 16 / n for i < n, as in cogzilla_raster::grid.
fn grid_axis(i: u32, n: u32) -> vec2<u32> {
    if (i <= 0x0fffffffu) {
        let scaled = i * 16u;
        let cell = scaled / n;
        return vec2<u32>(cell, scaled - cell * n);
    }
    // For very long axes, double the remainder four times without overflowing u32.
    var cell = 0u;
    var rem = i;
    for (var bit = 0u; bit < 4u; bit++) {
        cell *= 2u;
        if (rem >= n - rem) {
            rem -= n - rem;
            cell += 1u;
        } else {
            rem *= 2u;
        }
    }
    return vec2<u32>(cell, rem);
}
