// 1-Submit 3D (T, H, W) Welford & Streaming Chan-Merge Temporal Cube Reducer (#729 / #806).
//
// Avoids f32 catastrophic cancellation on large DC offsets (~300 K / ~1000 hPa) via:
//   1. First-valid-sample anchor shifting: y' = y - y_anchor (Sterbenz cancellation)
//   2. Centered chronological timestamps: t_val = t - t_anchor (prepared on CPU)
//   3. Portable 48-bit double-float (df = vec2<f32>(hi, lo)) arithmetic (no WGSL f64 required)
//   4. Exact Chan's parallel Welford/OLS merge across shard groups and streaming Zarr batches.

struct TemporalParams {
    width: u32,
    height: u32,
    state_row_stride: u32,
    state_base: u32,
    num_slices: u32,
    merge_mode: u32,
    op: u32,
    num_groups: u32,
    group_state_stride: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct SliceMeta {
    t_val: f32,
    is_last: u32,
}

struct WelfordState {
    n: u32,
    y_anchor: f32,
    last_y: f32,
    flags: u32,
    min_val: f32,
    max_val: f32,
    mean_y_hi: f32,
    mean_y_lo: f32,
    m2_y_hi: f32,
    m2_y_lo: f32,
    mean_t_hi: f32,
    mean_t_lo: f32,
    m2_t_hi: f32,
    m2_t_lo: f32,
    c_ty_hi: f32,
    c_ty_lo: f32,
}

@group(0) @binding(0) var<uniform> params: TemporalParams;
@group(0) @binding(1) var<storage, read> cube_slices: array<f32>;
@group(0) @binding(2) var<storage, read> slice_meta: array<SliceMeta>;
@group(0) @binding(3) var<storage, read_write> states: array<WelfordState>;
@group(0) @binding(4) var<storage, read_write> out_f32: array<f32>;

fn df_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    return vec2<f32>(s, e);
}

fn df_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let e = b - (s - a);
    return vec2<f32>(s, e);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = df_two_sum(a.x, b.x);
    let t = s.y + a.y + b.y;
    return df_quick_two_sum(s.x, t);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y));
}

fn df_two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let err = fma(a, b, -p);
    return vec2<f32>(p, err);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = df_two_prod(a.x, b.x);
    let e = p.y + a.x * b.y + a.y * b.x;
    return df_quick_two_sum(p.x, e);
}

fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = a.x / b.x;
    let r = df_sub(a, df_mul(b, vec2<f32>(q1, 0.0)));
    let q2 = r.x / b.x;
    let r2 = df_sub(r, df_mul(b, vec2<f32>(q2, 0.0)));
    let q3 = r2.x / b.x;
    let q12 = df_quick_two_sum(q1, q2);
    return df_add(q12, vec2<f32>(q3, 0.0));
}

// The scale is a positive power of two. Its IEEE exponent fits in
// unused flag bits, keeping the persistent state at 64 bytes per pixel.
fn state_scale(flags: u32) -> f32 {
    return max(1.0, bitcast<f32>(flags & 0x7f800000u));
}

fn zero_state() -> WelfordState {
    return WelfordState(
        0u,
        0.0,
        nan_f32(),
        0u,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    );
}

fn chan_merge(a: WelfordState, b: WelfordState) -> WelfordState {
    if (b.n == 0u) {
        var out = a;
        if ((b.flags & 1u) != 0u) {
            out.last_y = b.last_y;
            out.flags = out.flags | 1u;
        }
        if ((out.flags & 2u) == 0u && (b.flags & 2u) != 0u) {
            out.y_anchor = b.y_anchor;
            out.flags = out.flags | 2u;
        }
        return out;
    }
    if (a.n == 0u) {
        var out = b;
        if ((b.flags & 1u) == 0u && (a.flags & 1u) != 0u) {
            out.last_y = a.last_y;
            out.flags = out.flags | 1u;
        }
        return out;
    }

    let n_new = a.n + b.n;
    let n_new_df = vec2<f32>(f32(n_new), 0.0);
    let na_df = vec2<f32>(f32(a.n), 0.0);
    let nb_df = vec2<f32>(f32(b.n), 0.0);
    let w_b = df_div(nb_df, n_new_df);
    let cross_w = df_mul(na_df, w_b);

    // Both states share the same y_anchor written in temporal_welford_shift, so mean_y is
    // already measured in the exact same shifted frame without anchor reassociation.
    let mean_ya = vec2<f32>(a.mean_y_hi, a.mean_y_lo);
    let mean_yb = vec2<f32>(b.mean_y_hi, b.mean_y_lo);
    let dy = df_sub(mean_yb, mean_ya);

    let mean_ta = vec2<f32>(a.mean_t_hi, a.mean_t_lo);
    let mean_tb = vec2<f32>(b.mean_t_hi, b.mean_t_lo);
    let dt = df_sub(mean_tb, mean_ta);

    let mean_y_new = df_add(mean_ya, df_mul(dy, w_b));
    let mean_t_new = df_add(mean_ta, df_mul(dt, w_b));

    let m2_y_new = df_add(
        df_add(vec2<f32>(a.m2_y_hi, a.m2_y_lo), vec2<f32>(b.m2_y_hi, b.m2_y_lo)),
        df_mul(cross_w, df_mul(dy, dy)),
    );
    let m2_t_new = df_add(
        df_add(vec2<f32>(a.m2_t_hi, a.m2_t_lo), vec2<f32>(b.m2_t_hi, b.m2_t_lo)),
        df_mul(cross_w, df_mul(dt, dt)),
    );
    let c_ty_new = df_add(
        df_add(vec2<f32>(a.c_ty_hi, a.c_ty_lo), vec2<f32>(b.c_ty_hi, b.c_ty_lo)),
        df_mul(cross_w, df_mul(dt, dy)),
    );

    var out_last = a.last_y;
    var out_flags = a.flags | (b.flags & 2u);
    if ((b.flags & 1u) != 0u) {
        out_last = b.last_y;
        out_flags = out_flags | 1u;
    }

    return WelfordState(
        n_new,
        select(b.y_anchor, a.y_anchor, (a.flags & 2u) != 0u),
        out_last,
        out_flags,
        min(a.min_val, b.min_val),
        max(a.max_val, b.max_val),
        mean_y_new.x,
        mean_y_new.y,
        m2_y_new.x,
        m2_y_new.y,
        mean_t_new.x,
        mean_t_new.y,
        m2_t_new.x,
        m2_t_new.y,
        c_ty_new.x,
        c_ty_new.y,
    );
}

@compute @workgroup_size(16, 16, 1)
fn temporal_welford_shift(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.width || py >= params.height) {
        return;
    }
    let pix = py * params.width + px;
    let plane_stride = params.width * params.height;
    let s_idx = params.state_base + py * params.state_row_stride + px;

    var st: WelfordState = zero_state();
    if (params.merge_mode != 0u) {
        st = states[s_idx];
    }

    let old_scale = state_scale(st.flags);
    var peak = 0.0;
    var t_sum = vec2<f32>(0.0);
    var count = 0u;
    for (var k = 0u; k < params.num_slices; k++) {
        let y = cube_slices[k * plane_stride + pix];
        if (is_finite_f32(y)) {
            peak = max(peak, abs(y));
            t_sum = df_add(t_sum, vec2<f32>(slice_meta[k].t_val, 0.0));
            count++;
            if ((st.flags & 2u) == 0u) {
                st.y_anchor = y;
                st.flags |= 2u;
            }
        }
    }
    // Use the eventual output slot as scratch between passes. Only
    // valid observations contribute to this pixel's batch time center.
    out_f32[s_idx] = df_div(t_sum, vec2<f32>(f32(max(count, 1u)), 0.0)).x;

    // Convert the previous batch to the new frame before Chan merging.
    // Anchor, min and max remain in original units.
    let scale = max(old_scale, moment_scale(peak));
    st.flags = (st.flags & 3u) | bitcast<u32>(scale);
    if (scale != old_scale) {
        let ratio = old_scale / scale;
        st.last_y *= ratio;
        st.mean_y_hi *= ratio;
        st.mean_y_lo *= ratio;
        st.m2_y_hi = (st.m2_y_hi * ratio) * ratio;
        st.m2_y_lo = (st.m2_y_lo * ratio) * ratio;
        st.c_ty_hi *= ratio;
        st.c_ty_lo *= ratio;
    }

    states[s_idx] = st;
}

@compute @workgroup_size(16, 16, 1)
fn temporal_welford_accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    let g = gid.z;
    if (px >= params.width || py >= params.height || g >= params.num_groups) {
        return;
    }
    let k_start = (g * params.num_slices) / params.num_groups;
    let k_end = ((g + 1u) * params.num_slices) / params.num_groups;
    let pix = py * params.width + px;
    let plane_stride = params.width * params.height;
    let s_idx = params.state_base + py * params.state_row_stride + px;
    let base_st = states[s_idx];

    var st: WelfordState = zero_state();
    st.y_anchor = base_st.y_anchor;
    st.flags = base_st.flags & ~1u;
    let scale = state_scale(st.flags);
    let anchor = st.y_anchor / scale;
    var my_y = vec2<f32>(0.0, 0.0);
    var m2_y = vec2<f32>(0.0, 0.0);
    var my_t = vec2<f32>(0.0, 0.0);
    var m2_t = vec2<f32>(0.0, 0.0);
    var c_ty = vec2<f32>(0.0, 0.0);
    var t_residual = vec2<f32>(0.0);
    let center_t = out_f32[s_idx];

    for (var k: u32 = k_start; k < k_end; k = k + 1u) {
        let sample = cube_slices[k * plane_stride + pix];
        let y_u = sample / scale - anchor;
        let sm = slice_meta[k];
        if (sm.is_last != 0u) {
            st.flags = st.flags | 1u;
            st.last_y = select(nan_f32(), y_u, is_finite_f32(y_u));
        }
        if (!is_finite_f32(sample)) {
            continue;
        }
        let t_val = sm.t_val;
        // Center before multiplying. A large observation at the mean
        // timestamp must contribute zero even under Metal fast math.
        let centered_t = df_two_sum(t_val, -center_t);
        t_residual = df_add(t_residual, centered_t);
        c_ty = df_add(c_ty, df_mul(centered_t, df_two_sum(sample / scale, -anchor)));
        if (st.n == 0u) {
            st.n = 1u;
            st.min_val = sample;
            st.max_val = sample;
            my_y = vec2<f32>(y_u, 0.0);
            m2_y = vec2<f32>(0.0, 0.0);
            my_t = vec2<f32>(t_val, 0.0);
            m2_t = vec2<f32>(0.0, 0.0);
        } else {
            st.n = st.n + 1u;
            let inv_n = df_div(vec2<f32>(1.0, 0.0), vec2<f32>(f32(st.n), 0.0));
            let y_df = vec2<f32>(y_u, 0.0);
            let dy = df_sub(y_df, my_y);
            let dt = df_sub(vec2<f32>(t_val, 0.0), my_t);
            my_y = df_add(my_y, df_mul(dy, inv_n));
            my_t = df_add(my_t, df_mul(dt, inv_n));
            let dy2 = df_sub(y_df, my_y);
            m2_y = df_add(m2_y, df_mul(dy, dy2));
            let dt2 = df_sub(vec2<f32>(t_val, 0.0), my_t);
            m2_t = df_add(m2_t, df_mul(dt, dt2));
            st.min_val = min(st.min_val, sample);
            st.max_val = max(st.max_val, sample);
        }
    }

    // Correct for the rounded center without rereading the cube.
    c_ty = df_sub(c_ty, df_mul(t_residual, my_y));

    st.mean_y_hi = my_y.x;
    st.mean_y_lo = my_y.y;
    st.m2_y_hi = m2_y.x;
    st.m2_y_lo = m2_y.y;
    st.mean_t_hi = my_t.x;
    st.mean_t_lo = my_t.y;
    st.m2_t_hi = m2_t.x;
    st.m2_t_lo = m2_t.y;
    st.c_ty_hi = c_ty.x;
    st.c_ty_lo = c_ty.y;

    if (params.merge_mode != 0u) {
        states[s_idx] = chan_merge(base_st, st);
    } else {
        states[s_idx] = st;
    }
}

@compute @workgroup_size(16, 16, 1)
fn temporal_welford_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    if (px >= params.width || py >= params.height) {
        return;
    }
    let s_idx = params.state_base + py * params.state_row_stride + px;
    // The non-rectangular fallback dispatch (`width * height > total`) launches trailing
    // threads past the end of the exactly-sized grid buffers; cull them so they cannot race
    // on (clamped) out-of-bounds writes to the last element.
    if (s_idx >= arrayLength(&out_f32) || s_idx >= arrayLength(&states)) {
        return;
    }
    let st = states[s_idx];
    let n = st.n;
    let scale = state_scale(st.flags);

    var res = nan_f32();
    if (params.op == 0u) {
        // Mean
        if (n > 0u) {
            let m = df_add(vec2<f32>(st.y_anchor / scale, 0.0), vec2<f32>(st.mean_y_hi, st.mean_y_lo));
            res = m.x * scale;
        }
    } else if (params.op == 1u) {
        // Std
        if (n > 0u) {
            let var_df = df_div(vec2<f32>(st.m2_y_hi, st.m2_y_lo), vec2<f32>(f32(n), 0.0));
            res = sqrt(max(var_df.x, 0.0)) * scale;
        }
    } else if (params.op == 2u) {
        // Min
        if (n > 0u) {
            res = st.min_val;
        }
    } else if (params.op == 3u) {
        // Max
        if (n > 0u) {
            res = st.max_val;
        }
    } else if (params.op == 4u) {
        // TrendSlope
        let m2t_x = st.m2_t_hi;
        let cty_x = st.c_ty_hi;
        if (n >= 2u && m2t_x > 0.0 && is_finite_f32(m2t_x) && is_finite_f32(cty_x)) {
            let slope = df_div(vec2<f32>(st.c_ty_hi, st.c_ty_lo), vec2<f32>(st.m2_t_hi, st.m2_t_lo));
            res = slope.x * scale;
        }
    } else if (params.op == 5u) {
        // Anomaly (last_y and mean_y are both already anchor-shifted!)
        if (n > 0u && (st.flags & 1u) != 0u && is_finite_f32(st.last_y)) {
            let anom = df_sub(vec2<f32>(st.last_y, 0.0), vec2<f32>(st.mean_y_hi, st.mean_y_lo));
            res = anom.x * scale;
        }
    } else if (params.op == 6u) {
        // Zscore
        if (n >= 2u && (st.flags & 1u) != 0u && is_finite_f32(st.last_y)) {
            let var_df = df_div(vec2<f32>(st.m2_y_hi, st.m2_y_lo), vec2<f32>(f32(n), 0.0));
            let std_val = sqrt(max(var_df.x, 0.0));
            if (std_val > 0.0 && is_finite_f32(std_val)) {
                let anom = df_sub(vec2<f32>(st.last_y, 0.0), vec2<f32>(st.mean_y_hi, st.mean_y_lo));
                let z = df_div(anom, vec2<f32>(std_val, 0.0));
                res = z.x;
            }
        }
    }

    out_f32[s_idx] = res;
}
