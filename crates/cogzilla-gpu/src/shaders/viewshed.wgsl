// Polar Ray-Sweep Geodesic Viewshed Compute Kernel (2-Pass Single-Submit, #793).
//
// Pass 1 (`viewshed_polar_scan`):
//   One workgroup (256 threads) per azimuthal ray `az_idx in 0..n_az`.
//   Strides outward in chunks of 256 radial steps along `r_idx in 0..n_r`, running a
//   shared-memory Hillis-Steele inclusive prefix-max scan of Earth-curvature-and-refraction-
//   adjusted horizon slope `(z_eff - z_obs) / r_m` (with NaN/nodata rays transparent).
//
// Pass 2 (`viewshed_polar_to_cartesian`):
//   2D tile workgroups (16x16) map each Cartesian DEM pixel `(col, row)` back to `(az, r)`,
//   bilinearly sample the prior-radius horizon slope `s_hor`, apply `target_height_m` &
//   curvature drop `s^2 * curv_coeff`, filter by `max_radius_m` & `azimuth_range`, and emit
//   `binary` (`1.0`/`0.0`), `agl_deficit`, or `horizon_angle` (deg) + `valid_mask`.

struct ViewshedUniforms {
    width: u32,
    height: u32,
    obs_col: u32,
    obs_row: u32,
    n_az: u32,
    n_r: u32,
    mode: u32,           // 0 = Binary, 1 = AglDeficit, 2 = HorizonAngle
    has_az_filter: u32,
    dx_m: f32,
    dy_m: f32,
    dr_m: f32,
    z_obs: f32,
    target_h: f32,
    max_radius_m: f32,
    curv_coeff: f32,
    az_start_deg: f32,
    az_end_deg: f32,
    az_wraps: u32,
    _pad0: u32,
    _pad1: u32,
}

const NEG_INF_SENTINEL: f32 = -1e30;

@group(0) @binding(0) var<uniform> u: ViewshedUniforms;
@group(0) @binding(1) var<storage, read> dem: array<f32>;
@group(0) @binding(2) var<storage, read_write> polar_hor: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_values: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_valid: array<u32>;

var<workgroup> smem_scan: array<f32, 256>;

fn sample_dem_bilinear(col_f: f32, row_f: f32) -> f32 {
    let fw = f32(u.width);
    let fh = f32(u.height);
    if (col_f < -0.5 || col_f > fw - 0.5 || row_f < -0.5 || row_f > fh - 0.5) {
        return nan_f32();
    }
    let c0 = i32(floor(col_f));
    let r0 = i32(floor(row_f));
    let tx = col_f - f32(c0);
    let ty = row_f - f32(r0);

    var acc: f32 = 0.0;
    var wsum: f32 = 0.0;
    for (var dr: i32 = 0; dr <= 1; dr = dr + 1) {
        let rr = r0 + dr;
        if (rr < 0 || rr >= i32(u.height)) {
            continue;
        }
        let wr = select(1.0 - ty, ty, dr == 1);
        for (var dc: i32 = 0; dc <= 1; dc = dc + 1) {
            let cc = c0 + dc;
            if (cc < 0 || cc >= i32(u.width)) {
                continue;
            }
            let wc = select(1.0 - tx, tx, dc == 1);
            let v = dem[u32(rr) * u.width + u32(cc)];
            if (is_finite_f32(v)) {
                let wt = wc * wr;
                acc = acc + wt * v;
                wsum = wsum + wt;
            }
        }
    }
    if (wsum > 1e-4) {
        return acc / wsum;
    }
    return nan_f32();
}

@compute @workgroup_size(256, 1, 1)
fn viewshed_polar_scan(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let az_idx = wg_id.x;
    if (az_idx >= u.n_az) {
        return;
    }
    let tid = lid.x;
    let theta = (f32(az_idx) + 0.5) * (2.0 * PI / f32(u.n_az));
    let sin_az = sin(theta);
    let cos_az = cos(theta);

    var running_max: f32 = NEG_INF_SENTINEL;
    let n_chunks = (u.n_r + 255u) / 256u;

    for (var ch: u32 = 0u; ch < n_chunks; ch = ch + 1u) {
        let r_idx = ch * 256u + tid;
        var val: f32 = NEG_INF_SENTINEL;
        if (r_idx > 0u && r_idx < u.n_r) {
            let r_m = f32(r_idx) * u.dr_m;
            if (r_m <= u.max_radius_m) {
                let x_m = r_m * sin_az;
                let y_m = r_m * cos_az;
                let col_f = f32(u.obs_col) + x_m / u.dx_m;
                let row_f = f32(u.obs_row) - y_m / u.dy_m;
                let z_cell = sample_dem_bilinear(col_f, row_f);
                if (is_finite_f32(z_cell)) {
                    let curv_drop = (r_m * r_m) * u.curv_coeff;
                    val = ((z_cell - curv_drop) - u.z_obs) / r_m;
                }
            }
        }

        smem_scan[tid] = val;
        workgroupBarrier();

        // Hillis-Steele inclusive prefix-max within 256-thread block.
        var offset: u32 = 1u;
        loop {
            if (offset >= 256u) {
                break;
            }
            var cur = smem_scan[tid];
            if (tid >= offset) {
                cur = max(cur, smem_scan[tid - offset]);
            }
            workgroupBarrier();
            smem_scan[tid] = cur;
            workgroupBarrier();
            offset = offset * 2u;
        }

        let incl_val = max(running_max, smem_scan[tid]);
        if (r_idx < u.n_r) {
            polar_hor[az_idx * u.n_r + r_idx] = incl_val;
        }
        running_max = max(running_max, smem_scan[255u]);
        workgroupBarrier();
    }
}

fn in_azimuth_sector(x_m: f32, y_m: f32) -> bool {
    if (u.has_az_filter == 0u) {
        return true;
    }
    var az_deg = atan2(x_m, y_m) * (180.0 / PI);
    if (az_deg < 0.0) {
        az_deg = az_deg + 360.0;
    }
    if (u.az_wraps != 0u) {
        return az_deg >= u.az_start_deg || az_deg <= u.az_end_deg;
    }
    return az_deg >= u.az_start_deg && az_deg <= u.az_end_deg;
}

fn sample_polar_prior(x_m: f32, y_m: f32, s: f32) -> f32 {
    let r_prior = s / u.dr_m - 1.0;
    if (r_prior <= 0.0) {
        return NEG_INF_SENTINEL;
    }
    var theta = atan2(x_m, y_m);
    if (theta < 0.0) {
        theta = theta + 2.0 * PI;
    }
    let az_f = theta * (f32(u.n_az) / (2.0 * PI)) - 0.5;
    let a0_i = i32(floor(az_f));
    let ta = az_f - f32(a0_i);
    let a0 = u32(((a0_i % i32(u.n_az)) + i32(u.n_az)) % i32(u.n_az));
    let a1 = (a0 + 1u) % u.n_az;

    let r_clamped = clamp(r_prior, 0.0, f32(u.n_r - 1u));
    let r0 = u32(floor(r_clamped));
    let r1 = min(r0 + 1u, u.n_r - 1u);
    let tr = r_clamped - f32(r0);

    let s00 = polar_hor[a0 * u.n_r + r0];
    let s10 = polar_hor[a1 * u.n_r + r0];
    let s01 = polar_hor[a0 * u.n_r + r1];
    let s11 = polar_hor[a1 * u.n_r + r1];
    let s0 = mix(s00, s10, ta);
    let s1 = mix(s01, s11, ta);
    return mix(s0, s1, tr);
}

@compute @workgroup_size(16, 16, 1)
fn viewshed_polar_to_cartesian(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (col >= u.width || row >= u.height) {
        return;
    }
    let idx = row * u.width + col;

    if (col == u.obs_col && row == u.obs_row) {
        out_valid[idx] = 1u;
        if (u.mode == 0u) {
            out_values[idx] = 1.0;
        } else {
            out_values[idx] = 0.0;
        }
        return;
    }

    let z_cell = dem[idx];
    if (!is_finite_f32(z_cell)) {
        out_valid[idx] = 0u;
        out_values[idx] = nan_f32();
        return;
    }

    let dx_i = i32(col) - i32(u.obs_col);
    let dy_i = i32(u.obs_row) - i32(row);
    let x_m = f32(dx_i) * u.dx_m;
    let y_m = f32(dy_i) * u.dy_m;
    let s_sq = x_m * x_m + y_m * y_m;
    if (s_sq > u.max_radius_m * u.max_radius_m || !in_azimuth_sector(x_m, y_m)) {
        out_valid[idx] = 0u;
        out_values[idx] = nan_f32();
        return;
    }

    let s = sqrt(s_sq);
    let curv_drop = s_sq * u.curv_coeff;
    let s_hor = sample_polar_prior(x_m, y_m, s);
    let slope_terrain = ((z_cell - curv_drop) - u.z_obs) / s;
    let new_hor = max(s_hor, slope_terrain);

    var deficit: f32 = -1e30;
    if (s_hor > -1e20) {
        let z_ray = u.z_obs + s_hor * s + curv_drop;
        deficit = z_ray - (z_cell + u.target_h);
    }

    out_valid[idx] = 1u;
    if (u.mode == 0u) {
        out_values[idx] = select(0.0, 1.0, deficit <= 0.0);
    } else if (u.mode == 1u) {
        out_values[idx] = max(deficit, 0.0);
    } else {
        out_values[idx] = atan(new_hor) * (180.0 / PI);
    }
}
