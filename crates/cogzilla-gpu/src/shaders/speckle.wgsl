// Shared-memory Lee (1980) MMSE & Gamma-MAP SAR multiplicative speckle filters (window = 3..=15, r <= 7)
// using separable 1D shared-memory box mean + locally shifted variance (avoids f32 E[X^2] - E[X]^2 cancellation).

struct SpeckleParams {
    src_w: u32,
    src_h: u32,
    src_stride: u32,
    band_stride: u32,
    dst_w: u32,
    dst_h: u32,
    num_bands: u32,
    /// 0 = Bilinear, 1 = Cubic, 2 = Lanczos3, 3 = Nearest
    resample_mode: u32,
    /// 0 = Lee MMSE, 1 = Gamma-MAP
    alg_mode: u32,
    /// Window halo radius in pixels (1..=7, window = 2 * radius + 1).
    radius: u32,
    /// Coordinate mode: 0 = Separable1D, 1 = Grid2D, 2 = Exact2D, 3 = SeparableMasked, 4 = Grid2DMasked
    coord_mode: u32,
    /// 1 = convert filtered linear power to dB (`10 * log10`), 0 = stay in linear power
    to_db: u32,
    looks: f32,
    rescale_min: f32,
    rescale_max: f32,
    inv_range_255: f32,
    nodata_merged: u32,
}

@group(0) @binding(0) var<uniform> params: SpeckleParams;
@group(0) @binding(1) var<storage, read> bands_slab: array<f32>;
@group(0) @binding(2) var<storage, read> u_coords: array<f32>;
@group(0) @binding(3) var<storage, read> v_coords: array<f32>;
@group(0) @binding(4) var<storage, read> cmap_lut: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst_words: array<u32>;

const INV_LN10_SP: f32 = 0.4342944819032518;

// Workgroup shared storage budget: 900*4 + 480*4 + 480*4 + 256*4 = 8464 B (8.27 KiB <= 16 KiB).
var<workgroup> sh_tile: array<f32, 900>;
var<workgroup> sh_hsum: array<f32, 480>;
var<workgroup> sh_hcnt: array<u32, 480>;
var<workgroup> sh_idx: array<u32, 256>;

fn fast_db_f32(v: f32) -> f32 {
    if (v <= 0.0 || is_nan_f32(v)) {
        return nan_f32();
    }
    if (!is_finite_f32(v)) {
        return v;
    }
    return 10.0 * log(v) * INV_LN10_SP;
}

fn load_speckle_shared(wg_id: vec3<u32>, lid: vec3<u32>, r_u: u32) {
    let r = i32(r_u);
    let tw = 16u + 2u * r_u;
    let total_tile = tw * tw;
    let base_x = i32(wg_id.x * 16u) - r;
    let base_y = i32(wg_id.y * 16u) - r;
    let band = wg_id.z;

    var idx = lid.y * 16u + lid.x;
    loop {
        if (idx >= total_tile) {
            break;
        }
        let ty = idx / tw;
        let tx = idx - ty * tw;
        let uv = eval_uv_extrap_r(base_x + i32(tx), base_y + i32(ty));
        sh_tile[idx] = sample_band(band, uv.x, uv.y);
        idx += 256u;
    }
    workgroupBarrier();

    // Horizontal sliding box sums across all `tw` rows and 16 output columns -> `sh_hsum`/`sh_hcnt`.
    let win = 2u * r_u + 1u;
    let total_h = tw * 16u;
    var h_idx = lid.y * 16u + lid.x;
    loop {
        if (h_idx >= total_h) {
            break;
        }
        let ty = h_idx / 16u;
        let lx = h_idx - ty * 16u;
        let row_off = ty * tw + lx;
        var hs = 0.0;
        var hc = 0u;
        for (var k: u32 = 0u; k < win; k += 1u) {
            let v = sh_tile[row_off + k];
            if (is_finite_f32(v)) {
                hs += v;
                hc += 1u;
            }
        }
        sh_hsum[h_idx] = hs;
        sh_hcnt[h_idx] = hc;
        h_idx += 256u;
    }
    workgroupBarrier();
}

fn eval_speckle_from_shared(lx: u32, ly: u32, r_u: u32) -> f32 {
    let tw = 16u + 2u * r_u;
    let win = 2u * r_u + 1u;
    let z = sh_tile[(ly + r_u) * tw + (lx + r_u)];
    if (!is_finite_f32(z)) {
        return nan_f32();
    }

    // Separable O(win) local mean estimate `mu0` used to shift variance computation per-pixel.
    var sum_est = 0.0;
    var n_est = 0u;
    for (var dy: u32 = 0u; dy < win; dy += 1u) {
        let h_idx = (ly + dy) * 16u + lx;
        sum_est += sh_hsum[h_idx];
        n_est += sh_hcnt[h_idx];
    }
    if (n_est < 2u) {
        return select(z, fast_db_f32(z), params.to_db != 0u);
    }
    let mu0 = sum_est / f32(n_est);

    // Shifted variance around local `mu0`: `d = v - mu0` keeps `E[(v-mu)^2]` accurate even when `mu >> sigma`.
    var s = 0.0;
    var q = 0.0;
    var cnt = 0u;
    for (var dy: u32 = 0u; dy < win; dy += 1u) {
        let row_base = (ly + dy) * tw + lx;
        for (var dx: u32 = 0u; dx < win; dx += 1u) {
            let v = sh_tile[row_base + dx];
            if (is_finite_f32(v)) {
                let d = v - mu0;
                s += d;
                q += d * d;
                cnt += 1u;
            }
        }
    }
    if (cnt < 2u) {
        return select(z, fast_db_f32(z), params.to_db != 0u);
    }
    let nf = f32(cnt);
    let mean_shift = s / nf;
    let mu = mu0 + mean_shift;
    let variance = max((q - s * mean_shift) / nf, 0.0);

    var filtered = z;
    if (mu <= 0.0 || variance == 0.0) {
        if (mu > 0.0 || z <= 0.0) {
            filtered = mu;
        } else {
            filtered = z;
        }
    } else {
        let looks = max(params.looks, 0.25);
        let cu2 = 1.0 / looks;
        if (params.alg_mode == 0u) {
            // Lee (1980) local-statistics MMSE
            let sig_noise2 = mu * mu * cu2;
            var w = 0.0;
            if (variance > sig_noise2) {
                w = clamp((variance - sig_noise2) / variance, 0.0, 1.0);
            }
            filtered = mu + w * (z - mu);
        } else if (params.alg_mode == 1u) {
            // Gamma-MAP (Lopes et al. 1990)
            let ci2 = variance / (mu * mu);
            // At the inclusive point-target boundary, rounding shifted
            // moments can move ci2 just below 2/L. Resolve ties in f32 units.
            let cmax2 = 2.0 * cu2 * (1.0 - 4.0 * 1.1920928955078125e-7);
            if (ci2 <= cu2) {
                filtered = mu;
            } else if (ci2 >= cmax2) {
                filtered = z;
            } else if (z <= 0.0) {
                filtered = mu;
            } else {
                let alpha = (1.0 + cu2) / (ci2 - cu2);
                let b = alpha - looks - 1.0;
                let disc = max(b * b + 4.0 * alpha * looks * (z / mu), 0.0);
                filtered = mu * ((b + sqrt(disc)) / (2.0 * alpha));
            }
        }
    }

    if (params.to_db != 0u) {
        return fast_db_f32(filtered);
    }
    return filtered;
}

/// Multi-band planar SAR speckle filter (`wg_z = num_bands`) -> planar `f32` (`num_bands * dst_h * dst_w`).
@compute @workgroup_size(16, 16, 1)
fn speckle_eval_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let r = clamp(params.radius, 1u, 7u);
    load_speckle_shared(wg_id, lid, r);

    let px = gid.x;
    let py = gid.y;
    let band = gid.z;
    if (px >= params.dst_w || py >= params.dst_h || band >= params.num_bands) {
        return;
    }
    let val = eval_speckle_from_shared(lid.x, lid.y, r);
    let plane_pix = params.dst_w * params.dst_h;
    dst_words[band * plane_pix + py * params.dst_w + px] = bitcast<u32>(val);
}

/// Single-band fused SAR speckle filter + colormap LUT -> RGBA8.
@compute @workgroup_size(16, 16, 1)
fn speckle_eval_rgba8(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let r = clamp(params.radius, 1u, 7u);
    load_speckle_shared(wg_id, lid, r);

    let px = gid.x;
    let py = gid.y;
    if (px >= params.dst_w || py >= params.dst_h) {
        return;
    }
    let val = eval_speckle_from_shared(lid.x, lid.y, r);
    if (!is_finite_f32(val)) {
        dst_words[py * params.dst_w + px] = 0u;
    } else {
        let scaled = rescale_u8(val, params.rescale_min, params.rescale_max, params.inv_range_255);
        dst_words[py * params.dst_w + px] = cmap_lut[scaled];
    }
}

/// Single-band fused SAR speckle filter + colormap index -> packed IndexedU8 (4 pixels per u32).
@compute @workgroup_size(16, 16, 1)
fn speckle_eval_indexed_u8(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let r = clamp(params.radius, 1u, 7u);
    load_speckle_shared(wg_id, lid, r);

    let px = gid.x;
    let py = gid.y;
    var q: u32 = 0u;
    if (px < params.dst_w && py < params.dst_h) {
        let val = eval_speckle_from_shared(lid.x, lid.y, r);
        if (is_finite_f32(val)) {
            q = quantize_nodata_indexed_u8(
                val,
                params.rescale_min,
                params.rescale_max,
                params.inv_range_255,
                params.nodata_merged,
            );
        }
    }
    sh_idx[lid.y * 16u + lid.x] = q;
    workgroupBarrier();

    if ((lid.x & 3u) == 0u && py < params.dst_h) {
        let word_x = px >> 2u;
        let words_per_row = (params.dst_w + 3u) >> 2u;
        if (word_x < words_per_row) {
            let base = lid.y * 16u + lid.x;
            let p0 = sh_idx[base];
            let p1 = sh_idx[base + 1u];
            let p2 = sh_idx[base + 2u];
            let p3 = sh_idx[base + 3u];
            dst_words[py * words_per_row + word_x] =
                (p0 & 0xffu) | ((p1 & 0xffu) << 8u) | ((p2 & 0xffu) << 16u) | ((p3 & 0xffu) << 24u);
        }
    }
}
