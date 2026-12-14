// Single-Submit GPU Raster Band Statistics, Shared-Memory Atomic Histogram & Percentile CDF.
//
// All 3 stages share ONE bind group (bindings 0..=5) and execute inside ONE CommandEncoder
// with ZERO CPU round-trips between passes:
//   Stage 1 (`stats_reduce_pass1`):   Grid-stride workgroup reduction (Kahan sum, min, max, count).
//   Stage 1b (`stats_finalize_pass1`): Single workgroup (1,1,1) reducing <=1024 partials -> ResolvedStats.
//   Stage 2 (`stats_hist_pass2`):     9 KB workgroup-privatized shared-memory atomic histograms
//                                     (user N-bin + 1024-bin CDF) + exact centered 2-pass variance.

struct StatsParams {
    len: u32,
    num_wg: u32,
    has_nodata: u32,
    num_bins: u32,
    width: u32,
    stride: u32,
    member_min: f32,
    member_max: f32,
    has_hist_range: u32,
    nodata_val: f32,
    h_min: f32,
    h_max: f32,
}

struct PartialStats {
    min_val: f32,
    max_val: f32,
    sum: f32,
    count: u32,
    anchor: f32,
}

struct ResolvedStats {
    min_val: f32,
    max_val: f32,
    sum: f32,
    mean: f32,
    p_inv_span: f32,
    h_min: f32,
    h_max: f32,
    h_inv_span: f32,
    valid_count: u32,
    anchor: f32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: StatsParams;
@group(0) @binding(1) var<storage, read> pixels: array<f32>;
@group(0) @binding(2) var<storage, read_write> partials: array<PartialStats>;
@group(0) @binding(3) var<storage, read_write> resolved: ResolvedStats;
@group(0) @binding(4) var<storage, read_write> hist_out: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> var_partials: array<f32>;

var<workgroup> sh_stats: array<PartialStats, 256>;

var<workgroup> sh_hist: array<atomic<u32>, 1024>;
var<workgroup> sh_cdf: array<atomic<u32>, 1024>;
var<workgroup> sh_var: array<f32, 256>;

fn is_valid_pixel(v: f32) -> bool {
    if (!is_finite_f32(v)) {
        return false;
    }
    if (params.has_nodata != 0u && v == params.nodata_val) {
        return false;
    }
    return true;
}

fn logical_pixel(i: u32) -> f32 {
    if (params.width == params.stride) { return pixels[i]; }
    return pixels[(i / params.width) * params.stride + i % params.width];
}

// Subtract the first sample when all offsets are exact in f32 (Sterbenz's bound).
// For a wider range, use zero: opposite extremes can overflow the subtraction.
fn stats_anchor(first: f32, lo: f32, hi: f32) -> f32 {
    return select(0.0, first, lo >= 0.5 * hi || hi <= 0.5 * lo);
}

fn merge_stats(a: PartialStats, b: PartialStats) -> PartialStats {
    if (a.count == 0u) { return b; }
    if (b.count == 0u) { return a; }
    let lo = min(a.min_val, b.min_val);
    let hi = max(a.max_val, b.max_val);
    let anchor = stats_anchor(a.anchor, lo, hi);
    let left = fma(a.anchor - anchor, f32(a.count), a.sum);
    let right = fma(b.anchor - anchor, f32(b.count), b.sum);
    return PartialStats(lo, hi, left + right, a.count + b.count, anchor);
}

fn reduce_group(tid: u32, local: PartialStats) {
    sh_stats[tid] = local;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (tid < step) {
            sh_stats[tid] = merge_stats(sh_stats[tid], sh_stats[tid + step]);
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256, 1, 1)
fn stats_reduce_pass1(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    var local: PartialStats;
    var comp = 0.0;
    for (var i = wgid.x * 256u + lid.x; i < params.len; i += num_wg.x * 256u) {
        let v = logical_pixel(i);
        if (!is_valid_pixel(v)) { continue; }
        if (local.count == 0u) {
            local = PartialStats(v, v, 0.0, 1u, v);
        } else {
            local.min_val = min(local.min_val, v);
            local.max_val = max(local.max_val, v);
            let anchor = stats_anchor(local.anchor, local.min_val, local.max_val);
            if (anchor != local.anchor) {
                local.sum = fma(local.anchor, f32(local.count), local.sum);
                local.anchor = anchor;
                comp = 0.0;
            }
            let y = (v - anchor) - comp;
            let t = local.sum + y;
            comp = (t - local.sum) - y;
            local.sum = t;
            local.count++;
        }
    }
    reduce_group(lid.x, local);
    if (lid.x == 0u) { partials[wgid.x] = sh_stats[0]; }
}

fn inv_positive_span(span: f32) -> f32 {
    let inv = 1.0 / span;
    return select(0.0, inv, span > 0.0 && is_finite_f32(inv));
}

@compute @workgroup_size(256, 1, 1)
fn stats_finalize_pass1(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var local: PartialStats;
    for (var i = tid; i < params.num_wg; i += 256u) {
        local = merge_stats(local, partials[i]);
    }
    reduce_group(tid, local);
    if (tid == 0u) {
        let vc = sh_stats[0].count;
        if (vc == 0u) {
            resolved = ResolvedStats(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0u, 0.0, 0u, 0u);
        } else {
            let mn = sh_stats[0].min_val;
            let mx = sh_stats[0].max_val;
            let sm = sh_stats[0].sum;
            let avg = sm / f32(vc);
            // Use the observed span (as the host reconstructs with it) instead of an absolute
            // floor, which mis-binned tiny ranges such as [0, 1e-15] (#2841). Degenerate spans
            // (constant data, non-finite reciprocal) get a zero inverse and bin everything to 0.
            let p_inv_span = inv_positive_span(mx - mn);
            let hm0 = select(mn, params.h_min, params.has_hist_range != 0u);
            let hm1 = select(mx, params.h_max, params.has_hist_range != 0u);
            let h_inv_span = inv_positive_span(hm1 - hm0);
            resolved = ResolvedStats(
                mn,
                mx,
                sm,
                avg,
                p_inv_span,
                hm0,
                hm1,
                h_inv_span,
                vc,
                sh_stats[0].anchor,
                0u,
                0u,
            );
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn stats_hist_pass2(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    if (resolved.valid_count == 0u) {
        if (tid == 0u) {
            var_partials[wgid.x] = 0.0;
        }
        return;
    }

    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let b = tid + k * 256u;
        atomicStore(&sh_hist[b], 0u);
        atomicStore(&sh_cdf[b], 0u);
    }
    workgroupBarrier();

    let stride = num_wg.x * 256u;
    var idx = wgid.x * 256u + tid;
    var local_var: f32 = 0.0;
    let n_bins_f = f32(params.num_bins);
    let max_bin = params.num_bins - 1u;
    let avg = resolved.mean;
    let p_min = resolved.min_val;
    let p_inv = resolved.p_inv_span;
    let h_min = resolved.h_min;
    let h_max = resolved.h_max;
    let h_inv = resolved.h_inv_span;
    let h_step = (h_max - h_min) / n_bins_f;

    while (idx < params.len) {
        let v = logical_pixel(idx);
        if (is_valid_pixel(v)) {
            // Expand (s - avg)^2 so Metal fast-math cannot reassociate (v - anchor) - avg into v - (anchor + avg).
            let s = v - resolved.anchor;
            local_var = local_var + (s * s + avg * (avg - 2.0 * s));

            let cdf_f = floor((v - p_min) * p_inv * 1024.0);
            let cdf_bin = u32(clamp(cdf_f, 0.0, 1023.0));
            atomicAdd(&sh_cdf[cdf_bin], 1u);

            if (params.has_hist_range == 0u || (v >= params.member_min && v <= params.member_max)) {
                let hf = floor((v - h_min) * h_inv * n_bins_f);
                var hbin = u32(clamp(hf, 0.0, f32(max_bin)));
                // Match numpy.histogram (`edges[i] <= v < edges[i + 1]`, last bin closed):
                // correct 1-ULP rounding of `1.0 / (h_max - h_min)` at exact inner bin edges (#626).
                if (h_inv <= 0.0) {
                    hbin = 0u;
                } else if (hbin < max_bin && v >= f32(hbin + 1u) * h_step + h_min) {
                    hbin = hbin + 1u;
                } else if (hbin > 0u && v < f32(hbin) * h_step + h_min) {
                    hbin = hbin - 1u;
                }
                atomicAdd(&sh_hist[hbin], 1u);
            }
        }
        idx = idx + stride;
    }

    sh_var[tid] = local_var;
    workgroupBarrier();

    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let b = tid + k * 256u;
        if (b < params.num_bins) {
            let c = atomicLoad(&sh_hist[b]);
            if (c > 0u) {
                atomicAdd(&hist_out[b], c);
            }
        }
        let cc = atomicLoad(&sh_cdf[b]);
        if (cc > 0u) {
            atomicAdd(&hist_out[1024u + b], cc);
        }
    }

    var s: u32 = 128u;
    while (s > 0u) {
        if (tid < s) {
            sh_var[tid] = sh_var[tid] + sh_var[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        var_partials[wgid.x] = sh_var[0];
    }
}
