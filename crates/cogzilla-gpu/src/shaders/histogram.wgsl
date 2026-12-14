
// Auto ranges only become known on the device. Compare n*v with
// (n-k)*min + k*max without rounding any product or the edge. Each f32
// is a signed 24-bit significand times a power of two. Process all three
// in parallel, low 16-bit digit first. With n <= 1024 the dot product
// and signed carry fit comfortably in i32.
fn at_auto_edge(v: f32, k: u32) -> bool {
    let bits = bitcast<vec3<u32>>(vec3<f32>(v, resolved.min_val, resolved.max_val));
    let exps = (bits >> vec3<u32>(23u)) & vec3<u32>(255u);
    let mant = (bits & vec3<u32>(0x7fffffu)) | select(vec3<u32>(0x800000u), vec3<u32>(0u), exps == vec3<u32>(0u));
    // Zero has no significant digits and need not extend the loop.
    let powers = max(exps, vec3<u32>(1u));
    let largest = max(powers.x, max(powers.y, powers.z));
    let exp = vec3<i32>(select(powers, vec3<u32>(largest), mant == vec3<u32>(0u)));
    let n = i32(params.num_bins);
    let weights = vec3<i32>(n, i32(k) - n, -i32(k));
    let coeff = select(weights, -weights, bits >= vec3<u32>(0x80000000u));
    var carry = 0i;
    let end = max(exp.x, max(exp.y, exp.z)) + 24;
    for (var pos = min(exp.x, min(exp.y, exp.z)); pos < end; pos += 16) {
        let shift = exp - vec3<i32>(pos);
        let left = mant << vec3<u32>(clamp(shift, vec3<i32>(0), vec3<i32>(16)));
        let digit = (left >> vec3<u32>(clamp(-shift, vec3<i32>(0), vec3<i32>(24)))) & vec3<u32>(65535u);
        carry = (carry + dot(coeff, vec3<i32>(digit))) >> 16u;
    }
    return carry >= 0;
}

fn at_or_above_edge(v: f32, k: u32) -> bool {
    if (params.has_hist_range != 0u) {
        return v >= params.thresholds[k / 4u][k % 4u];
    }
    return at_auto_edge(v, k);
}

fn histogram_bin(v: f32) -> u32 {
    let last = params.num_bins - 1u;
    if (params.has_hist_range == 0u) {
        if (v <= resolved.min_val) { return 0u; }
        if (v >= resolved.max_val) { return last; }
    }
    // Use the normalized coordinate only as a guess. Check both boundaries
    // and search the remaining interval if even multiple edges rounded together.
    var lo = 0u;
    var hi = params.num_bins;
    if (resolved.h_inv_span > 0.0) {
        let x = (v - resolved.h_min) * resolved.h_inv_span * f32(hi);
        let guess = u32(clamp(x, 0.0, f32(last)));
        if (guess > 0u && !at_or_above_edge(v, guess)) {
            hi = guess;
        } else if (guess < last && at_or_above_edge(v, guess + 1u)) {
            lo = guess + 1u;
        } else {
            return guess;
        }
    }
    while (hi - lo > 1u) {
        let k = (lo + hi) / 2u;
        if (at_or_above_edge(v, k)) { lo = k; } else { hi = k; }
    }
    return lo;
}
