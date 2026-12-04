fn sample_mode(u: f32, v: f32) -> f32 {
    if (params.scale_x > 1.0 || params.scale_y > 1.0) {
        return sample_widened_1band(params.mode, u, v, params.scale_x, params.scale_y);
    }
    return sample_mode_1band(params.mode, u, v);
}

fn value_to_rgba8(val: f32) -> u32 {
    if (is_nan_f32(val)) {
        return 0u;
    }
    let scaled = clamp((val - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
    let idx = u32(scaled);
    return cmap_lut[idx];
}

fn value_to_indexed_u8(val: f32) -> u32 {
    if (is_nan_f32(val)) {
        return 0u;
    }
    let scaled = clamp((val - params.rescale_min) * params.inv_range_255, 0.0, 255.0);
    return max(1u, u32(scaled));
}
