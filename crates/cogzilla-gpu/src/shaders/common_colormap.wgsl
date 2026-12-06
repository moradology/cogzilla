fn sample_mode(u: f32, v: f32, scale_x: f32, scale_y: f32) -> f32 {
    if (scale_x > 1.0 || scale_y > 1.0) {
        return sample_widened_1band(params.mode, u, v, scale_x, scale_y);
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
    let idx = u32(scaled);
    return idx + u32(idx < params.nodata_merged);
}
