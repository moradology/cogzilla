fn sample_mode(u: f32, v: f32, scale_x: f32, scale_y: f32) -> f32 {
    if (scale_x > 1.0 || scale_y > 1.0) {
        return sample_widened_1band(params.mode, u, v, scale_x, scale_y);
    }
    return sample_mode_1band(params.mode, u, v);
}

fn value_to_rgba8(val: f32) -> u32 {
    if (!is_finite_f32(val)) {
        return 0u;
    }
    let scaled = rescale_u8(val, params.rescale_min, params.rescale_max, params.inv_range_255);
    return cmap_lut[scaled];
}

fn value_to_indexed_u8(val: f32) -> u32 {
    if (!is_finite_f32(val)) {
        return 0u;
    }
    return quantize_nodata_indexed_u8(
        val,
        params.rescale_min,
        params.rescale_max,
        params.inv_range_255,
        params.nodata_merged,
    );
}
