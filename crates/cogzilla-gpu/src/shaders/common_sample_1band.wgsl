fn sample_band_base(band: u32) -> u32 {
    return 0u;
}

fn sample_load(idx: u32) -> f32 {
    return src_slab[idx];
}

fn sample_mode_1band(mode: u32, u: f32, v: f32) -> f32 {
    return sample_fixed_band(0u, mode, u, v);
}

fn sample_widened_1band(mode: u32, u: f32, v: f32, sx: f32, sy: f32) -> f32 {
    return sample_widened_band(0u, mode, u, v, sx, sy);
}
