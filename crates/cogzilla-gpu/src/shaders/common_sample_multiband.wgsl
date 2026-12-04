fn sample_band_base(band: u32) -> u32 {
    return band * params.band_stride;
}

fn sample_load(idx: u32) -> f32 {
    return bands_slab[idx];
}

fn sample_band(band: u32, u: f32, v: f32) -> f32 {
    return sample_fixed_band(band, params.resample_mode, u, v);
}
