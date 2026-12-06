use crate::policy::GpuOp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuColormapMode {
    Bilinear,
    Cubic,
    Lanczos3,
    Nearest,
}

impl GpuColormapMode {
    pub(crate) fn as_u32(self) -> u32 {
        match self {
            Self::Bilinear => 0,
            Self::Cubic => 1,
            Self::Lanczos3 => 2,
            Self::Nearest => 3,
        }
    }

    pub fn to_policy_op(self) -> GpuOp {
        match self {
            Self::Bilinear | Self::Nearest => GpuOp::FusedColormapBilinear,
            Self::Cubic => GpuOp::FusedColormapCubic,
            Self::Lanczos3 => GpuOp::FusedColormapLanczos3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuPixelOutput {
    /// 4 bytes/pixel (`R, G, B, A`, transparent `[0,0,0,0]` for nodata).
    Rgba8,
    /// 1 byte/pixel (`0` = nodata, `1..=255` = palette index), 4× smaller PCIe readback.
    IndexedU8,
}

/// Pack a 256-entry RGB colormap LUT into opaque little-endian RGBA8 `u32` words for GPU shaders.
pub fn pack_rgb_lut(rgb: &[[u8; 3]; 256]) -> [u32; 256] {
    let mut packed = [0u32; 256];
    for (i, &[r, g, b]) in rgb.iter().enumerate() {
        packed[i] = (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | (0xffu32 << 24);
    }
    packed
}

/// Closest adjacent RGB pair, using the same distance and first-tie rule as the PNG palette.
pub(crate) fn nodata_merged(lut: &[u32; 256]) -> u32 {
    (1..256)
        .min_by_key(|&i| {
            let a = lut[i - 1].to_le_bytes();
            let b = lut[i].to_le_bytes();
            (0..3).map(|k| u32::from(a[k].abs_diff(b[k])).pow(2)).sum::<u32>()
        })
        .unwrap_or(1) as u32
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn colormap_mode_wire_codes_are_unique_sequential_u32s() {
        assert_eq!(GpuColormapMode::Bilinear.as_u32(), 0);
        assert_eq!(GpuColormapMode::Cubic.as_u32(), 1);
        assert_eq!(GpuColormapMode::Lanczos3.as_u32(), 2);
        assert_eq!(GpuColormapMode::Nearest.as_u32(), 3);

        let codes: BTreeSet<u32> = [
            GpuColormapMode::Bilinear,
            GpuColormapMode::Cubic,
            GpuColormapMode::Lanczos3,
            GpuColormapMode::Nearest,
        ]
        .into_iter()
        .map(GpuColormapMode::as_u32)
        .collect();
        assert_eq!(codes.len(), 4);
    }

    #[test]
    fn colormap_mode_maps_to_expected_policy_ops() {
        assert_eq!(
            GpuColormapMode::Bilinear.to_policy_op(),
            GpuOp::FusedColormapBilinear
        );
        assert_eq!(
            GpuColormapMode::Nearest.to_policy_op(),
            GpuOp::FusedColormapBilinear
        );
        assert_eq!(
            GpuColormapMode::Cubic.to_policy_op(),
            GpuOp::FusedColormapCubic
        );
        assert_eq!(
            GpuColormapMode::Lanczos3.to_policy_op(),
            GpuOp::FusedColormapLanczos3
        );
    }

    #[test]
    fn pack_rgb_lut_encodes_little_endian_rgba8_word() {
        let mut rgb = [[0u8; 3]; 256];
        rgb[0] = [0x12, 0x34, 0x56];
        let packed = pack_rgb_lut(&rgb);
        assert_eq!(packed[0], 0xff56_3412u32);
        assert_eq!(packed[0].to_le_bytes(), [0x12, 0x34, 0x56, 0xff]);
    }

    #[test]
    fn pack_rgb_lut_endpoints_black_and_white_have_opaque_alpha() {
        let mut rgb = [[0u8; 3]; 256];
        rgb[0] = [0, 0, 0];
        rgb[255] = [255, 255, 255];
        let packed = pack_rgb_lut(&rgb);
        assert_eq!(packed[0], 0xff00_0000u32);
        assert_eq!(packed[255], 0xffff_ffffu32);
    }

    #[test]
    fn pack_rgb_lut_isolates_primary_rgb_channels() {
        let mut rgb = [[0u8; 3]; 256];
        rgb[1] = [0xff, 0x00, 0x00];
        rgb[2] = [0x00, 0xff, 0x00];
        rgb[3] = [0x00, 0x00, 0xff];
        let packed = pack_rgb_lut(&rgb);
        assert_eq!(packed[1], 0xff00_00ffu32);
        assert_eq!(packed[2], 0xff00_ff00u32);
        assert_eq!(packed[3], 0xffff_0000u32);
    }

    #[test]
    fn pack_rgb_lut_preserves_all_256_entries_in_order() {
        let rgb: [[u8; 3]; 256] = std::array::from_fn(|i| {
            let v = i as u8;
            [v, 255 - v, v.wrapping_mul(7)]
        });
        let packed = pack_rgb_lut(&rgb);
        assert_eq!(packed.len(), 256);
        for (i, &word) in packed.iter().enumerate() {
            let [r, g, b] = rgb[i];
            assert_eq!(word.to_le_bytes(), [r, g, b, 0xff], "LUT index {i}");
        }
    }

    #[test]
    fn colormap_wgsl_validates_with_naga() {
        let module = wgpu::naga::front::wgsl::parse_str(crate::shaders::COLORMAP_WGSL)
            .expect("COLORMAP_WGSL must parse");
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("COLORMAP_WGSL must pass naga validation");

        let entry_names: BTreeSet<&str> = module
            .entry_points
            .iter()
            .map(|ep| ep.name.as_str())
            .collect();
        assert_eq!(
            entry_names,
            BTreeSet::from([
                "fused_colormap_indexed_u8",
                "fused_colormap_rgba8",
                "resample_f32",
            ])
        );
        for ep in &module.entry_points {
            assert_eq!(ep.workgroup_size, [16, 16, 1], "entry {}", ep.name);
        }
    }
}
