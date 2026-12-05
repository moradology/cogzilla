use crate::context::GpuError;

/// GPU-resident `f32` raster slab (e.g. a decoded COG block or stitched tile neighborhood).
/// Upload once, then resample repeatedly across views/tiles/zooms with zero host->device copy.
pub struct GpuSlab {
    pub(crate) buffer: wgpu::Buffer,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
}

impl std::fmt::Debug for GpuSlab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuSlab")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .finish_non_exhaustive()
    }
}

impl GpuSlab {
    /// Allocate a `STORAGE` buffer with `mapped_at_creation: true` and invoke `fill` directly
    /// on the mapped `&mut [f32]` slice (`height * stride` floats) — eliminating intermediate
    /// CPU `Vec<f32>` allocations and extra copies.
    pub fn from_mapped_fill<F>(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        stride: u32,
        fill: F,
    ) -> Result<Self, GpuError>
    where
        F: FnOnce(&mut [f32]) -> Result<(), GpuError>,
    {
        if width == 0 || height == 0 || stride < width {
            return Err(GpuError::InvalidDimensions(format!(
                "invalid slab: {width}x{height} stride={stride}"
            )));
        }
        let total_elems = (height as usize)
            .checked_mul(stride as usize)
            .ok_or_else(|| GpuError::InvalidDimensions("slab size overflow".into()))?;
        let buffer =
            crate::wgpu_util::create_mapped_f32_storage(device, "cogzilla-slab", total_elems, fill)?;
        Ok(Self {
            buffer,
            width,
            height,
            stride,
        })
    }

    /// Upload an `f32` raster slab to GPU memory for repeated warm resamples.
    pub fn upload(
        device: &wgpu::Device,
        data: &[f32],
        width: u32,
        height: u32,
        stride: u32,
    ) -> Result<Self, GpuError> {
        let min_elems = (height as usize)
            .checked_mul(stride as usize)
            .ok_or_else(|| GpuError::InvalidDimensions("height * stride overflow".into()))?;
        if data.len() < min_elems {
            return Err(GpuError::InvalidDimensions(format!(
                "invalid slab: width={width}, height={height}, stride={stride}, len={}",
                data.len()
            )));
        }
        Self::from_mapped_fill(device, width, height, stride, |dst| {
            dst.copy_from_slice(&data[..min_elems]);
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::colormap::GpuColormapMode;

    #[test]
    fn resample_wire_modes_match_conv_kernel_helpers_in_wgsl() {
        let conv_modes = BTreeSet::from([
            GpuColormapMode::Bilinear.as_u32(),
            GpuColormapMode::Cubic.as_u32(),
            GpuColormapMode::Lanczos3.as_u32(),
        ]);
        crate::wire_modes::assert_wire_modes(
            include_str!("shaders/common_math.wgsl"),
            "mode == ",
            &conv_modes,
            "common_math.wgsl conv_kernel_radius/conv_kernel_weight vs GpuColormapMode",
        );
    }

    #[test]
    fn resample_sample_fixed_band_dispatches_explicit_wire_modes() {
        // `sample_fixed_band` explicitly branches on Bilinear (0), Cubic (1), Nearest (3),
        // with Lanczos3 (2) as the else-branch fallback.
        let explicit_modes = BTreeSet::from([
            GpuColormapMode::Bilinear.as_u32(),
            GpuColormapMode::Cubic.as_u32(),
            GpuColormapMode::Nearest.as_u32(),
        ]);
        crate::wire_modes::assert_wire_modes(
            include_str!("shaders/common_sample.wgsl"),
            "mode == ",
            &explicit_modes,
            "common_sample.wgsl vs GpuColormapMode",
        );
    }

    #[test]
    fn sampling_wgsl_validates_with_naga() {
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        );
        for (name, src) in [
            ("COLORMAP_WGSL", crate::shaders::COLORMAP_WGSL),
            ("BATCH_TILE_WGSL", crate::shaders::BATCH_TILE_WGSL),
            ("TERRAIN_WGSL", crate::shaders::TERRAIN_WGSL),
            ("EXPR_WGSL", crate::shaders::EXPR_WGSL.as_str()),
            ("WEIGHTED_EXPR_WGSL", crate::shaders::WEIGHTED_EXPR_WGSL.as_str()),
            ("SPECKLE_WGSL", crate::shaders::SPECKLE_WGSL),
            ("STATS_WGSL", crate::shaders::STATS_WGSL),
            ("WEIGHTED_STATS_WGSL", crate::shaders::WEIGHTED_STATS_WGSL),
            ("WEIGHTED_EXPR_WGSL", crate::shaders::WEIGHTED_EXPR_WGSL),
            ("TEMPORAL_WELFORD_WGSL", crate::shaders::TEMPORAL_WELFORD_WGSL),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name} must parse: {e}"));
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name} must pass naga validation: {e}"));
            assert!(
                !module.entry_points.is_empty(),
                "{name} must define at least one compute entry point"
            );
        }
    }

    #[test]
    fn gpu_slab_from_mapped_fill_rejects_zero_width() {
        let Some(ctx) =
            crate::context::test_gpu_context("gpu_slab_from_mapped_fill_rejects_zero_width")
        else {
            return;
        };
        let err = GpuSlab::from_mapped_fill(&ctx.device, 0, 4, 4, |_| Ok(()))
            .expect_err("zero width must fail");
        assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
    }

    #[test]
    fn gpu_slab_from_mapped_fill_rejects_zero_height() {
        let Some(ctx) =
            crate::context::test_gpu_context("gpu_slab_from_mapped_fill_rejects_zero_height")
        else {
            return;
        };
        let err = GpuSlab::from_mapped_fill(&ctx.device, 4, 0, 4, |_| Ok(()))
            .expect_err("zero height must fail");
        assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
    }

    #[test]
    fn gpu_slab_from_mapped_fill_rejects_stride_smaller_than_width() {
        let Some(ctx) = crate::context::test_gpu_context(
            "gpu_slab_from_mapped_fill_rejects_stride_smaller_than_width",
        ) else {
            return;
        };
        let err = GpuSlab::from_mapped_fill(&ctx.device, 8, 4, 4, |_| Ok(()))
            .expect_err("stride < width must fail");
        assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
    }

    #[test]
    fn gpu_slab_from_mapped_fill_propagates_fill_error() {
        let Some(ctx) =
            crate::context::test_gpu_context("gpu_slab_from_mapped_fill_propagates_fill_error")
        else {
            return;
        };
        let err = GpuSlab::from_mapped_fill(&ctx.device, 4, 4, 4, |_| {
            Err(GpuError::Unsupported("sentinel fill failure".into()))
        })
        .expect_err("fill callback error must propagate");
        assert!(matches!(err, GpuError::Unsupported(_)), "got {err:?}");
    }

    #[test]
    fn gpu_slab_upload_rejects_short_slice() {
        let Some(ctx) = crate::context::test_gpu_context("gpu_slab_upload_rejects_short_slice")
        else {
            return;
        };
        let short = [0.0f32; 15];
        let err = GpuSlab::upload(&ctx.device, &short, 4, 4, 4)
            .expect_err("slice shorter than height * stride must fail");
        assert!(matches!(err, GpuError::InvalidDimensions(_)), "got {err:?}");
    }

    #[test]
    fn gpu_slab_upload_accepts_padded_stride_and_formats_debug() {
        let Some(ctx) = crate::context::test_gpu_context(
            "gpu_slab_upload_accepts_padded_stride_and_extra_trailing_data",
        ) else {
            return;
        };
        // width=3, height=2, stride=4 -> needs 8 elements; supply 10 to verify prefix slice copy.
        let data = [1.0f32; 10];
        let slab = GpuSlab::upload(&ctx.device, &data, 3, 2, 4).expect("valid padded slab");
        assert_eq!(slab.width, 3);
        assert_eq!(slab.height, 2);
        assert_eq!(slab.stride, 4);
        let dbg = format!("{slab:?}");
        assert!(dbg.contains("GpuSlab"));
        assert!(dbg.contains("width: 3"));
        assert!(dbg.contains("height: 2"));
        assert!(dbg.contains("stride: 4"));
    }
}
