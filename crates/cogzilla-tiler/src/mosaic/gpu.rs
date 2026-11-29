//! GPU mosaic compositing extension (`FoldGpuExt`) for [`cogzilla_catalog::pixel_selection::Fold<f32>`].

use cogzilla_catalog::pixel_selection::{Fold, Selected};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::gpu::{MosaicCompositeInput, MosaicCompositeOutput, MosaicCompositeRequest, MosaicCompositeResult};

/// GPU compositing extension for [`Fold<f32>`] backed by [`TilerContext::gpu`].
pub trait FoldGpuExt {
    fn try_gpu_composite<S: CogBlockStore>(
        &self,
        ctx: &TilerContext<S>,
        width: u32,
        height: u32,
    ) -> Option<Selected<f32>>;
}

impl FoldGpuExt for Fold<f32> {
    fn try_gpu_composite<S: CogBlockStore>(
        &self,
        ctx: &TilerContext<S>,
        width: u32,
        height: u32,
    ) -> Option<Selected<f32>> {
        let gpu = ctx.gpu.as_deref()?;
        let gpu_method = self.method().gpu()?;
        let (nb, scenes) = self.held_scenes_for_gpu()?;
        if scenes.len() > 32 || (width as usize).saturating_mul(height as usize) != self.pixels() {
            return None;
        }
        let band_planes: Vec<Vec<&[f32]>> = (0..nb)
            .map(|b| {
                let b_off = b * self.pixels();
                scenes
                    .iter()
                    .map(|s| &s[b_off..b_off + self.pixels()])
                    .collect()
            })
            .collect();
        let gpu_bands = gpu
            .try_composite_mosaic(&MosaicCompositeRequest {
                width,
                height,
                input: MosaicCompositeInput::Bands(&band_planes),
                method: gpu_method,
                output: MosaicCompositeOutput::F32,
            })
            .and_then(MosaicCompositeResult::into_f32_bands)?;
        ctx.stats
            .gpu_dispatches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut values = Vec::with_capacity(nb * self.pixels());
        for band_out in gpu_bands {
            values.extend_from_slice(&band_out);
        }
        Some(Selected { bands: nb, values })
    }
}
