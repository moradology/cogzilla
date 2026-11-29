//! Thin server-side shim over [`cogzilla_catalog::pixel_selection`] that keeps
//! GPU mosaic compositing (`FoldGpuExt` / `try_gpu_composite`) and `EngineError`
//! conversions inside `cogzilla-server`.

use std::ops::{Deref, DerefMut};

pub(crate) use cogzilla_catalog::pixel_selection::{Sample, Selected, Selection};

use crate::engine::{EngineError, TileEngine};

/// Server-side GPU compositing extension for [`cogzilla_catalog::pixel_selection::Fold<f32>`].
pub(crate) trait FoldGpuExt {
    fn try_gpu_composite(
        &self,
        engine: &TileEngine,
        width: u32,
        height: u32,
    ) -> Option<Selected<f32>>;
}

impl FoldGpuExt for cogzilla_catalog::pixel_selection::Fold<f32> {
    fn try_gpu_composite(
        &self,
        engine: &TileEngine,
        width: u32,
        height: u32,
    ) -> Option<Selected<f32>> {
        let gpu = engine.accelerated()?;
        let gpu_method = self.method().gpu()?;
        let (nb, scenes) = self.held_scenes_for_gpu()?;
        if scenes.len() > 32 || (width as usize).saturating_mul(height as usize) != self.pixels() {
            return None;
        }
        let band_planes: Vec<Vec<&[f32]>> = (0..nb)
            .map(|b| {
                let b_off = b * self.pixels();
                scenes.iter().map(|s| &s[b_off..b_off + self.pixels()]).collect()
            })
            .collect();
        let gpu_bands = gpu
            .try_composite_mosaic(&crate::gpu_backend::MosaicCompositeRequest {
                width,
                height,
                input: crate::gpu_backend::MosaicCompositeInput::Bands(&band_planes),
                method: gpu_method,
                output: crate::gpu_backend::MosaicCompositeOutput::F32,
            })
            .and_then(crate::gpu_backend::MosaicCompositeResult::into_f32_bands)?;
        engine
            .stats
            .gpu_dispatches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut values = Vec::with_capacity(nb * self.pixels());
        for band_out in gpu_bands {
            values.extend_from_slice(&band_out);
        }
        Some(Selected { bands: nb, values })
    }
}

/// Thin newtype wrapper around [`cogzilla_catalog::pixel_selection::Fold`] so existing
/// server call sites keep `try_gpu_composite` and `EngineError` results without edits.
pub(crate) struct Fold<T = f32>(pub cogzilla_catalog::pixel_selection::Fold<T>);

impl<T> Deref for Fold<T> {
    type Target = cogzilla_catalog::pixel_selection::Fold<T>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for Fold<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Fold<f32> {
    pub(crate) fn try_gpu_composite(
        &self,
        engine: &TileEngine,
        width: u32,
        height: u32,
    ) -> Option<Selected<f32>> {
        FoldGpuExt::try_gpu_composite(&self.0, engine, width, height)
    }
}

impl<T: Sample> Fold<T> {
    pub(crate) fn new(method: Selection, bands: usize, pixels: usize, integer: bool) -> Self {
        Self(cogzilla_catalog::pixel_selection::Fold::new(
            method, bands, pixels, integer,
        ))
    }

    pub(crate) fn with_quality_expr(
        self,
        quality_expr: Option<&str>,
    ) -> Result<Self, EngineError> {
        self.0
            .with_quality_expr(quality_expr)
            .map(Self)
            .map_err(EngineError::from)
    }

    pub(crate) fn absent_as(self, value: T) -> Self {
        Self(self.0.absent_as(value))
    }

    #[allow(dead_code)]
    pub(crate) fn held_bytes(
        method: Selection,
        scenes: usize,
        bands: usize,
        pixels: usize,
    ) -> usize {
        cogzilla_catalog::pixel_selection::Fold::<T>::held_bytes(method, scenes, bands, pixels)
    }

    #[allow(dead_code)]
    pub(crate) fn working_bytes(method: Selection, bands: usize, pixels: usize) -> usize {
        cogzilla_catalog::pixel_selection::Fold::<T>::working_bytes(method, bands, pixels)
    }

    pub(crate) fn check_working_limit(
        method: Selection,
        bands: usize,
        pixels: usize,
        limit_bytes: usize,
        context_hint: &str,
    ) -> Result<(), EngineError> {
        cogzilla_catalog::pixel_selection::Fold::<T>::check_working_limit(
            method,
            bands,
            pixels,
            limit_bytes,
            context_hint,
        )
        .map_err(EngineError::from)
    }

    pub(crate) fn check_held_limit(
        method: Selection,
        scenes: usize,
        bands: usize,
        pixels: usize,
        limit_bytes: usize,
        context_hint: &str,
    ) -> Result<(), EngineError> {
        cogzilla_catalog::pixel_selection::Fold::<T>::check_held_limit(
            method,
            scenes,
            bands,
            pixels,
            limit_bytes,
            context_hint,
        )
        .map_err(EngineError::from)
    }

    pub(crate) fn finish(self) -> Option<Selected<T>> {
        self.0.finish()
    }
}
