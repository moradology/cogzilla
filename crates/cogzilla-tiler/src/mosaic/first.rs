//! Typed `Selection::First` pixel accumulator (`FirstAccumulator`) and unified scene
//! error / out-of-bounds state tracker (`SceneErrorTracker`) for mosaic loops.
//!
//! Replaces ad-hoc bags of mutually exclusive locals (`acc_rgba`, `acc_f32`, `acc_f64`,
//! `out_kind_f64`, `filled_mask`, `filled`, `opaque_count`, `any_ok`, `last_err`,
//! `used_assets`, `failed_assets`) across `engine.rs`, `reader.rs`, `render_ops.rs`,
//! and `composite_ops.rs`.

use bytes::Bytes;
use cogzilla_raster::SampleType;

use crate::array_type::DtypeRule;
use crate::error::{TilerError, asset_fetch_error};
use crate::mosaic::engine::{
    composite_float_first, composite_float_first_with, composite_rgba_first, fill_unfilled_planes,
    is_skippable_scene_error,
};
use crate::plan::RenderStyle;

/// Outcome of rendering one scene inside a mosaic loop.
pub(crate) enum SceneRenderStep {
    Rendered(Bytes),
    OutOfBounds,
    Skipped,
}

/// Tracks scene-level success, out-of-bounds, and tolerated-failure state across mosaic loops.
#[derive(Default)]
pub(crate) struct SceneErrorTracker {
    #[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
    used_assets: Vec<String>,
    failed_assets: Vec<String>,
    rendered_any: bool,
    saw_oob: bool,
    last_err: Option<TilerError>,
}

impl SceneErrorTracker {
    #[inline]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Record a scene that rendered pixels and append its asset URIs to `used_assets`.
    #[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
    #[inline]
    pub(crate) fn record_used(&mut self, scene: &[String]) {
        self.rendered_any = true;
        self.used_assets.extend(scene.iter().cloned());
    }

    /// Record that a scene rendered pixels (when `used_assets` is not tracked).
    #[inline]
    pub(crate) fn record_rendered(&mut self) {
        self.rendered_any = true;
    }

    /// Record a scene that opened cleanly but did not intersect the requested window.
    #[inline]
    pub(crate) fn record_oob(&mut self) {
        self.saw_oob = true;
    }

    /// Record a tolerated per-scene error and optionally append the scene URIs to `failed_assets`.
    #[inline]
    pub(crate) fn record_skippable_err(
        &mut self,
        scene: &[String],
        track_failed: bool,
        err: TilerError,
    ) {
        if track_failed {
            self.failed_assets.extend(scene.iter().cloned());
        }
        self.last_err = Some(err);
    }

    /// Record a tolerated per-scene error using redacted HTTP URLs and `asset_fetch_error`
    /// wrapping for `TilerError::Io` (matching `TilerContext::fold_mosaic_scenes`).
    #[inline]
    pub(crate) fn record_skippable_err_redacted(&mut self, scene: &[String], err: TilerError) {
        self.failed_assets
            .extend(scene.iter().map(|u| cogzilla_io::redact_http_url(u)));
        self.last_err = Some(match err {
            TilerError::Io(io) => asset_fetch_error(&scene[0], io),
            other => other,
        });
    }

    /// Merge failures collected inside an async scene future in deterministic scene order.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[inline]
    pub(crate) fn merge_local_failure(&mut self, failed: Vec<String>, err: Option<TilerError>) {
        self.failed_assets.extend(failed);
        if let Some(e) = err {
            self.last_err = Some(e);
        }
    }

    /// Classify a per-scene render result using the unified mosaic error policy.
    ///
    /// - `Ok(bytes)` -> `Ok(SceneRenderStep::Rendered(bytes))`
    /// - `Err(TilerError::NotFound(_))` -> `Ok(SceneRenderStep::OutOfBounds)`
    /// - `Err(e)` if `tolerate && is_skippable_scene_error(&e)` -> records failure and returns
    ///   `Ok(SceneRenderStep::Skipped)`
    /// - Any other `Err(e)` -> propagates immediately.
    pub(crate) fn classify_render_result(
        &mut self,
        res: Result<Bytes, TilerError>,
        scene: &[String],
        track_failed: bool,
        tolerate: bool,
    ) -> Result<SceneRenderStep, TilerError> {
        match res {
            Ok(bytes) => Ok(SceneRenderStep::Rendered(bytes)),
            Err(TilerError::NotFound(_)) => Ok(SceneRenderStep::OutOfBounds),
            Err(e) if tolerate && is_skippable_scene_error(&e) => {
                self.record_skippable_err(scene, track_failed, e);
                Ok(SceneRenderStep::Skipped)
            }
            Err(e) => Err(e),
        }
    }

    /// Observe one [`SceneRenderStep`], updating `rendered_any` / `saw_oob` explicitly and
    /// returning the rendered bytes when `SceneRenderStep::Rendered`.
    #[inline]
    pub(crate) fn observe_step(&mut self, step: SceneRenderStep) -> Option<Bytes> {
        match step {
            SceneRenderStep::Rendered(bytes) => {
                self.rendered_any = true;
                Some(bytes)
            }
            SceneRenderStep::OutOfBounds => {
                self.saw_oob = true;
                None
            }
            SceneRenderStep::Skipped => None,
        }
    }

    /// `true` if at least one scene rendered pixels.
    #[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
    #[inline]
    pub(crate) fn rendered_any(&self) -> bool {
        self.rendered_any
    }

    /// `true` if at least one scene opened cleanly (either rendered or was out of bounds).
    #[inline]
    pub(crate) fn opened_any(&self) -> bool {
        self.rendered_any || self.saw_oob
    }

    /// Take the last recorded skippable error, if any.
    #[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
    #[inline]
    pub(crate) fn take_last_err(&mut self) -> Option<TilerError> {
        self.last_err.take()
    }

    /// Fail with the last tolerated error when no scene opened. All-out-of-bounds is a valid
    /// empty result here (XYZ tiles and `MosaicReader`).
    pub(crate) fn finish(&mut self) -> Result<(), TilerError> {
        match self.last_err.take() {
            Some(err) if !self.opened_any() => Err(err),
            _ => Ok(()),
        }
    }

    /// Finalize scene error tracking for routes that require at least one intersecting rendered
    /// scene (e.g. bbox composite endpoints returning 404 when no scene covers the bounds).
    ///
    /// - At least one scene rendered -> `Ok(())`.
    /// - Otherwise -> `Err(last_err)` if a skippable error was recorded, else `Err(empty_err())`.
    #[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
    pub(crate) fn finish_or_err(
        &mut self,
        empty_err: impl FnOnce() -> TilerError,
    ) -> Result<(), TilerError> {
        if self.rendered_any {
            Ok(())
        } else {
            Err(self.last_err.take().unwrap_or_else(empty_err))
        }
    }

    /// Drain recorded failed assets into `out` (useful when callers own a `&mut Vec<String>`).
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[inline]
    pub(crate) fn drain_failed_into(&mut self, out: &mut Vec<String>) {
        out.append(&mut self.failed_assets);
    }

    /// Consume the tracker into `(used_assets, failed_assets)`.
    #[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
    #[inline]
    pub(crate) fn into_assets(self) -> (Vec<String>, Vec<String>) {
        (self.used_assets, self.failed_assets)
    }

    /// Consume the tracker into `failed_assets`.
    #[inline]
    pub(crate) fn into_failed_assets(self) -> Vec<String> {
        self.failed_assets
    }

    /// Consume the tracker into `used_assets`.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[inline]
    pub(crate) fn into_used_assets(self) -> Vec<String> {
        self.used_assets
    }
}

/// Typed `Selection::First` pixel accumulator enforcing mutually exclusive `Rgba`, `F32`, and
/// `F64` state by construction.
pub(crate) enum FirstAccumulator {
    Rgba {
        buf: Vec<u8>,
        n_px: usize,
        filled: usize,
        opaque: usize,
    },
    F32 {
        bands: Option<usize>,
        buf: Vec<f32>,
        filled_mask: Vec<bool>,
        n_px: usize,
        filled: usize,
    },
    F64 {
        bands: Option<usize>,
        buf: Vec<f64>,
        filled_mask: Vec<bool>,
        n_px: usize,
        filled: usize,
        dtype_rule: DtypeRule,
    },
}

impl FirstAccumulator {
    /// Allocate an RGBA `Selection::First` accumulator for `n_px` pixels.
    #[inline]
    pub(crate) fn rgba(n_px: usize) -> Self {
        Self::Rgba {
            buf: vec![0u8; n_px.saturating_mul(4)],
            n_px,
            filled: 0,
            opaque: 0,
        }
    }

    /// Allocate a lazy-band `f32` `Selection::First` accumulator for `n_px` pixels.
    #[inline]
    pub(crate) fn f32(n_px: usize) -> Self {
        Self::F32 {
            bands: None,
            buf: Vec::new(),
            filled_mask: vec![false; n_px],
            n_px,
            filled: 0,
        }
    }

    /// Allocate a fixed-band `f32` `Selection::First` accumulator for `bands * n_px` samples.
    #[inline]
    pub(crate) fn f32_with_bands(bands: usize, n_px: usize) -> Self {
        Self::F32 {
            bands: Some(bands),
            buf: vec![f32::NAN; bands.saturating_mul(n_px)],
            filled_mask: vec![false; n_px],
            n_px,
            filled: 0,
        }
    }

    /// Allocate a lazy-band `f64` `Selection::First` accumulator for `n_px` pixels.
    #[inline]
    pub(crate) fn f64(n_px: usize) -> Self {
        Self::F64 {
            bands: None,
            buf: Vec::new(),
            filled_mask: vec![false; n_px],
            n_px,
            filled: 0,
            dtype_rule: DtypeRule::empty(),
        }
    }

    /// Allocate a fixed-band `f64` `Selection::First` accumulator for `bands * n_px` samples.
    #[inline]
    pub(crate) fn f64_with_bands(bands: usize, n_px: usize) -> Self {
        Self::F64 {
            bands: Some(bands),
            buf: vec![f64::NAN; bands.saturating_mul(n_px)],
            filled_mask: vec![false; n_px],
            n_px,
            filled: 0,
            dtype_rule: DtypeRule::empty(),
        }
    }

    /// Record a scene's [`SampleType`] into the associative [`DtypeRule`] (for `F64` outputs).
    #[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
    #[inline]
    pub(crate) fn record_sample_type(&mut self, st: SampleType) {
        if let Self::F64 { dtype_rule, .. } = self {
            dtype_rule.insert(st);
        }
    }

    /// Merge a scene's [`DtypeRule`] into the accumulator (for `F64` outputs).
    #[inline]
    pub(crate) fn record_dtype_rule(&mut self, rule: DtypeRule) {
        if let Self::F64 { dtype_rule, .. } = self {
            *dtype_rule = dtype_rule.merge(rule);
        }
    }

    /// Composite one RGBA scene onto an `Rgba` accumulator.
    ///
    /// Any pixel with `alpha > 0` claims its slot (incrementing `filled` for early exit),
    /// while only `alpha == 255` increments `opaque`.
    pub(crate) fn push_rgba(&mut self, src: &[u8]) {
        if let Self::Rgba {
            buf,
            filled,
            opaque,
            ..
        } = self
        {
            composite_rgba_first(buf, src, filled, opaque);
        }
    }

    /// Composite one CHW `f32` scene onto an `F32` accumulator, lazily sizing band count on
    /// the first valid scene and skipping scenes with mismatched band counts.
    pub(crate) fn push_f32(&mut self, src: &[u8]) {
        self.push_f32_with(src, |v| !v.is_nan());
    }

    /// Composite one CHW `f32` scene onto an `F32` accumulator, claiming a pixel only when at
    /// least one band is finite (`v.is_finite()`, excluding both `NaN` and `±Inf`).
    pub(crate) fn push_f32_finite(&mut self, src: &[u8]) {
        self.push_f32_with(src, f32::is_finite);
    }

    fn push_f32_with(&mut self, src: &[u8], is_valid: impl Fn(f32) -> bool) {
        let Self::F32 {
            bands,
            buf,
            filled_mask,
            n_px,
            filled,
        } = self
        else {
            return;
        };
        if *n_px == 0 || !src.len().is_multiple_of((*n_px) * 4) {
            return;
        }
        let nb = src.len() / ((*n_px) * 4);
        if nb == 0 {
            return;
        }
        let acc_nb = *bands.get_or_insert_with(|| {
            buf.resize(nb * (*n_px), f32::NAN);
            nb
        });
        if acc_nb != nb {
            return;
        }
        composite_float_first_with::<f32, f32>(buf, filled_mask, src, nb, *n_px, filled, is_valid);
    }

    /// Validate and composite one CHW `f64` scene onto an `F64` accumulator, lazily sizing band
    /// count on the first valid scene and skipping scenes with mismatched band counts.
    pub(crate) fn push_f64(
        &mut self,
        src: &[u8],
        expected_nb: usize,
        w: usize,
        h: usize,
    ) -> Result<(), TilerError> {
        let Self::F64 {
            bands,
            buf,
            filled_mask,
            n_px,
            filled,
            ..
        } = self
        else {
            return Ok(());
        };
        if *n_px == 0 {
            return Ok(());
        }
        crate::buffer::ChwShape::new(expected_nb, h, w).validate_byte_len(8, src.len())?;
        let acc_nb = *bands.get_or_insert_with(|| {
            buf.resize(expected_nb * (*n_px), f64::NAN);
            expected_nb
        });
        if acc_nb != expected_nb {
            return Ok(());
        }
        composite_float_first::<f64, f64>(buf, filled_mask, src, expected_nb, *n_px, filled);
        Ok(())
    }

    /// Composite a pre-sized CHW `f64` or `f32` scene onto a fixed-band `F64` accumulator
    /// (used by `TilerContext::render_mosaic_impl` where scenes may emit either `RawF64` or
    /// `RawF32`).
    pub(crate) fn push_f64_or_f32(&mut self, src: &[u8]) {
        let Self::F64 {
            bands: Some(nb),
            buf,
            filled_mask,
            n_px,
            filled,
            ..
        } = self
        else {
            return;
        };
        if src.len() == (*nb) * (*n_px) * 8 {
            composite_float_first::<f64, f64>(buf, filled_mask, src, *nb, *n_px, filled);
        } else {
            composite_float_first::<f32, f64>(buf, filled_mask, src, *nb, *n_px, filled);
        }
    }

    /// Number of pixels claimed by any scene so far.
    #[inline]
    pub(crate) fn filled(&self) -> usize {
        match self {
            Self::Rgba { filled, .. } | Self::F32 { filled, .. } | Self::F64 { filled, .. } => {
                *filled
            }
        }
    }

    /// Total target pixels.
    #[inline]
    pub(crate) fn n_px(&self) -> usize {
        match self {
            Self::Rgba { n_px, .. } | Self::F32 { n_px, .. } | Self::F64 { n_px, .. } => *n_px,
        }
    }

    /// `true` once every pixel has been claimed (discovery / scene loop can stop early).
    #[inline]
    pub(crate) fn is_complete(&self) -> bool {
        self.filled() >= self.n_px()
    }

    /// `true` when at least one pixel remains unclaimed.
    #[cfg(any(test, all(feature = "native-io", not(target_arch = "wasm32"))))]
    #[inline]
    pub(crate) fn has_unfilled_pixels(&self) -> bool {
        self.n_px() > 0 && self.filled() < self.n_px()
    }

    /// `true` when every pixel is fully opaque (`alpha == 255`).
    #[inline]
    pub(crate) fn is_opaque(&self) -> bool {
        match self {
            Self::Rgba { opaque, n_px, .. } => *opaque == *n_px,
            Self::F32 { filled, n_px, .. } | Self::F64 { filled, n_px, .. } => *filled == *n_px,
        }
    }

    /// Apply a terrain encoding's `nodata_height` fill to unclaimed float pixels, materializing
    /// lazy-band buffers with `default_bands` when no scene has populated the buffer yet (e.g.
    /// all-out-of-bounds tiles).
    #[inline]
    pub(crate) fn fill_unfilled_planes(&mut self, style: &RenderStyle, default_bands: usize) {
        if style.terrain_nodata_fill().is_none() {
            return;
        }
        match self {
            Self::F32 {
                bands,
                buf,
                filled_mask,
                n_px,
                ..
            } => {
                if bands.is_none() {
                    *bands = Some(default_bands);
                    buf.resize(default_bands.saturating_mul(*n_px), f32::NAN);
                }
                fill_unfilled_planes(buf, filled_mask, style);
            }
            Self::F64 {
                bands,
                buf,
                filled_mask,
                n_px,
                ..
            } => {
                if bands.is_none() {
                    *bands = Some(default_bands);
                    buf.resize(default_bands.saturating_mul(*n_px), f64::NAN);
                }
                fill_unfilled_planes(buf, filled_mask, style);
            }
            Self::Rgba { .. } => {}
        }
    }

    /// Consume an `Rgba` accumulator into its pixel buffer.
    #[inline]
    pub(crate) fn into_rgba(self) -> Vec<u8> {
        match self {
            Self::Rgba { buf, .. } => buf,
            _ => Vec::new(),
        }
    }

    /// Consume an `F32` accumulator into `(bands, values)`, synthesizing an all-NaN buffer of
    /// `default_nb` bands if no scene contributed pixels.
    #[inline]
    pub(crate) fn into_f32_or_default(self, default_nb: usize) -> (usize, Vec<f32>) {
        match self {
            Self::F32 {
                bands: Some(nb),
                buf,
                ..
            } => (nb, buf),
            Self::F32 { n_px, .. } => (default_nb, vec![f32::NAN; default_nb * n_px]),
            _ => (default_nb, Vec::new()),
        }
    }

    /// Consume an `F64` accumulator into `(bands, values, resolved_sample_type)`, synthesizing
    /// an all-NaN buffer of `default_nb` bands if no scene contributed pixels.
    #[inline]
    pub(crate) fn into_f64_or_default(
        self,
        default_nb: usize,
    ) -> (usize, Vec<f64>, Option<SampleType>) {
        match self {
            Self::F64 {
                bands: Some(nb),
                buf,
                dtype_rule,
                ..
            } => (nb, buf, dtype_rule.resolve()),
            Self::F64 {
                n_px, dtype_rule, ..
            } => (
                default_nb,
                vec![f64::NAN; default_nb * n_px],
                dtype_rule.resolve(),
            ),
            _ => (default_nb, Vec::new(), None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infinite_samples_do_not_claim_a_pixel() {
        let bytes = |v: [f32; 2]| v.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<u8>>();
        let mut acc = FirstAccumulator::f32(2);
        acc.push_f32_finite(&bytes([f32::INFINITY, 3.0]));
        acc.push_f32_finite(&bytes([7.0, 99.0]));
        assert_eq!(acc.into_f32_or_default(1), (1, vec![7.0, 3.0]));
    }

    #[test]
    fn terrain_nodata_height_fills_a_canvas_no_scene_reached() {
        let style = RenderStyle::Terrain {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Terrarium { nodata_height: Some(0.0) },
            math: None,
        };
        let mut acc = FirstAccumulator::f32(1);
        acc.fill_unfilled_planes(&style, 3);
        assert_eq!(acc.into_f32_or_default(3), (3, vec![128.0, 0.0, 0.0]));
    }

    #[test]
    fn out_of_bounds_is_empty_for_tiles_and_not_found_for_bbox() {
        let mut tracker = SceneErrorTracker::new();
        tracker.record_skippable_err(&[], false, TilerError::BadGateway("502".into()));
        assert!(tracker.finish().is_err());
        tracker.record_skippable_err(&[], false, TilerError::BadGateway("502".into()));
        tracker.record_oob();
        assert!(tracker.finish().is_ok());
        assert!(tracker.finish_or_err(|| TilerError::NotFound("none".into())).is_err());
    }
}
