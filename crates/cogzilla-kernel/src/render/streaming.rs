//! Incremental rendering of aligned, decoded raster rows on their native grid.
//! Callers must evaluate nodata in the source type before narrowing samples to
//! `f32`. Mark invalid samples as NaN or pass a separate validity mask.
//! Focal and DEM ring buffers use only the submitted tile's rows, without
//! cross-tile neighbor halos. [`ScanlineKernel::finish`] flushes their pending
//! rows. [`RowZipper::finish`] only validates that all streams are complete.

use super::{
    DemAlgorithm, DemPlaneGrid, RgbStyle, ShadedReliefStyle, SingleBandStyle, SpeckleAlgorithm,
    encode_terrain_plane_rgba, eval_dem_scalar_plane, eval_shaded_relief_plane_rgba,
    is_valid_mask_sample, rgb::write_rgb_nonclean_px, safe_rescale_denom, single_band::scalar_rgba,
};
use crate::ColorFormula;
use std::collections::VecDeque;

#[path = "speckle/rolling.rs"]
mod rolling;
use rolling::RollingSpeckle;
mod zipper;
pub use zipper::{RowZipper, VerticalSampling, ZippedRowBatch};

/// Failure to configure, advance, or finish a scanline stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ScanlineError {
    /// Invalid tile dimensions, band layout, or row count.
    #[error("invalid tile dimensions, band layout, or row count")]
    Layout,
    /// The mode cannot evaluate the algorithm or pixel size.
    #[error("the requested algorithm or pixel size is unsupported for this streaming mode")]
    Unsupported,
    /// The skew budget cannot accommodate this configuration or push.
    #[error("stream exceeds the configured maximum skew in output rows")]
    Skew,
    /// One or more input rows have yet to arrive.
    #[error("tile is missing input rows")]
    Incomplete,
}

fn check_dimensions(width: usize, height: usize) -> Result<(), ScanlineError> {
    let pixels = width.checked_mul(height).ok_or(ScanlineError::Layout)?;
    if pixels == 0 || pixels > isize::MAX as usize / 4 {
        return Err(ScanlineError::Layout);
    }
    Ok(())
}

/// All modes produce native-grid RGBA8. Only the color/stretch fields of the
/// render styles apply. The caller supplies already horizontally aligned rows.
#[derive(Debug, Clone, Copy)]
pub enum ScanlineMode<'a> {
    /// Colorize one scalar band.
    SingleBand(SingleBandStyle),
    /// Three color bands with an optional fourth straight alpha band (0..255).
    Rgb {
        /// Per-channel stretch.
        style: RgbStyle,
        /// Scaled per-channel fills from [`crate::BandSource::nodata_fill`].
        nodata_fill: [f32; 3],
        /// Supply a fourth straight alpha band in 0..=255, rounded to the nearest byte.
        alpha: bool,
        /// Optional color correction applied after stretching.
        color_formula: Option<&'a ColorFormula>,
    },
    /// Supply input bands in the compiled program's `used_bands` slot order.
    #[cfg(feature = "expr-vm")]
    Expression {
        /// Compiled pointwise expression.
        program: &'a crate::ExprProgram,
        /// Stretch and colormap for the output.
        style: SingleBandStyle,
    },
    /// Render a terrain algorithm using tile-local neighboring rows.
    DemRingBuffer {
        /// Terrain operator.
        algorithm: DemAlgorithm,
        /// Column spacing in meters.
        dx_m: f32,
        /// Row spacing in meters.
        dy_m: f32,
        /// Stretch and colormap for the output.
        style: SingleBandStyle,
    },
    /// Apply a rectangular Lee or Gamma-MAP filter to tile-local rows.
    FocalRingBuffer {
        /// Speckle filter and window size.
        algorithm: SpeckleAlgorithm,
        /// Stretch and colormap for the output.
        style: SingleBandStyle,
    },
}

/// Consecutive, tightly packed RGBA8 rows. Empty while waiting for lookahead.
#[derive(Debug)]
pub struct RgbaRowBatch {
    /// Zero-based output index of the first row.
    pub start_row: usize,
    /// Number of output rows in this batch.
    pub rows: usize,
    /// Row-major red, green, blue, and alpha bytes.
    pub rgba: Vec<u8>,
}

#[derive(Debug)]
struct DemRows {
    padded: VecDeque<f32>,
    stride: usize,
}

impl DemRows {
    fn push(&mut self, row: &[f32]) {
        if self.padded.len() == self.stride * 3 {
            self.padded.drain(..self.stride);
        }
        let first = self.padded.is_empty();
        self.padded.push_back(row[0]);
        self.padded.extend(row);
        self.padded.push_back(row[row.len() - 1]);
        if first {
            self.repeat_last();
        }
    }

    fn repeat_last(&mut self) {
        if self.padded.len() == 3 * self.stride {
            self.padded.drain(..self.stride);
        }
        let start = self.padded.len() - self.stride;
        for i in start..start + self.stride {
            self.padded.push_back(self.padded[i]);
        }
    }

    fn render(
        &mut self,
        alg: DemAlgorithm,
        dx_m: f32,
        dy_m: f32,
        style: SingleBandStyle,
        out: &mut Vec<u8>,
    ) {
        let w = self.stride - 2;
        let padded = self.padded.make_contiguous();
        let grid = DemPlaneGrid {
            w,
            h: 1,
            halo: 1,
            dx_m: dx_m.max(1e-9),
            dy_m: dy_m.max(1e-9),
        };
        if alg.is_pointwise_terrain() {
            out.extend(encode_terrain_plane_rgba(
                &padded[self.stride + 1..self.stride + 1 + w],
                alg,
            ));
        } else if matches!(alg, DemAlgorithm::ShadedRelief { .. }) {
            let relief = ShadedReliefStyle {
                min_val: style.rescale_min,
                inv_range: inverse_range(style),
                lut_rgb: &style.colormap.lut().rgb,
                custom: None,
                alg,
            };
            out.extend(eval_shaded_relief_plane_rgba(padded, grid, relief));
        } else {
            append_scalar(&eval_dem_scalar_plane(padded, grid, alg), style, out);
        }
    }
}

fn inverse_range(style: SingleBandStyle) -> f32 {
    255.0 / safe_rescale_denom(style.rescale_min, style.rescale_max)
}

fn append_scalar(values: &[f32], style: SingleBandStyle, out: &mut Vec<u8>) {
    let lut = style.colormap.lut();
    let inv = inverse_range(style);
    out.extend(
        values
            .iter()
            .flat_map(|&v| scalar_rgba(v, lut, inv, style.rescale_min)),
    );
}

#[derive(Debug)]
enum Window {
    Pointwise,
    Dem(DemRows),
    Speckle(RollingSpeckle),
}

/// A single ordered tile render, with only its required neighborhood retained.
#[derive(Debug)]
pub struct ScanlineKernel<'a> {
    width: usize,
    height: usize,
    received: usize,
    emitted: usize,
    mode: ScanlineMode<'a>,
    window: Window,
}

impl<'a> ScanlineKernel<'a> {
    /// Create a renderer for a nonempty tile and validate its mode.
    pub fn new(
        width: usize,
        height: usize,
        mut mode: ScanlineMode<'a>,
    ) -> Result<Self, ScanlineError> {
        check_dimensions(width, height)?;
        let window = match &mut mode {
            ScanlineMode::DemRingBuffer {
                algorithm,
                dx_m,
                dy_m,
                ..
            } => {
                if ![*dx_m, *dy_m].iter().all(|v| v.is_finite() && *v > 0.0) {
                    return Err(ScanlineError::Unsupported);
                }
                *algorithm =
                    algorithm.resolve_for_pixel_size((f64::from(*dx_m) + f64::from(*dy_m)) / 2.0);
                if algorithm.halo_pixels() > 1
                    || algorithm.is_horizon()
                    || algorithm.uses_horizon_lighting()
                {
                    return Err(ScanlineError::Unsupported);
                }
                if width + 2 > isize::MAX as usize / 12 {
                    return Err(ScanlineError::Layout);
                }
                Window::Dem(DemRows {
                    padded: VecDeque::new(),
                    stride: width + 2,
                })
            }
            ScanlineMode::FocalRingBuffer { algorithm, .. } => {
                if matches!(algorithm, SpeckleAlgorithm::RefinedLee { .. }) {
                    return Err(ScanlineError::Unsupported);
                }
                if width + 1 > isize::MAX as usize / 32 {
                    return Err(ScanlineError::Layout);
                }
                Window::Speckle(RollingSpeckle::new(width, *algorithm))
            }
            #[cfg(feature = "expr-vm")]
            ScanlineMode::Expression { program, .. }
                if !program.stages.is_empty() || program.halo_pixels() > 0 =>
            {
                return Err(ScanlineError::Unsupported);
            }
            _ => Window::Pointwise,
        };
        Ok(Self {
            width,
            height,
            mode,
            window,
            received: 0,
            emitted: 0,
        })
    }

    /// Append `rows` in raster order. Each plane (and optional validity mask)
    /// must contain exactly `width * rows` samples. A finite positive mask
    /// means valid. Rejected batches leave the kernel at the same row.
    pub fn push(
        &mut self,
        rows: usize,
        bands: &[&[f32]],
        mask: Option<&[f32]>,
    ) -> Result<RgbaRowBatch, ScanlineError> {
        let expected = match self.mode {
            ScanlineMode::Rgb { alpha, .. } => 3 + usize::from(alpha),
            #[cfg(feature = "expr-vm")]
            ScanlineMode::Expression { program, .. } => program.used_bands.len(),
            _ => 1,
        };
        if rows > self.height - self.received {
            return Err(ScanlineError::Layout);
        }
        let n = rows * self.width;
        if bands.len() != expected
            || bands.iter().any(|b| b.len() != n)
            || mask.is_some_and(|m| m.len() != n)
        {
            return Err(ScanlineError::Layout);
        }
        let start_row = self.emitted;
        let mut rgba = Vec::with_capacity(n * 4);
        match self.mode {
            ScanlineMode::SingleBand(style) => append_scalar(bands[0], style, &mut rgba),
            ScanlineMode::Rgb {
                style,
                nodata_fill,
                alpha,
                color_formula,
            } => {
                let mins = style.rescale_min;
                let inv = std::array::from_fn(|i| {
                    255.0 / safe_rescale_denom(mins[i], style.rescale_max[i])
                });
                rgba.resize(n * 4, 0);
                for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
                    write_rgb_nonclean_px(
                        px,
                        0,
                        [bands[0][i], bands[1][i], bands[2][i]],
                        inv,
                        mins,
                        nodata_fill,
                    );
                    if alpha && px[3] != 0 {
                        px[3] = bands[3][i].round().clamp(0.0, 255.0) as u8;
                        if px[3] == 0 {
                            px.fill(0);
                        }
                    }
                }
                if let Some(formula) = color_formula {
                    formula.apply_buffer_in_place(&mut rgba, 4);
                }
            }
            #[cfg(feature = "expr-vm")]
            ScanlineMode::Expression { program, style } => {
                let mut values = vec![0.0; n];
                program.eval_plane_with_halo(bands, self.width, rows, &mut values);
                append_scalar(&values, style, &mut rgba);
            }
            ScanlineMode::DemRingBuffer { .. } | ScanlineMode::FocalRingBuffer { .. } => {
                let mut masked = Vec::new();
                for (y, row) in bands[0].chunks_exact(self.width).enumerate() {
                    let row = if let Some(mask) = mask {
                        masked.clear();
                        masked.extend(row.iter().enumerate().map(|(x, &v)| {
                            if is_valid_mask_sample(f64::from(mask[y * self.width + x])) {
                                v
                            } else {
                                f32::NAN
                            }
                        }));
                        &masked
                    } else {
                        row
                    };
                    match &mut self.window {
                        Window::Dem(dem) => dem.push(row),
                        Window::Speckle(filter) => filter.push(row),
                        Window::Pointwise => unreachable!(),
                    }
                    self.received += 1;
                    if self.received - self.emitted > self.radius() {
                        self.emit_window(&mut rgba);
                    }
                }
                return Ok(RgbaRowBatch {
                    start_row,
                    rows: self.emitted - start_row,
                    rgba,
                });
            }
        }
        if let Some(mask) = mask {
            for (&m, px) in mask.iter().zip(rgba.chunks_exact_mut(4)) {
                if !is_valid_mask_sample(f64::from(m)) {
                    px.fill(0);
                }
            }
        }
        self.received += rows;
        self.emitted += rows;
        Ok(RgbaRowBatch {
            start_row,
            rows,
            rgba,
        })
    }

    fn radius(&self) -> usize {
        match self.mode {
            ScanlineMode::DemRingBuffer { .. } => 1,
            ScanlineMode::FocalRingBuffer { algorithm, .. } => algorithm.halo_pixels(),
            _ => 0,
        }
    }

    fn emit_window(&mut self, rgba: &mut Vec<u8>) {
        match (&mut self.window, self.mode) {
            (
                Window::Dem(dem),
                ScanlineMode::DemRingBuffer {
                    algorithm,
                    dx_m,
                    dy_m,
                    style,
                },
            ) => dem.render(algorithm, dx_m, dy_m, style, rgba),
            (Window::Speckle(filter), ScanlineMode::FocalRingBuffer { style, .. }) => {
                let lut = style.colormap.lut();
                let inv = inverse_range(style);
                filter.render(self.received - 1 - self.emitted, 0..self.width, |_, v| {
                    rgba.extend(scalar_rgba(v, lut, inv, style.rescale_min))
                });
            }
            _ => unreachable!(),
        }
        self.emitted += 1;
    }

    /// Flush the bottom halo after all input has arrived. Repeated calls emit zero rows.
    pub fn finish(&mut self) -> Result<RgbaRowBatch, ScanlineError> {
        if self.received != self.height {
            return Err(ScanlineError::Incomplete);
        }
        let start_row = self.emitted;
        let rows = self.height - start_row;
        let mut rgba = Vec::with_capacity(rows * self.width * 4);
        if rows > 0
            && let Window::Dem(dem) = &mut self.window
        {
            dem.repeat_last();
        }
        while self.emitted < self.height {
            self.emit_window(&mut rgba);
        }
        Ok(RgbaRowBatch {
            start_row,
            rows,
            rgba,
        })
    }
}

#[cfg(test)]
mod tests;
