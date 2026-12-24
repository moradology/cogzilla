//! The `algorithm=` of a `pixel_selection=count` mosaic, worked on the scene count (#3334).
//!
//! TiTiler runs an algorithm on the merged picture. Scenes are therefore read without it (a
//! scene's slope says nothing about how many scenes there are), folded into one band of counts,
//! and only then is the algorithm applied. Neighbourhood algorithms count scenes on a grid that
//! is wider than the output by their halo.

use cogzilla_kernel::CustomColormapLookup;
use cogzilla_kernel::pixel_selection::Selected;
use cogzilla_proj::CrsModel;
use cogzilla_tms::GeoBox;

use crate::algorithms::ResolvedDemGrid;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::custom::CustomAlgorithmInvocation;
use crate::error::TilerError;
use crate::mosaic::render_ops::MAX_MEDIAN_BUFFER_BYTES;
use crate::plan::RenderStyle;

/// Largest side the bbox renderer draws at once.
const MAX_READ_DIM: u32 = 4096;

/// An algorithm applied to the scene count.
#[derive(Debug, Clone)]
// There is one per request, so its size does not matter.
#[allow(clippy::large_enum_variant)]
pub enum CountAlgorithm {
    /// A built-in algorithm, as the style of a one-band raster: it reads band 1, the count.
    Style(RenderStyle),
    /// An algorithm the host registered.
    Custom(CustomAlgorithmInvocation),
}

/// What an algorithm made of the count.
#[derive(Debug)]
pub(super) struct CountResult {
    pub selected: Selected,
    /// Opacity of each pixel, 0 to 255, when some pixel is translucent.
    pub alpha: Option<Vec<f32>>,
}

impl CountResult {
    /// `alpha` is kept only when it says more than the missing pixels of `selected` do.
    fn new(selected: Selected, alpha: impl Iterator<Item = u8> + Clone) -> Self {
        let alpha = alpha
            .clone()
            .any(|a| !matches!(a, 0 | 255))
            .then(|| alpha.map(f32::from).collect());
        Self { selected, alpha }
    }
}

impl From<Selected> for CountResult {
    fn from(selected: Selected) -> Self {
        Self {
            selected,
            alpha: None,
        }
    }
}

/// A north-up pixel grid.
#[derive(Debug, Clone, Copy)]
pub(super) struct CountGrid {
    pub bbox: [f64; 4],
    pub width: u32,
    pub height: u32,
}

impl CountGrid {
    pub(super) fn pixels(&self) -> usize {
        (self.width as usize).saturating_mul(self.height as usize)
    }

    fn padded(self, pad: u32) -> Self {
        let [x0, y0, x1, y1] = self.bbox;
        let dx = (x1 - x0) / f64::from(self.width) * f64::from(pad);
        let dy = (y1 - y0) / f64::from(self.height) * f64::from(pad);
        Self {
            bbox: [x0 - dx, y0 - dy, x1 + dx, y1 + dy],
            width: self.width.saturating_add(pad.saturating_mul(2)),
            height: self.height.saturating_add(pad.saturating_mul(2)),
        }
    }

    /// The bytes a fold on this grid may work in for an output of `out`: what any fold may, and
    /// as much again for the halo, so that a halo does not turn the largest output away.
    pub(super) fn fold_limit(&self, out: CountGrid, sample: usize) -> usize {
        let halo = self.pixels().saturating_sub(out.pixels());
        MAX_MEDIAN_BUFFER_BYTES + halo.saturating_mul(sample).min(MAX_MEDIAN_BUFFER_BYTES)
    }

    /// The columns of the grid as `(first, width, shift)`, where `shift` leads to the box they are
    /// read in. Columns beyond the 180th meridian of a cylindrical projection are read at the
    /// other side of the world. A geographic grid has none: reads wrap there.
    fn column_spans(&self, crs: &CrsModel) -> [(u32, u32, f64); 3] {
        let whole = [(0, self.width, 0.0), (0, 0, 0.0), (0, 0, 0.0)];
        if crs.is_geographic() {
            return whole;
        }
        let x_of = |lon, lat| crs.from_lonlat_deg_raw(lon, lat).0;
        let (west, east) = (x_of(-180.0, 0.0), x_of(180.0, 0.0));
        let world = east - west;
        let straight = |x: f64, lon| (x_of(lon, 60.0) - x).abs() <= 1e-9 * world;
        if !(world > 0.0 && straight(west, -180.0) && straight(east, 180.0)) {
            return whole;
        }
        let dx = (self.bbox[2] - self.bbox[0]) / f64::from(self.width);
        let centre = |col: u32| self.bbox[0] + (f64::from(col) + 0.5) * dx;
        let left = (0..self.width).take_while(|&c| centre(c) < west).count() as u32;
        let right = (left..self.width)
            .rev()
            .take_while(|&c| centre(c) > east)
            .count() as u32;
        [
            (0, left, world),
            (left, self.width - left - right, 0.0),
            (self.width - right, right, -world),
        ]
    }

    /// The grid in parts that the renderer can draw: none has a side over [`MAX_READ_DIM`] or
    /// crosses the 180th meridian. Most grids are one part.
    pub(super) fn parts(&self, crs: &CrsModel) -> Vec<CountPart> {
        let [x0, _, x1, y1] = self.bbox;
        let dx = (x1 - x0) / f64::from(self.width);
        let dy = (y1 - self.bbox[1]) / f64::from(self.height);
        let mut parts = Vec::new();
        for (first, width, shift) in self.column_spans(crs) {
            for (row, height) in chunks(self.height) {
                for (col, width) in chunks(width) {
                    let col = first + col;
                    let x = |col: u32| x0 + f64::from(col) * dx + shift;
                    let y = |row: u32| y1 - f64::from(row) * dy;
                    parts.push(CountPart {
                        col,
                        row,
                        grid: CountGrid {
                            bbox: [x(col), y(row + height), x(col + width), y(row)],
                            width,
                            height,
                        },
                    });
                }
            }
        }
        parts
    }
}

/// `len` pixels as `(first, length)` runs of at most [`MAX_READ_DIM`].
fn chunks(len: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..len)
        .step_by(MAX_READ_DIM as usize)
        .map(move |first| (first, (len - first).min(MAX_READ_DIM)))
}

/// Part of a [`CountGrid`], from `col` and `row` on, and the grid to read it on.
#[derive(Debug, Clone, Copy)]
pub(super) struct CountPart {
    pub col: u32,
    pub row: u32,
    pub grid: CountGrid,
}

impl CountPart {
    /// Put `part`, planes read on `self.grid`, into the planes `whole` of a `width` x `height`
    /// grid.
    pub(super) fn copy(
        &self,
        part: &[u8],
        whole: &mut [u8],
        (width, height): (u32, u32),
        sample: usize,
    ) {
        let row_bytes = width as usize * sample;
        let part_row = self.grid.width as usize * sample;
        let start = self.row as usize * row_bytes + self.col as usize * sample;
        for (plane, part) in whole
            .chunks_exact_mut(height as usize * row_bytes)
            .zip(part.chunks_exact(self.grid.height as usize * part_row))
        {
            for (to, from) in plane[start..]
                .chunks_mut(row_bytes)
                .zip(part.chunks_exact(part_row))
            {
                to[..part_row].copy_from_slice(from);
            }
        }
    }
}

impl CountAlgorithm {
    /// The style that paints the result, or `None` when it is painted as plain bands.
    pub(super) fn paint_style(&self) -> Option<&RenderStyle> {
        match self {
            Self::Style(style) => Some(style),
            Self::Custom(_) => None,
        }
    }

    /// Pixels around the output that the algorithm reads.
    fn halo(&self, out: CountGrid, crs: &CrsModel) -> usize {
        match self {
            Self::Style(RenderStyle::Dem { algorithm, .. }) => {
                ResolvedDemGrid::from_bbox(
                    *algorithm,
                    out.bbox,
                    crs,
                    out.width as usize,
                    out.height as usize,
                )
                .halo
            }
            Self::Style(style) => style.halo_out_px(),
            Self::Custom(inv) => inv.algorithm.halo_pixels(),
        }
    }

    /// The grid to count scenes on for an output of `out`: wider by the halo.
    pub(super) fn read_grid(&self, out: CountGrid, crs: &CrsModel) -> CountGrid {
        out.padded(u32::try_from(self.halo(out, crs)).unwrap_or(u32::MAX))
    }

    /// Bounds of the scenes that shape a `width` x `height` picture of `bbox`, or `None` when
    /// the scenes under `bbox` are all of them.
    pub fn halo_bbox(
        &self,
        bbox: [f64; 4],
        crs: &CrsModel,
        width: u32,
        height: u32,
    ) -> Option<[f64; 4]> {
        let out = CountGrid {
            bbox,
            width: width.max(1),
            height: height.max(1),
        };
        let read = self.read_grid(out, crs);
        (read.width > out.width).then_some(read.bbox)
    }

    /// Work the algorithm on `count`, laid out on [`Self::read_grid`] of `out`. Pixels that
    /// `kept` leaves out have no value.
    ///
    /// A terrain encoding is worked out here for `numeric` output only, with its `nodata_height`
    /// in the pixels left out. For a picture the count itself comes back, because painting
    /// encodes it and must tell those pixels from the ones a `color_formula` changes.
    pub(super) fn apply(
        &self,
        mut count: Vec<f32>,
        out: CountGrid,
        crs: &CrsModel,
        lut: Option<&CustomColormapLookup>,
        kept: Option<&[bool]>,
        numeric: bool,
    ) -> Result<CountResult, TilerError> {
        let (w, h, n) = (out.width as usize, out.height as usize, out.pixels());
        let halo = self.halo(out, crs);
        let mut result = match self {
            Self::Custom(inv) => run_custom(inv, count, self.read_grid(out, crs), out, crs)?,
            Self::Style(RenderStyle::Terrain { algorithm, .. }) => {
                // Masked first, so that pixels left out take the encoding's `nodata_height`.
                mask(&mut count, kept);
                let count = Selected {
                    bands: 1,
                    values: count,
                };
                return Ok(if numeric {
                    crate::style::paint::encode_selected_terrain_f32(count, n, *algorithm)
                } else {
                    count
                }
                .into());
            }
            Self::Style(RenderStyle::Dem {
                algorithm,
                rescale,
                colormap,
                ..
            }) => {
                let dem = ResolvedDemGrid::from_bbox(*algorithm, out.bbox, crs, w, h);
                let grid = cogzilla_kernel::DemPlaneGrid {
                    w,
                    h,
                    halo,
                    dx_m: dem.dx_m,
                    dy_m: dem.dy_m,
                };
                if dem.algorithm.is_colorized_rgba() {
                    let rgba = cogzilla_kernel::eval_shaded_relief_plane(
                        &count,
                        grid,
                        cogzilla_kernel::ShadedReliefStyle {
                            ramp: cogzilla_raster::RescaleSpec::new(rescale.0, rescale.1),
                            lut_rgb: colormap.lut().rgb_table(),
                            custom: lut,
                            alg: dem.algorithm,
                        },
                    );
                    let channel = |c: usize| {
                        rgba.iter().map(move |px| {
                            if px[3] == 0 {
                                f32::NAN
                            } else {
                                f32::from(px[c])
                            }
                        })
                    };
                    CountResult::new(
                        Selected {
                            bands: 3,
                            values: (0..3).flat_map(channel).collect(),
                        },
                        rgba.iter().map(|px| px[3]),
                    )
                } else {
                    Selected {
                        bands: 1,
                        values: cogzilla_kernel::eval_dem_scalar_plane(&count, grid, dem.algorithm),
                    }
                    .into()
                }
            }
            Self::Style(RenderStyle::ExprVm { prog, .. }) => Selected {
                bands: 1,
                values: crate::stac::multi_asset::eval_window_expr(prog, &[&count], w, h, halo)?,
            }
            .into(),
            Self::Style(RenderStyle::Speckle { algorithm, .. }) => Selected {
                bands: 1,
                values: cogzilla_kernel::speckle_filter_plane(&count, w, h, *algorithm),
            }
            .into(),
            Self::Style(other) => {
                return Err(TilerError::BadRequest(format!(
                    "pixel_selection=count gives one band, which style {} cannot be made of",
                    other.variant_name()
                )));
            }
        };
        for plane in result.selected.values.chunks_exact_mut(n) {
            mask(plane, kept);
        }
        Ok(result)
    }
}

fn mask(plane: &mut [f32], kept: Option<&[bool]>) {
    for (v, &inside) in plane.iter_mut().zip(kept.unwrap_or_default()) {
        if !inside {
            *v = f32::NAN;
        }
    }
}

fn run_custom(
    inv: &CustomAlgorithmInvocation,
    count: Vec<f32>,
    grid: CountGrid,
    out: CountGrid,
    crs: &CrsModel,
) -> Result<CountResult, TilerError> {
    let input = RasterBuffer::try_new(
        GeoBox::from_bbox(grid.bbox, crs.clone(), grid.width, grid.height)?,
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::from_f32_planes(&[&count]),
        },
        RasterMask::AllValid,
        vec![BandMeta {
            name: "count".into(),
            source_sample_type: cogzilla_raster::SampleType::Float32,
            ..Default::default()
        }],
    )?;
    let result = inv.algorithm.execute(&input, inv.params.as_deref())?;
    let (w, h, n) = (out.width as usize, out.height as usize, out.pixels());
    if (result.width(), result.height()) != (w, h) {
        return Err(TilerError::BadRequest(format!(
            "custom algorithm returned {}x{} buffer for {w}x{h} target grid",
            result.width(),
            result.height(),
        )));
    }
    let bands = result.bands();
    let alpha = result.mask().to_alpha_vec(n);
    let mut values = Vec::with_capacity(bands * n);
    for band in 0..bands {
        let plane = result.band_as_f32(band).ok_or_else(|| {
            TilerError::Internal(format!("custom algorithm returned no band {}", band + 1))
        })?;
        values.extend(
            plane
                .iter()
                .zip(&alpha)
                .map(|(&v, &a)| if a == 0 { f32::NAN } else { v }),
        );
    }
    Ok(CountResult::new(
        Selected { bands, values },
        alpha.iter().copied(),
    ))
}

#[cfg(test)]
mod tests;
