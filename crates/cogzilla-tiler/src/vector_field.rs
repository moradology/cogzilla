//! Render vector products on a padded grid of U and V components.
use crate::encode::encode_npy_f32_planes;
use crate::style::paint::Paint;
use crate::{
    ColormapName, CrsModel, GeoBox, GlyphStyle, GlyphVector, OutputFormat, Selected, SpeedUnits,
    TilerError, UvFrame, VectorAlgorithm, compute_kinematics, pack_wind_png_rgba,
    rotate_uv_grid_to_earth, rotate_uv_grid_to_earth_sin_cos,
};
use bytes::Bytes;

/// Spacing, in pixels, of the lattice the grid convergence is sampled on and interpolated from.
const CONVERGENCE_STEP: usize = 8;

/// A vector-field algorithm with its resolved `algorithm_params`.
#[derive(Debug, Clone, Copy)]
pub struct VectorFieldOpts {
    pub alg: VectorAlgorithm,
    pub frame: UvFrame,
    glyph: Option<GlyphStyle>,
}

impl VectorFieldOpts {
    pub fn new(
        alg: VectorAlgorithm,
        frame: UvFrame,
        units: Option<SpeedUnits>,
        spacing: Option<u32>,
        line_width: Option<f32>,
        scale: Option<f32>,
    ) -> Self {
        let glyph = alg.glyph().map(|kind| {
            let mut style = GlyphStyle::new(kind);
            if let Some(units) = units {
                style.units = units;
            }
            if let Some(spacing) = spacing {
                let (lo, hi) = crate::GLYPH_SPACING_RANGE;
                style.spacing = spacing.clamp(lo, hi);
            }
            if let Some(width) = line_width {
                style.line_width = width.clamp(0.5, 6.0);
            }
            if let Some(scale) = scale.filter(|s| *s > 0.0) {
                style.scale = scale;
            }
            style
        });
        Self { alg, frame, glyph }
    }

    /// Pixels read past each side of the output: one for stencils, the glyph reach for overlays.
    pub fn halo(&self) -> usize {
        match self.glyph {
            Some(style) => style.halo_px(),
            None => usize::from(self.alg.needs_halo()),
        }
    }
}

/// Derive and encode `opts`' product from the `(U, V)` planes of the padded `grid` (`halo` pixels
/// past the output on each side), whose components are in `source`'s frame per `uv_frame`.
#[allow(clippy::too_many_arguments)]
pub fn finish_vector_field(
    u: &mut [f32],
    v: &mut [f32],
    grid: &GeoBox,
    halo: usize,
    source: &CrsModel,
    rescale: &[(f32, f32)],
    colormap: ColormapName,
    return_mask: bool,
    opts: &VectorFieldOpts,
    fmt: OutputFormat,
) -> Result<(Bytes, &'static str), TilerError> {
    let alg = opts.alg;
    // Kinematics difference along grid rows/columns as east/north; only these grids are aligned so.
    if alg.is_kinematic()
        && !matches!(
            grid.crs.projection(),
            cogzilla_proj::Projection::WebMercator
                | cogzilla_proj::Projection::WorldMercator
                | cogzilla_proj::Projection::Geographic
        )
    {
        return Err(TilerError::BadRequest(
            "vector-field kinematics require an east/north-aligned grid (WebMercatorQuad, WorldCRS84Quad, WorldMercatorWGS84Quad, or EPSG:4326 / EPSG:3857)".into(),
        ));
    }
    let (w, h) = (grid.width as usize, grid.height as usize);
    if w.checked_mul(h) != Some(u.len()) || v.len() != u.len() || halo.saturating_mul(2) >= w.min(h)
    {
        return Err(TilerError::BadRequest(
            "invalid vector planes or padded grid dimensions".into(),
        ));
    }
    let rotates = opts.frame.rotates(source.is_geographic());
    if let Some(style) = opts.glyph {
        return Ok(render_glyphs(
            u,
            v,
            grid,
            halo,
            source,
            rotates,
            &style,
            fmt,
            return_mask,
        ));
    }
    if rotates {
        rotate_to_earth(u, v, grid, source);
    }
    if alg == VectorAlgorithm::WindPng {
        if fmt == OutputFormat::Npy {
            let bytes = if return_mask {
                let mask = mask_plane(
                    u.iter()
                        .zip(v.iter())
                        .map(|(a, b)| a.is_finite() && b.is_finite()),
                );
                encode_npy_f32_planes(&[u, v, &mask], w, h)
            } else {
                encode_npy_f32_planes(&[u, v], w, h)
            };
            return Ok((bytes, "application/x-binary"));
        }
        let (d0, d1) = crate::DEFAULT_WIND_PNG_RANGE;
        let r = |i: usize| {
            rescale
                .get(i)
                .or(rescale.first())
                .copied()
                .unwrap_or((d0, d1))
        };
        let rgba = pack_wind_png_rgba(u, v, r(0).0, r(0).1, r(1).0, r(1).1);
        if fmt == OutputFormat::RawRgba {
            return Ok((rgba.into(), "application/octet-stream"));
        }
        let png =
            crate::encode::encode_rgba_output_colour(w, h, &rgba, OutputFormat::Png, return_mask);
        return Ok((png, "image/png"));
    }

    let (mut dx, mut dy, mut lat) = (vec![f64::NAN; h], vec![f64::NAN; h], vec![0.0; h]);
    for r in 0..h {
        let (x, y) = grid.pixel_center(grid.width / 2, r as u32);
        if let Some(f) = grid.crs.local_frame(x, y) {
            dx[r] = grid.affine.a.hypot(grid.affine.d) * f.meters_per_unit_x;
            dy[r] = grid.affine.b.hypot(grid.affine.e) * f.meters_per_unit_y;
            lat[r] = f.lat_deg.to_radians();
        }
    }
    let full = compute_kinematics(u, v, w, h, &dx, &dy, &lat, alg);
    let (ow, oh) = (w - 2 * halo, h - 2 * halo);
    let mut scalar = Vec::with_capacity(ow * oh);
    for row in full.chunks_exact(w).skip(halo).take(oh) {
        scalar.extend_from_slice(&row[halo..halo + ow]);
    }
    if fmt == OutputFormat::Npy {
        let bytes = if return_mask {
            let mask = mask_plane(scalar.iter().map(|s| s.is_finite()));
            encode_npy_f32_planes(&[&scalar, &mask], ow, oh)
        } else {
            encode_npy_f32_planes(&[&scalar], ow, oh)
        };
        return Ok((bytes, "application/x-binary"));
    }
    let (min, max) = rescale.first().copied().unwrap_or(match alg {
        VectorAlgorithm::ShearStrain => (0.0, 2e-4),
        _ => (-1e-4, 1e-4),
    });
    let paint = Paint::Gray { min, max, colormap };
    let rgba = paint.rgba(
        &Selected {
            bands: 1,
            values: scalar,
        },
        ow * oh,
    );
    let (fmt, ct) = match fmt {
        OutputFormat::RawRgba => return Ok((rgba.into(), "application/octet-stream")),
        OutputFormat::Png => (OutputFormat::Png, "image/png"),
        OutputFormat::Webp { .. } => (fmt, "image/webp"),
        OutputFormat::Avif { .. } => (fmt, "image/avif"),
        OutputFormat::Jxl { .. } => (fmt, "image/jxl"),
        _ => (fmt, "image/jpeg"),
    };
    Ok((
        crate::encode::encode_rgba_output_colour(ow, oh, &rgba, fmt, return_mask),
        ct,
    ))
}

/// Draw glyphs at the nodes of the global pixel lattice. Everything a node's glyph depends on (its
/// global pixel index, its `(U, V)`, and the frames at its own centre) is evaluated exactly at
/// that node, never interpolated from a grid-local lattice, so adjacent tiles draw it identically.
#[allow(clippy::too_many_arguments)]
fn render_glyphs(
    u: &[f32],
    v: &[f32],
    grid: &GeoBox,
    halo: usize,
    source: &CrsModel,
    rotates: bool,
    style: &GlyphStyle,
    fmt: OutputFormat,
    return_mask: bool,
) -> (Bytes, &'static str) {
    let (w, h) = (grid.width as usize, grid.height as usize);
    let af = &grid.affine;
    let origin = (lattice_index(af.c / af.a), lattice_index(af.f / af.e));
    let rgba = crate::render_wind_glyphs(w, h, halo, origin, style, |c, r| {
        let p = r * w + c;
        let (gu, gv) = (u[p], v[p]);
        if !gu.is_finite() || !gv.is_finite() {
            return None;
        }
        let (x, y) = af.forward(c as f64 + 0.5, r as f64 + 0.5);
        let (lon, lat) = grid.crs.to_lonlat_deg_raw(x, y);
        let (east, north) = if rotates {
            let (sx, sy) = source.from_lonlat_deg_raw(lon, lat);
            let gamma = source.local_frame(sx, sy)?.grid_convergence_rad;
            if !gamma.is_finite() {
                return None;
            }
            rotate_uv_grid_to_earth(gu, gv, gamma)
        } else {
            (gu, gv)
        };
        let screen = grid
            .crs
            .local_frame(x, y)
            .map(|f| f.grid_convergence_rad)
            .filter(|g| g.is_finite());
        Some(GlyphVector {
            east,
            north,
            lat_deg: lat,
            screen_convergence_rad: screen.unwrap_or(0.0),
        })
    });
    let (ow, oh) = (w - 2 * halo, h - 2 * halo);
    let (fmt, ct) = match fmt {
        OutputFormat::RawRgba => return (rgba.into(), "application/octet-stream"),
        OutputFormat::Webp { .. } => (fmt, "image/webp"),
        OutputFormat::Avif { .. } => (fmt, "image/avif"),
        OutputFormat::Jxl { .. } => (fmt, "image/jxl"),
        _ => (OutputFormat::Png, "image/png"),
    };
    (
        crate::encode::encode_rgba_output_colour(ow, oh, &rgba, fmt, return_mask),
        ct,
    )
}

/// Global index of a pixel whose left (top) edge sits `edge` pixels from the CRS origin.
///
/// Buffered grids start on half pixels, so `edge` is snapped to the half-pixel lattice and then
/// floored after adding a half: a translation by whole pixels shifts the index by exactly that
/// many, on either side of the origin (`round()` would take -46.5 to -47 but 209.5 to 210).
fn lattice_index(edge: f64) -> i64 {
    ((edge * 2.0).round() as i64 + 1).div_euclid(2)
}

fn mask_plane(valid: impl Iterator<Item = bool>) -> Vec<f32> {
    valid.map(|ok| if ok { 255.0 } else { 0.0 }).collect()
}

/// Rotate source-grid `(u, v)` into earth-relative (East, North) by the source CRS's grid
/// convergence at each render pixel. Convergence is sampled every [`CONVERGENCE_STEP`] pixels as
/// a unit vector `(sin γ, cos γ)`, bilinearly interpolated and renormalised; pixels whose cell has
/// an unresolvable lattice corner evaluate the source frame directly.
fn rotate_to_earth(u: &mut [f32], v: &mut [f32], grid: &GeoBox, source: &CrsModel) {
    let (w, h) = (grid.width as usize, grid.height as usize);
    let (nx, ny) = (
        w.div_ceil(CONVERGENCE_STEP) + 1,
        h.div_ceil(CONVERGENCE_STEP) + 1,
    );
    let convergence_at = |col: f64, row: f64| -> Option<(f64, f64)> {
        let (x, y) = grid.affine.forward(col, row);
        let (lon, lat) = grid.crs.to_lonlat_deg_raw(x, y);
        let (sx, sy) = source.from_lonlat_deg_raw(lon, lat);
        let angle = source.local_frame(sx, sy)?.grid_convergence_rad;
        angle.is_finite().then(|| angle.sin_cos())
    };
    let lattice: Vec<Option<(f64, f64)>> = (0..ny * nx)
        .map(|i| {
            convergence_at(
                (i % nx * CONVERGENCE_STEP) as f64,
                (i / nx * CONVERGENCE_STEP) as f64,
            )
        })
        .collect();
    // Lattice cell and fraction of a pixel centre along one axis.
    let cell = |px: usize, n: usize| {
        let f = (px as f64 + 0.5) / CONVERGENCE_STEP as f64;
        ((f as usize).min(n - 2), f.fract())
    };
    let cols: Vec<(usize, f64)> = (0..w).map(|c| cell(c, nx)).collect();
    for r in 0..h {
        let (j, ty) = cell(r, ny);
        let (top, bottom) = (&lattice[j * nx..][..nx], &lattice[(j + 1) * nx..][..nx]);
        for (c, &(i, tx)) in cols.iter().enumerate() {
            let p = r * w + c;
            let sin_cos = if let (Some(a), Some(b), Some(cc), Some(d)) =
                (top[i], top[i + 1], bottom[i], bottom[i + 1])
            {
                let lerp = |k: fn((f64, f64)) -> f64| {
                    (k(a) * (1.0 - tx) + k(b) * tx) * (1.0 - ty)
                        + (k(cc) * (1.0 - tx) + k(d) * tx) * ty
                };
                unit(lerp(|p| p.0), lerp(|p| p.1))
            } else {
                convergence_at(c as f64 + 0.5, r as f64 + 0.5).unwrap_or((f64::NAN, f64::NAN))
            };
            (u[p], v[p]) = rotate_uv_grid_to_earth_sin_cos(u[p], v[p], sin_cos);
        }
    }
}

/// `(s, c)` scaled to unit length: the `(sin, cos)` of `atan2(s, c)` without the round trip
/// through an angle (`(0, 1)`, like `atan2(0, 0) = 0`, for the zero vector).
#[inline]
fn unit(s: f64, c: f64) -> (f64, f64) {
    let n = (s * s + c * c).sqrt();
    if n > 0.0 { (s / n, c / n) } else { (0.0, 1.0) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Affine2D;

    #[test]
    fn wind_npy_omits_only_the_optional_validity_plane() {
        let affine = Affine2D {
            a: 1.,
            b: 0.,
            c: 0.,
            d: 0.,
            e: -1.,
            f: 1.,
        };
        let grid = GeoBox::new(CrsModel::WGS84, affine, 2, 1).unwrap();
        let opts = VectorFieldOpts::new(
            VectorAlgorithm::WindPng,
            UvFrame::Earth,
            None,
            None,
            None,
            None,
        );
        for masked in [false, true] {
            let (bytes, _) = finish_vector_field(
                &mut [1., 2.],
                &mut [3., f32::NAN],
                &grid,
                0,
                &grid.crs,
                &[],
                ColormapName::Grayscale,
                masked,
                &opts,
                OutputFormat::Npy,
            )
            .unwrap();
            let mut expected = vec![1., 2., 3., f32::NAN];
            if masked {
                expected.extend([255., 0.]);
            }
            let mut npy = cogzilla_kernel::encode_npy_header("<f4", &[expected.len() / 2, 1, 2]);
            npy.extend(expected.into_iter().flat_map(f32::to_le_bytes));
            assert_eq!(bytes, npy);
        }
    }

    #[test]
    fn lattice_index_advances_by_whole_pixels_across_the_origin() {
        for (a, b) in [
            (-46.5, 209.5),
            (-302.5, -46.5),
            (-1.0, 255.0),
            (-0.5, 255.5),
            (-46.500000001, 209.49999999),
        ] {
            assert_eq!(lattice_index(b) - lattice_index(a), 256, "{a} -> {b}");
        }
    }

    #[test]
    fn rotate_to_earth_evaluates_pixels_whose_lattice_corner_is_unresolvable() {
        // The top lattice row sits on the pole, where EPSG:3413 has no defined grid convergence;
        // the pixel centres below it do.
        let source = CrsModel::from_epsg(3413).unwrap();
        let (sx, sy) = source.from_lonlat_deg_raw(0.0, 90.0);
        assert!(
            source
                .local_frame(sx, sy)
                .is_none_or(|f| !f.grid_convergence_rad.is_finite())
        );
        let affine = Affine2D {
            a: 0.5,
            b: 0.0,
            c: 10.0,
            d: 0.0,
            e: -0.5,
            f: 90.0,
        };
        let grid = GeoBox::new(CrsModel::WGS84, affine, 16, 16).unwrap();
        let (mut u, mut v) = (vec![0.0; 256], vec![10.0; 256]);
        rotate_to_earth(&mut u, &mut v, &grid, &source);
        assert!(
            u.iter()
                .zip(&v)
                .all(|(a, b)| a.is_finite() && (a.hypot(*b) - 10.0).abs() < 1e-3)
        );
    }
}
