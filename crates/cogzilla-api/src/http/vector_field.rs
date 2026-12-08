//! Vector-field algorithms on two `(U, V)` planes, shared by `/cog`, `/stac`, and `/zarr` tiles
//! (and `/zarr/bbox`): kinematics (`divergence`, `vorticity`, `shear_strain`), `wind_png`, and
//! the glyph overlays `wind_barbs` and `quiver`. Each route reads `(U, V)` on a padded grid,
//! then [`finish_vector_field`] rotates them to earth, derives, and paints the product.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::style::paint::{Paint, masked_npy_planes};
use cogzilla_tiler::{
    CrsModel, GeoBox, GlyphStyle, GlyphVector, OutputFormat, RenderPlan, Selected, SpeedUnits, TilerError,
    TilerOutputFormat, UvFrame, VectorAlgorithm, compute_kinematics, pack_wind_png_rgba, rotate_uv_grid_to_earth,
};

use crate::engine::TileEngine;
use crate::http::algorithm_params as alg_params;
use crate::http::format::GEOTIFF_CONTENT_TYPE;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::{TileGridPlan, build_tile_geobox};

/// Spacing, in pixels, of the lattice the grid convergence is sampled on and interpolated from.
const CONVERGENCE_STEP: usize = 8;

/// A vector-field algorithm with its resolved `algorithm_params`.
#[derive(Debug, Clone, Copy)]
pub(in crate::http) struct VectorFieldOpts {
    pub(in crate::http) alg: VectorAlgorithm,
    frame: UvFrame,
    glyph: Option<GlyphStyle>,
}

impl VectorFieldOpts {
    /// Resolve `alg`'s options from `algorithm_params` (already validated against its table) and
    /// `uv_frame=`; a `uv_frame` algorithm parameter overrides the query parameter.
    pub(in crate::http) fn new(alg: VectorAlgorithm, pq: &ParsedQuery) -> Result<Self, TilerError> {
        let empty = serde_json::Map::new();
        let params = pq.algorithm_params.as_ref().unwrap_or(&empty);
        let frame = match alg_params::string(params, "uv_frame") {
            Some(s) => s.parse().map_err(TilerError::BadRequest)?,
            None => pq.uv_frame,
        };
        let glyph = alg
            .glyph()
            .map(|kind| -> Result<GlyphStyle, TilerError> {
                let mut style = GlyphStyle::new(kind);
                if let Some(u) = alg_params::string(params, "units") {
                    style.units = u.parse::<SpeedUnits>().map_err(TilerError::BadRequest)?;
                }
                let (lo, hi) = cogzilla_tiler::GLYPH_SPACING_RANGE;
                if let Some(s) = alg_params::number(params, "spacing") {
                    style.spacing = (s as u32).clamp(lo, hi);
                }
                if let Some(w) = alg_params::number(params, "line_width") {
                    style.line_width = (w as f32).clamp(0.5, 6.0);
                }
                if let Some(s) = alg_params::number(params, "scale").filter(|s| *s > 0.0) {
                    style.scale = s as f32;
                }
                Ok(style)
            })
            .transpose()?;
        Ok(Self { alg, frame, glyph })
    }

    /// Pixels read past each side of the output: one for stencils, the glyph reach for overlays.
    pub(in crate::http) fn halo(&self) -> usize {
        match self.glyph {
            Some(style) => style.halo_px(),
            None => usize::from(self.alg.needs_halo()),
        }
    }
}

/// Whether `fmt` / `ct` is an output a vector-field algorithm can produce.
pub(in crate::http) fn check_output(alg: VectorAlgorithm, fmt: OutputFormat, ct: &str) -> Result<(), TilerError> {
    // GeoTIFF shares the raw-RGBA/NPY formats internally; reject it before they would match.
    let ok = ct != GEOTIFF_CONTENT_TYPE
        && match fmt {
            OutputFormat::Png | OutputFormat::RawRgba => true,
            OutputFormat::Npy => alg.glyph().is_none(),
            OutputFormat::Webp { .. }
            | OutputFormat::Avif { .. }
            | OutputFormat::Jxl { .. } => alg != VectorAlgorithm::WindPng,
            OutputFormat::Jpeg { .. } => alg.is_kinematic(),
            _ => false,
        };
    if ok {
        Ok(())
    } else if alg == VectorAlgorithm::WindPng {
        Err(TilerError::BadRequest("algorithm 'wind_png' requires .png or .npy output".into()))
    } else if alg.glyph().is_some() {
        Err(TilerError::BadRequest(format!("algorithm '{alg}' draws transparent RGBA: request .png or .webp")))
    } else {
        Err(TilerError::BadRequest(format!("algorithm '{alg}' requires .png, .webp, .jpg, or .npy output")))
    }
}

/// Render one vector-field tile from COGs (`/cog` and `/stac` tiles): the tile grid is padded by
/// `buffer` plus the algorithm's halo, `read` renders `plan` (the two `(U, V)` bands, through the
/// route's own band mapping) over it, and the halo is cropped away. `cogs` are the sources the
/// components come from, whose frames must agree when `uv_frame` rotates them.
#[allow(clippy::too_many_arguments)]
pub(in crate::http) async fn render_cog_vector_tile<F, Fut>(
    engine: &TileEngine, cogs: &[Arc<cogzilla_tiler::OpenedCog>], tms_def: &'static cogzilla_tiler::TmsDef,
    tile: (&str, u8, u32, u32, u32), buffer: f32, mut plan: RenderPlan, pq: &ParsedQuery, alg: VectorAlgorithm,
    fmt: OutputFormat, read: F,
) -> Result<(Bytes, &'static str), TilerError>
where
    F: FnOnce(GeoBox, RenderPlan) -> Fut,
    Fut: std::future::Future<Output = Result<Bytes, TilerError>>,
{
    let (tms, z, x, y, tile_size) = tile;
    let opts = VectorFieldOpts::new(alg, pq)?;
    let halo = opts.halo();
    let TileGridPlan { geobox, buffer_px, .. } = build_tile_geobox(tms_def, tms, z, x, y, tile_size, buffer + halo as f32)?;
    let grid = if buffer_px > 0 { geobox.pad_pixels(buffer_px)? } else { geobox.clone() };
    plan.buffer_px = buffer_px;
    plan.format = TilerOutputFormat::Raster(OutputFormat::Npy);
    plan.return_mask = true;
    plan.custom_colormap = None;
    let (w, h) = (grid.width as usize, grid.height as usize);
    let mut sources = Vec::with_capacity(cogs.len());
    for cog in cogs {
        sources.push(super::geo::dataset_native_crs_and_bounds_with_ortho(engine, cog, &plan.ortho)?.0);
    }
    let source = sources[0].clone();
    // Each component is rotated by one frame: grid-relative components from differently
    // projected sources have no common basis.
    if opts.frame.rotates(source.is_geographic()) && sources.iter().any(|s| *s != source) {
        return Err(TilerError::BadRequest(format!(
            "uv_frame={} rotates grid-relative (U, V) by their source grid's convergence, but the components come from sources in different CRSes; pass uv_frame=earth if they are earth-relative",
            opts.frame
        )));
    }
    let npy = read(geobox, plan).await?;
    let mut uv = masked_npy_planes(&npy, w * h)?;
    let (u, v) = uv.split_at_mut(w * h);
    finish_vector_field(u, v, &grid, halo, &source, pq, &opts, fmt)
}

/// Derive and encode `opts`' product from the `(U, V)` planes of the padded `grid` (`halo` pixels
/// past the output on each side), whose components are in `source`'s frame per `uv_frame`.
#[allow(clippy::too_many_arguments)]
pub(in crate::http) fn finish_vector_field(
    u: &mut [f32], v: &mut [f32], grid: &GeoBox, halo: usize, source: &CrsModel, pq: &ParsedQuery,
    opts: &VectorFieldOpts, fmt: OutputFormat,
) -> Result<(Bytes, &'static str), TilerError> {
    let alg = opts.alg;
    // Kinematics difference along grid rows/columns as east/north; only these grids are aligned so.
    if alg.is_kinematic()
        && !matches!(grid.crs.unshifted(), CrsModel::Epsg3857 | CrsModel::WorldMercator | CrsModel::Geographic)
    {
        return Err(TilerError::BadRequest(
            "vector-field kinematics require an east/north-aligned grid (WebMercatorQuad, WorldCRS84Quad, WorldMercatorWGS84Quad, or EPSG:4326 / EPSG:3857)".into(),
        ));
    }
    let (w, h) = (grid.width as usize, grid.height as usize);
    let rotates = opts.frame.rotates(source.is_geographic());
    if let Some(style) = opts.glyph {
        return Ok(render_glyphs(u, v, grid, halo, source, rotates, &style, fmt, pq.return_mask));
    }
    if rotates {
        rotate_to_earth(u, v, grid, source);
    }
    let rescale = cogzilla_tiler::style::resolve::numeric_rescales(&pq.rescale)?;
    if alg == VectorAlgorithm::WindPng {
        if fmt == OutputFormat::Npy {
            let mask = mask_plane(u.iter().zip(v.iter()).map(|(a, b)| a.is_finite() && b.is_finite()));
            return Ok((cogzilla_tiler::encode::encode_npy_f32_planes(&[u, v, &mask], w, h), "application/x-binary"));
        }
        let (d0, d1) = cogzilla_tiler::DEFAULT_WIND_PNG_RANGE;
        let r = |i: usize| rescale.get(i).or(rescale.first()).copied().unwrap_or((d0, d1));
        let rgba = pack_wind_png_rgba(u, v, r(0).0, r(0).1, r(1).0, r(1).1);
        let png = cogzilla_tiler::encode::encode_rgba_output_colour(w, h, &rgba, OutputFormat::Png, true);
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
    let scalar: Vec<f32> = full.chunks_exact(w).skip(halo).take(oh).flat_map(|row| &row[halo..halo + ow]).copied().collect();
    if fmt == OutputFormat::Npy {
        let mask = mask_plane(scalar.iter().map(|s| s.is_finite()));
        return Ok((cogzilla_tiler::encode::encode_npy_f32_planes(&[&scalar, &mask], ow, oh), "application/x-binary"));
    }
    let (min, max) = rescale.first().copied().unwrap_or(match alg {
        VectorAlgorithm::ShearStrain => (0.0, 2e-4),
        _ => (-1e-4, 1e-4),
    });
    let paint = Paint::Gray { min, max, colormap: pq.colormap };
    let rgba = paint.rgba(&Selected { bands: 1, values: scalar }, ow * oh);
    let (fmt, ct) = match fmt {
        OutputFormat::RawRgba | OutputFormat::Png => (OutputFormat::Png, "image/png"),
        OutputFormat::Webp { .. } => (fmt, "image/webp"),
        OutputFormat::Avif { .. } => (fmt, "image/avif"),
        OutputFormat::Jxl { .. } => (fmt, "image/jxl"),
        _ => (fmt, "image/jpeg"),
    };
    Ok((cogzilla_tiler::encode::encode_rgba_output_colour(ow, oh, &rgba, fmt, pq.return_mask), ct))
}

/// Draw glyphs at the nodes of the global pixel lattice. Everything a node's glyph depends on (its
/// global pixel index, its `(U, V)`, and the frames at its own centre) is evaluated exactly at
/// that node, never interpolated from a grid-local lattice, so adjacent tiles draw it identically.
#[allow(clippy::too_many_arguments)]
fn render_glyphs(
    u: &[f32], v: &[f32], grid: &GeoBox, halo: usize, source: &CrsModel, rotates: bool, style: &GlyphStyle,
    fmt: OutputFormat, return_mask: bool,
) -> (Bytes, &'static str) {
    let (w, h) = (grid.width as usize, grid.height as usize);
    let af = &grid.affine;
    let origin = (lattice_index(af.c / af.a), lattice_index(af.f / af.e));
    let rgba = cogzilla_tiler::render_wind_glyphs(w, h, halo, origin, style, |c, r| {
        let p = r * w + c;
        let (gu, gv) = (u[p], v[p]);
        if !gu.is_finite() || !gv.is_finite() {
            return None;
        }
        let (x, y) = af.forward(c as f64 + 0.5, r as f64 + 0.5);
        let (lon, lat) = grid.crs.to_lonlat_deg(x, y);
        let (east, north) = if rotates {
            let (sx, sy) = source.from_lonlat_deg(lon, lat);
            let gamma = source.local_frame(sx, sy)?.grid_convergence_rad;
            if !gamma.is_finite() {
                return None;
            }
            rotate_uv_grid_to_earth(gu, gv, gamma)
        } else {
            (gu, gv)
        };
        let screen = grid.crs.local_frame(x, y).map(|f| f.grid_convergence_rad).filter(|g| g.is_finite());
        Some(GlyphVector { east, north, lat_deg: lat, screen_convergence_rad: screen.unwrap_or(0.0) })
    });
    let (ow, oh) = (w - 2 * halo, h - 2 * halo);
    let (fmt, ct) = match fmt {
        OutputFormat::Webp { .. } => (fmt, "image/webp"),
        OutputFormat::Avif { .. } => (fmt, "image/avif"),
        OutputFormat::Jxl { .. } => (fmt, "image/jxl"),
        _ => (OutputFormat::Png, "image/png"),
    };
    (cogzilla_tiler::encode::encode_rgba_output_colour(ow, oh, &rgba, fmt, return_mask), ct)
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
/// convergence at each render pixel. Convergence is sampled every [`CONVERGENCE_STEP`] pixels and
/// bilinearly interpolated as a unit vector; pixels whose cell has an unresolvable lattice corner
/// evaluate the source frame directly.
fn rotate_to_earth(u: &mut [f32], v: &mut [f32], grid: &GeoBox, source: &CrsModel) {
    let (w, h) = (grid.width as usize, grid.height as usize);
    let (nx, ny) = (w.div_ceil(CONVERGENCE_STEP) + 1, h.div_ceil(CONVERGENCE_STEP) + 1);
    let convergence_at = |col: f64, row: f64| -> Option<(f64, f64)> {
        let (x, y) = grid.affine.forward(col, row);
        let (lon, lat) = grid.crs.to_lonlat_deg(x, y);
        let (sx, sy) = source.from_lonlat_deg(lon, lat);
        let angle = source.local_frame(sx, sy)?.grid_convergence_rad;
        angle.is_finite().then(|| angle.sin_cos())
    };
    let lattice: Vec<Option<(f64, f64)>> = (0..ny * nx)
        .map(|i| convergence_at((i % nx * CONVERGENCE_STEP) as f64, (i / nx * CONVERGENCE_STEP) as f64))
        .collect();
    for r in 0..h {
        let fy = (r as f64 + 0.5) / CONVERGENCE_STEP as f64;
        let (j, ty) = ((fy as usize).min(ny - 2), fy.fract());
        for c in 0..w {
            let fx = (c as f64 + 0.5) / CONVERGENCE_STEP as f64;
            let (i, tx) = ((fx as usize).min(nx - 2), fx.fract());
            let corners = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(dj, di)| lattice[(j + dj) * nx + i + di]);
            let p = r * w + c;
            let angle = if let [Some(a), Some(b), Some(cc), Some(d)] = corners {
                let lerp = |k: fn((f64, f64)) -> f64| {
                    (k(a) * (1.0 - tx) + k(b) * tx) * (1.0 - ty) + (k(cc) * (1.0 - tx) + k(d) * tx) * ty
                };
                lerp(|p| p.0).atan2(lerp(|p| p.1))
            } else if let Some((s, co)) = convergence_at(c as f64 + 0.5, r as f64 + 0.5) {
                s.atan2(co)
            } else {
                f64::NAN
            };
            (u[p], v[p]) = rotate_uv_grid_to_earth(u[p], v[p], angle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_tiler::Affine2D;

    #[test]
    fn lattice_index_advances_by_whole_pixels_across_the_origin() {
        for (a, b) in [(-46.5, 209.5), (-302.5, -46.5), (-1.0, 255.0), (-0.5, 255.5), (-46.500000001, 209.49999999)] {
            assert_eq!(lattice_index(b) - lattice_index(a), 256, "{a} -> {b}");
        }
    }

    #[test]
    fn rotate_to_earth_evaluates_pixels_whose_lattice_corner_is_unresolvable() {
        // The top lattice row sits on the pole, where EPSG:3413 has no defined grid convergence;
        // the pixel centres below it do.
        let source = CrsModel::from_epsg(3413).unwrap();
        let (sx, sy) = source.from_lonlat_deg(0.0, 90.0);
        assert!(source.local_frame(sx, sy).is_none_or(|f| !f.grid_convergence_rad.is_finite()));
        let affine = Affine2D { a: 0.5, b: 0.0, c: 10.0, d: 0.0, e: -0.5, f: 90.0 };
        let grid = GeoBox::new(CrsModel::Geographic, affine, 16, 16).unwrap();
        let (mut u, mut v) = (vec![0.0; 256], vec![10.0; 256]);
        rotate_to_earth(&mut u, &mut v, &grid, &source);
        assert!(u.iter().zip(&v).all(|(a, b)| a.is_finite() && (a.hypot(*b) - 10.0).abs() < 1e-3));
    }
}
