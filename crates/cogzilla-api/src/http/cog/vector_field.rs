//! `/cog/tiles` vector-field algorithms (`divergence`, `vorticity`, `shear_strain`, `wind_png`):
//! read `(U, V)` as a masked `.npy`, rotate to earth (East, North), then derive and paint the product.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::style::paint::{Paint, masked_npy_planes};
use cogzilla_tiler::{
    CrsModel, GeoBox, OutputFormat, RenderPlan, Selected, TilerError, TilerOutputFormat, VectorAlgorithm,
    compute_kinematics, pack_wind_png_rgba, rotate_uv_grid_to_earth,
};

use super::{dataset_native_crs_and_bounds_with_ortho, render_cogs_with_plan};
use crate::engine::TileEngine;
use crate::http::query::ParsedQuery;

/// Spacing, in pixels, of the lattice the grid convergence is sampled on and interpolated from.
const CONVERGENCE_STEP: usize = 8;

/// Whether `fmt` / `ct` is an output a vector-field algorithm can produce.
pub(super) fn check_output(alg: VectorAlgorithm, fmt: OutputFormat, ct: &str) -> Result<(), TilerError> {
    // GeoTIFF shares the raw-RGBA/NPY formats internally; reject it before they would match.
    let ok = ct != super::GEOTIFF_CONTENT_TYPE
        && match fmt {
            OutputFormat::Npy | OutputFormat::Png | OutputFormat::RawRgba => true,
            OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } => alg != VectorAlgorithm::WindPng,
            _ => false,
        };
    if ok {
        Ok(())
    } else if alg == VectorAlgorithm::WindPng {
        Err(TilerError::BadRequest("algorithm 'wind_png' requires .png or .npy output".into()))
    } else {
        Err(TilerError::BadRequest(format!("algorithm '{alg}' requires .png, .webp, .jpg, or .npy output")))
    }
}

/// Render one vector-field tile. `grid` is the padded render grid (with a one-pixel halo for
/// stencil algorithms), `halo` that halo in pixels, and `plan` reads the two `(U, V)` bands.
#[allow(clippy::too_many_arguments)]
pub(super) async fn render_vector_field_tile(
    engine: &TileEngine, cogs: &[Arc<cogzilla_tiler::OpenedCog>], geobox: &GeoBox, grid: &GeoBox, halo: usize,
    mut plan: RenderPlan, pq: &ParsedQuery, alg: VectorAlgorithm, fmt: OutputFormat,
) -> Result<(Bytes, &'static str), TilerError> {
    // Kinematics difference along tile rows/columns as east/north; only these TMSs are aligned so.
    if alg != VectorAlgorithm::WindPng
        && !matches!(grid.crs.unshifted(), CrsModel::Epsg3857 | CrsModel::WorldMercator | CrsModel::Geographic)
    {
        return Err(TilerError::BadRequest(
            "vector-field kinematics require an east/north-aligned TileMatrixSet (WebMercatorQuad, WorldCRS84Quad, or WorldMercatorWGS84Quad)".into(),
        ));
    }
    plan.format = TilerOutputFormat::Raster(OutputFormat::Npy);
    plan.return_mask = true;
    plan.custom_colormap = None;
    let (w, h) = (grid.width as usize, grid.height as usize);
    let npy = render_cogs_with_plan(engine, cogs, geobox, &plan).await?;
    let mut uv = masked_npy_planes(&npy, w * h)?;
    let (u, v) = uv.split_at_mut(w * h);
    let source = dataset_native_crs_and_bounds_with_ortho(engine, &cogs[0], &plan.ortho)?.0;
    if pq.uv_frame.rotates(source.is_geographic()) {
        rotate_to_earth(u, v, grid, &source);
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
        _ => (fmt, "image/jpeg"),
    };
    Ok((cogzilla_tiler::encode::encode_rgba_output_colour(ow, oh, &rgba, fmt, pq.return_mask), ct))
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
