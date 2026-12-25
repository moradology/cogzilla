//! TMS zoom-level estimation (`CrsModel` / `RpcModel` extension traits) on top of `pure-proj`.

use crate::edge_bounds::{EdgeBoundsAcc, walk_edge_bounds};
use cogzilla_raster::Affine2D;
use pure_proj::CrsModel;
use pure_proj::sensor::RpcModel;
use pure_proj::tiles::{ORIGIN_SHIFT, lonlat_deg_to_mercator};

pub(crate) const CELL0_MERC: f64 = 156_543.033_928_040_97;
pub(crate) const MAX_Z_MERC: u8 = 24;
pub(crate) const CELL0_CRS84: f64 = 180.0 / 256.0;
pub(crate) const MAX_Z_CRS84: u8 = 23;

/// Compute `(res, warp_w, warp_h)` from an edge-walk accumulator and diagonal corners `(ul, lr)`.
/// Returns `None` if edge sampling failed, crossed a seam, or produced a degenerate diagonal.
#[inline]
pub(crate) fn warped_diagonal_res(
    acc: &EdgeBoundsAcc,
    ul: Option<(f64, f64)>,
    lr: Option<(f64, f64)>,
    wf: f64,
    hf: f64,
    min_diag: f64,
) -> Option<(f64, f64, f64)> {
    if !acc.all_ok || acc.crosses_seam {
        return None;
    }
    let ((ux, uy), (lx, ly)) = (ul?, lr?);
    let diag = (lx - ux).hypot(ly - uy);
    if diag <= min_diag {
        return None;
    }
    let res = diag / wf.hypot(hf);
    let ww = ((acc.max_x - acc.min_x) / res + 0.5).floor().max(1.0);
    let wh = ((acc.max_y - acc.min_y) / res + 0.5).floor().max(1.0);
    Some((res, ww, wh))
}

/// `(res, width, height)` of the grid GDAL would warp a `width` x `height` raster to, where
/// `project` maps source pixel corners into the destination CRS. `None` if edge sampling failed,
/// jumped by more than `half_world`, or produced a degenerate diagonal.
pub fn suggested_warp_grid(
    width: f64,
    height: f64,
    half_world: f64,
    project: &dyn Fn(f64, f64) -> Option<(f64, f64)>,
) -> Option<(f64, f64, f64)> {
    let acc = walk_edge_bounds(width, height, 20, half_world, project);
    let (ul, lr) = (project(0.0, 0.0), project(width, height));
    warped_diagonal_res(&acc, ul, lr, width, height, 1e-8)
}

/// Compute `(minzoom, maxzoom)` from a target resolution and warped dimensions.
#[inline]
pub(crate) fn zoom_range_from_res(
    res: f64,
    warp_w: f64,
    warp_h: f64,
    cell0: f64,
    max_z: u8,
) -> (u8, u8) {
    let ov_level = max_overview_level(warp_w, warp_h, 256.0);
    let maxzoom = zoom_for_res(res, cell0, max_z);
    let minzoom = zoom_for_res(res * f64::from(1u32 << ov_level), cell0, max_z).min(maxzoom);
    (minzoom, maxzoom)
}

/// Maximum virtual overview level whose smallest dimension stays above `minsize` pixels,
/// matching `rio_tiler.io.base.get_maximum_overview_level`.
#[inline]
pub fn max_overview_level(width: f64, height: f64, minsize: f64) -> u32 {
    let mut level = 0u32;
    while level < 30 && (width.min(height) / f64::from(1u32 << level)).floor() > minsize {
        level += 1;
    }
    level
}

/// Closest TMS zoom level for a target pixel resolution `res` in TMS units, matching
/// GDAL's COG driver and `morecantile.TileMatrixSet.zoom_for_res(..., zoom_level_strategy="auto")`.
#[inline]
pub(crate) fn zoom_for_res(res: f64, cell0: f64, max_z: u8) -> u8 {
    if !res.is_finite() || res <= 0.0 {
        return max_z;
    }
    let cell = |z: u8| cell0 / (1u64 << z) as f64;
    let mut zoom = 0u8;
    for z in 0..=max_z {
        zoom = z;
        let cz = cell(z);
        if res > cz || (res - cz).abs() / cz <= 1e-8 {
            break;
        }
    }
    let cz = cell(zoom);
    if zoom > 0 && (res - cz).abs() / cz > 1e-8 && (cell(zoom - 1) / res) < (res / cz) {
        zoom -= 1;
    }
    zoom
}

/// TiTiler-compatible TMS zoom-range estimation for [`CrsModel`].
pub trait CrsZoomExt {
    /// Estimate TiTiler-compatible `(minzoom, maxzoom)` in `WebMercatorQuad` for a raster,
    /// matching `rio-tiler`'s `SpatialMixin` (`GDALSuggestedWarpOutput2` diagonal resolution,
    /// `get_maximum_overview_level(..., minsize=256)`, and `morecantile.zoom_for_res("auto")`).
    /// A zero width or height is treated as one pixel. `overview_factor` is retained
    /// for compatibility and ignored. Overview levels follow the warped dimensions.
    fn web_mercator_zoom_range(
        &self,
        pixel_to_crs: &Affine2D,
        width: u32,
        height: u32,
        overview_factor: f64,
    ) -> (u8, u8);

    /// Estimate TiTiler-compatible `(minzoom, maxzoom)` for OGC `WorldCRS84Quad`
    /// (`cellSize(z=0) = 180° / 256 = 0.703125°`, `maxzoom = 23`), matching `rio-tiler`
    /// and `morecantile.zoom_for_res("auto")` while guarding polar `1/cos(lat)` singularities.
    /// A zero width or height is treated as one pixel. `overview_factor` is retained
    /// for compatibility and ignored. Overview levels follow the warped dimensions.
    fn world_crs84_zoom_range(
        &self,
        pixel_to_crs: &Affine2D,
        width: u32,
        height: u32,
        overview_factor: f64,
    ) -> (u8, u8);
}

impl CrsZoomExt for CrsModel {
    fn web_mercator_zoom_range(
        &self,
        pixel_to_crs: &Affine2D,
        width: u32,
        height: u32,
        _overview_factor: f64,
    ) -> (u8, u8) {
        tms_zoom_range(self, pixel_to_crs, width, height, ZoomTms::WebMercator)
    }

    fn world_crs84_zoom_range(
        &self,
        pixel_to_crs: &Affine2D,
        width: u32,
        height: u32,
        _overview_factor: f64,
    ) -> (u8, u8) {
        tms_zoom_range(self, pixel_to_crs, width, height, ZoomTms::WorldCrs84)
    }
}

fn tms_zoom_range(
    crs: &CrsModel,
    pixel_to_crs: &Affine2D,
    width: u32,
    height: u32,
    tms: ZoomTms,
) -> (u8, u8) {
    let wf = (width.max(1)) as f64;
    let hf = (height.max(1)) as f64;
    let (cell0, max_z, half_world, native_min_res, warped_min_res, is_native) = match tms {
        ZoomTms::WebMercator => (
            CELL0_MERC,
            MAX_Z_MERC,
            ORIGIN_SHIFT,
            1e-6,
            1e-3,
            *crs == CrsModel::WEB_MERCATOR,
        ),
        ZoomTms::WorldCrs84 => (
            CELL0_CRS84,
            MAX_Z_CRS84,
            180.0,
            1e-8,
            1e-8,
            crs.is_wgs84_degrees(),
        ),
    };

    let (res, warp_w, warp_h) = if is_native {
        let dx = pixel_to_crs.a.hypot(pixel_to_crs.d);
        let dy = pixel_to_crs.b.hypot(pixel_to_crs.e);
        (dx.max(dy).max(native_min_res), wf, hf)
    } else {
        let project = |col: f64, row: f64| -> Option<(f64, f64)> {
            let (sx, sy) = pixel_to_crs.forward(col, row);
            let (lon, lat) = crs.to_lonlat_deg_raw(sx, sy);
            if !lon.is_finite() || !lat.is_finite() {
                return None;
            }
            let (tx, ty) = match tms {
                ZoomTms::WebMercator => lonlat_deg_to_mercator(lon, lat),
                ZoomTms::WorldCrs84 => (lon, lat),
            };
            (tx.is_finite() && ty.is_finite()).then_some((tx, ty))
        };

        let mut acc = walk_edge_bounds(wf, hf, 20, half_world, project);
        let ul = project(0.0, 0.0);
        let lr = project(wf, hf);

        // Near poles (>80°) in WorldCRS84, fall back to cos(lat)-scaled local Jacobian
        // to avoid the 1/cos(lat) longitude blow-up.
        let lat_ok = tms != ZoomTms::WorldCrs84
            || (acc.is_valid() && acc.min_y.abs().max(acc.max_y.abs()) < 80.0);

        if lat_ok && let Some(diag) = warped_diagonal_res(&acc, ul, lr, wf, hf, warped_min_res) {
            diag
        } else {
            // For WebMercator, check if a pole lies inside the raster (e.g. Antarctic
            // EPSG:3031 or Arctic UPS) and match GDAL's warped-extent diagonal resolution.
            let mut pole_res = None;
            if tms == ZoomTms::WebMercator {
                let crate::Poles { north, south } =
                    crs.poles_inside_raster(pixel_to_crs, wf, hf, false);
                if north || south {
                    acc.min_x = -ORIGIN_SHIFT;
                    acc.max_x = ORIGIN_SHIFT;
                    if north {
                        acc.max_y = ORIGIN_SHIFT;
                    }
                    if south {
                        acc.min_y = -ORIGIN_SHIFT;
                    }
                    if acc.is_valid() {
                        let span_x = (acc.max_x - acc.min_x).max(1.0);
                        let span_y = (acc.max_y - acc.min_y).max(1.0);
                        let res = span_x.hypot(span_y) / wf.hypot(hf);
                        let ww = (span_x / res + 0.5).floor().max(1.0);
                        let wh = (span_y / res + 0.5).floor().max(1.0);
                        pole_res = Some((res, ww, wh));
                    }
                }
            }

            if let Some(pr) = pole_res {
                pr
            } else {
                // Safe fallback for antimeridian-crossing / polar CRS84 / partially
                // out-of-domain rasters: local 1-pixel Jacobian at the raster center.
                let cx = wf * 0.5;
                let cy = hf * 0.5;
                let step_px = (wf.min(hf) * 0.01).clamp(1.0, 64.0);
                let px_res = if let (Some((x0, y0)), Some((xx, yx)), Some((xy, yy))) = (
                    project(cx, cy),
                    project(cx + step_px, cy),
                    project(cx, cy + step_px),
                ) {
                    let wrap_dx = |d: f64| -> f64 {
                        if d > half_world {
                            d - 2.0 * half_world
                        } else if d < -half_world {
                            d + 2.0 * half_world
                        } else {
                            d
                        }
                    };
                    let x_scale = match tms {
                        ZoomTms::WebMercator => 1.0,
                        ZoomTms::WorldCrs84 => y0.to_radians().cos().abs(),
                    };
                    let dx = (wrap_dx(xx - x0) * x_scale).hypot(yx - y0) / step_px;
                    let dy = (wrap_dx(xy - x0) * x_scale).hypot(yy - y0) / step_px;
                    let local = dx.max(dy);
                    if local.is_finite() && local > warped_min_res {
                        local
                    } else {
                        bounds_fallback_res(
                            crs,
                            BoundsFallbackParams {
                                pixel_to_crs,
                                width,
                                height,
                                wf,
                                hf,
                                tms,
                                x_scale,
                            },
                        )
                    }
                } else {
                    bounds_fallback_res(
                        crs,
                        BoundsFallbackParams {
                            pixel_to_crs,
                            width,
                            height,
                            wf,
                            hf,
                            tms,
                            x_scale: 1.0,
                        },
                    )
                };
                (px_res, wf, hf)
            }
        }
    };

    zoom_range_from_res(res, warp_w, warp_h, cell0, max_z)
}

fn bounds_fallback_res(crs: &CrsModel, p: BoundsFallbackParams<'_>) -> f64 {
    let [w, s, e, n] = crs
        .wgs84_bounds_affine(p.pixel_to_crs, p.width, p.height)
        .to_unwrapped_bounds()
        .to_array();
    let (span_x, span_y, floor) = match p.tms {
        ZoomTms::WebMercator => {
            let (a0, b0) = lonlat_deg_to_mercator(w, s);
            let (a1, b1) = lonlat_deg_to_mercator(e, n);
            ((a1 - a0).abs(), (b1 - b0).abs(), 1.0)
        }
        ZoomTms::WorldCrs84 => ((e - w).abs() * p.x_scale, (n - s).abs(), 1e-6),
    };
    span_x.max(span_y).max(floor) / p.wf.max(p.hf)
}

#[derive(Debug, Clone, Copy)]
struct BoundsFallbackParams<'a> {
    pixel_to_crs: &'a Affine2D,
    width: u32,
    height: u32,
    wf: f64,
    hf: f64,
    tms: ZoomTms,
    x_scale: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ZoomTms {
    WebMercator,
    WorldCrs84,
}

/// Angular sampling intervals along the two geographic axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LonDegreesPerPixel(pub f64);
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatDegreesPerPixel(pub f64);

/// Local Web Mercator sampling intervals in metres per pixel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MercatorResolution {
    pub x: f64,
    pub y: f64,
}

impl MercatorResolution {
    pub fn from_degrees(
        lon: LonDegreesPerPixel,
        lat: LatDegreesPerPixel,
        latitude_deg: f64,
    ) -> Self {
        let equatorial = ORIGIN_SHIFT / 180.0;
        let cos_lat = latitude_deg.to_radians().cos().max(0.05);
        Self {
            x: lon.0.abs() * equatorial,
            y: lat.0.abs() * (equatorial / cos_lat),
        }
    }
}

/// TiTiler-compatible TMS zoom-range estimation for [`RpcModel`].
/// A zero width or height is treated as one pixel in both estimates.
pub trait RpcZoomExt {
    /// Estimate TiTiler-compatible `(minzoom, maxzoom)` in `WebMercatorQuad` for this RPC dataset.
    fn web_mercator_zoom_range(&self, width: u32, height: u32, height_m: f64) -> (u8, u8);
    /// Estimate TiTiler-compatible `(minzoom, maxzoom)` in `WorldCRS84Quad` for this RPC dataset.
    fn world_crs84_zoom_range(&self, width: u32, height: u32, height_m: f64) -> (u8, u8);
}

impl RpcZoomExt for RpcModel {
    /// Estimate TiTiler-compatible `(minzoom, maxzoom)` in `WebMercatorQuad` for this RPC dataset.
    fn web_mercator_zoom_range(&self, width: u32, height: u32, height_m: f64) -> (u8, u8) {
        let footprint = || {
            self.wgs84_bounds(width, height, height_m)
                .to_unwrapped_bounds()
                .to_array()
        };
        web_mercator_zooms(
            self,
            width,
            height,
            height_m,
            &footprint,
            None,
            &|col, row| {
                let (s, l) = self.corner_to_rpc_samp_line(col, row);
                Some(self.inverse_pixel_h(s, l, height_m))
            },
        )
    }

    /// Estimate TiTiler-compatible `(minzoom, maxzoom)` in `WorldCRS84Quad` for this RPC dataset.
    fn world_crs84_zoom_range(&self, width: u32, height: u32, height_m: f64) -> (u8, u8) {
        let bounds = self
            .wgs84_bounds(width, height, height_m)
            .to_unwrapped_bounds()
            .to_array();
        world_crs84_zooms(self, width, height, height_m, bounds, [1.0, 1.0])
    }
}

/// [`RpcZoomExt::web_mercator_zoom_range`] with a caller-supplied image-to-ground mapping
/// `(col, row) -> (lon, lat)`, e.g. one that follows a DEM. `height_m` is representative, and
/// `footprint` gives the unwrapped WGS84 bounds of the whole image on the ground, which can
/// reach beyond the mapped edges where terrain peaks inside.
pub fn rpc_web_mercator_zoom_range_with(
    model: &RpcModel,
    width: u32,
    height: u32,
    height_m: f64,
    footprint: &dyn Fn() -> [f64; 4],
    inverse: &dyn Fn(f64, f64) -> Option<(f64, f64)>,
) -> (u8, u8) {
    let extent = Some(footprint());
    web_mercator_zooms(model, width, height, height_m, footprint, extent, inverse)
}

/// `extent` widens the warped grid beyond the mapped edges.
fn web_mercator_zooms(
    model: &RpcModel,
    width: u32,
    height: u32,
    height_m: f64,
    footprint: &dyn Fn() -> [f64; 4],
    extent: Option<[f64; 4]>,
    inverse: &dyn Fn(f64, f64) -> Option<(f64, f64)>,
) -> (u8, u8) {
    let wf = (width.max(1)) as f64;
    let hf = (height.max(1)) as f64;

    let to_merc = |col_c: f64, row_c: f64| -> Option<(f64, f64)> {
        let (lon, lat) = inverse(col_c, row_c)?;
        if !lon.is_finite() || !lat.is_finite() {
            return None;
        }
        let (mx, my) = lonlat_deg_to_mercator(lon, lat);
        (mx.is_finite() && my.is_finite()).then_some((mx, my))
    };

    let mut acc = walk_edge_bounds(wf, hf, 16, ORIGIN_SHIFT, to_merc);
    // Across the seam the edge walk has already given up on a planar extent.
    if let Some([w, s, e, n]) = extent
        && w >= -180.0
        && e <= 180.0
    {
        for (lon, lat) in [(w, s), (e, n)] {
            let (x, y) = lonlat_deg_to_mercator(lon, lat);
            if x.is_finite() && y.is_finite() {
                acc.push_point(Some((x, y)));
            }
        }
    }
    let (res, warp_w, warp_h) =
        warped_diagonal_res(&acc, to_merc(0.0, 0.0), to_merc(wf, hf), wf, hf, 1e-3).unwrap_or_else(
            || {
                let (rx_deg, ry_deg) = model.deg_per_px_at_height(height_m).unwrap_or_else(|| {
                    let [w, s, e, n] = footprint();
                    ((e - w) / wf, (n - s) / hf)
                });
                let MercatorResolution { x, y } = MercatorResolution::from_degrees(
                    LonDegreesPerPixel(rx_deg),
                    LatDegreesPerPixel(ry_deg),
                    model.coeffs().lat_off,
                );
                let res = x.max(y).max(1e-3);
                (res, wf, hf)
            },
        );

    zoom_range_from_res(res, warp_w, warp_h, CELL0_MERC, MAX_Z_MERC)
}

/// [`RpcZoomExt::world_crs84_zoom_range`] over an unwrapped WGS84 footprint draped on terrain.
/// The pixel size at `height_m` is stretched as much as `bounds` stretches the footprint there.
pub fn rpc_world_crs84_zoom_range_for_bounds(
    model: &RpcModel,
    width: u32,
    height: u32,
    height_m: f64,
    bounds: [f64; 4],
) -> (u8, u8) {
    let [w, s, e, n] = model
        .wgs84_bounds(width, height, height_m)
        .to_unwrapped_bounds()
        .to_array();
    let ratio = |draped: f64, flat: f64| if flat > 0.0 { draped / flat } else { 1.0 };
    let stretch = [
        ratio(bounds[2] - bounds[0], e - w),
        ratio(bounds[3] - bounds[1], n - s),
    ];
    world_crs84_zooms(model, width, height, height_m, bounds, stretch)
}

fn world_crs84_zooms(
    model: &RpcModel,
    width: u32,
    height: u32,
    height_m: f64,
    [w, s, e, n]: [f64; 4],
    stretch: [f64; 2],
) -> (u8, u8) {
    let wf = (width.max(1)) as f64;
    let hf = (height.max(1)) as f64;
    let (rx_deg, ry_deg) = model
        .deg_per_px_at_height(height_m)
        .map_or(((e - w) / wf, (n - s) / hf), |(x, y)| {
            (x * stretch[0], y * stretch[1])
        });
    let res = rx_deg.max(ry_deg).max(1e-8);
    let ww = ((e - w) / res + 0.5).floor().max(1.0).min(wf * 4.0);
    let wh = ((n - s) / res + 0.5).floor().max(1.0).min(hf * 4.0);
    zoom_range_from_res(res, ww, wh, CELL0_CRS84, MAX_Z_CRS84)
}

#[cfg(test)]
mod tests;
