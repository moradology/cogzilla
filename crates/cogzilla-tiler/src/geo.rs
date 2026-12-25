//! CRS parsing, bounding-box reprojection, and tile-footprint intersection helpers.

use cogzilla_kernel::footprint_cells;
use cogzilla_kernel::render::WindowAxis;
use cogzilla_proj::edge_bounds::EdgeBoundsAcc;
use cogzilla_proj::{
    Bounds, CrsModel, LonSpan, Projection, TileCoord, mercator_to_lonlat_deg, tile_bounds_3857,
};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;

/// Exact full extent only. A partial pixel at either edge changes footprint membership.
pub(crate) fn full_grid_bbox(ifd: &cogzilla_tiff::IfdMeta, bbox: [f64; 4]) -> bool {
    let a = ifd.pixel_to_crs;
    if ifd.gcp_poly.is_some() || !a.is_axis_aligned() || a.a <= 0. || a.e >= 0. {
        return false;
    }
    let (left, top) = a.forward(0., 0.);
    let (right, bottom) = a.forward(ifd.width.into(), ifd.height.into());
    bbox == [left, bottom, right, top]
}

/// The whole source pixels under a `w` by `h` output spanning `x` (left, right) and `y`
/// (top, bottom) in the raster's own CRS, whichever way either grid runs. `None` when an edge
/// cuts a source pixel or the raster is not axis-aligned.
pub(crate) fn whole_pixel_window(
    ifd: &cogzilla_tiff::IfdMeta,
    x: (f64, f64),
    y: (f64, f64),
    (w, h): (usize, usize),
) -> Option<(WindowAxis, WindowAxis)> {
    let a = ifd.pixel_to_crs;
    if ifd.gcp_poly.is_some() || !a.is_axis_aligned() {
        return None;
    }
    let axis = |(from, to): (f64, f64), origin: f64, step: f64, count: usize| {
        // Undo only the rounding of the coordinates themselves: half a step in each of the edge
        // and the origin, and as much again in the arithmetic that made the edge.
        let noise = 2. * f64::EPSILON * from.abs().max(to.abs()).max(origin.abs()) / step.abs();
        let whole = |edge: f64| {
            let px = (edge - origin) / step;
            let near = px.round();
            ((px - near).abs() <= noise.clamp(1e-10, 1e-6) && near.abs() < 2f64.powi(31))
                .then_some(near as i64)
        };
        let (from, to) = (whole(from)?, whole(to)?);
        (from != to).then_some(WindowAxis {
            start: from.min(to),
            size: u32::try_from(from.abs_diff(to)).ok()?,
            count,
            flipped: to < from,
        })
    };
    Some((axis(x, a.c, a.a, w)?, axis(y, a.f, a.e, h)?))
}

/// Parse a user CRS string (`EPSG:32610`, `CRS84`, URN, OGC URL, PROJ4 fragment, ...) into
/// `(CrsModel, authority_code)`, returning a human-readable error message on failure.
pub fn parse_coord_crs_with_epsg(raw: &str) -> Result<(CrsModel, u32), String> {
    match CrsModel::from_user_str_with_authority(raw) {
        Ok((model, Some(code))) => Ok((model, code)),
        Ok((_, None)) => Err(format!("CRS {raw:?} has no authority code")),
        Err(e) => Err(e.to_string()),
    }
}

/// Compute the buffered WebMercator (EPSG:3857) bounding box for tile `(z, x, y)`.
pub fn web_mercator_buffered_3857_bbox(
    z: u8,
    x: u32,
    y: u32,
    buffer: f32,
    tile_size: u32,
) -> [f64; 4] {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(TileCoord::new(z, x, y)).to_array();
    let pad_x = (max_x - min_x) * (buffer as f64 / tile_size as f64);
    let pad_y = (max_y - min_y) * (buffer as f64 / tile_size as f64);
    [min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y]
}

/// Bounds of `point(col, row)` over an edge and interior lattice of a nonlinearly warped raster,
/// which can bow between its corners and peak inside. With `geographic`, x is a longitude kept
/// continuous between neighbouring samples, so a dateline crossing stays narrow. `None` when no
/// sample is finite.
fn warped_bounds(
    ifd: &cogzilla_tiff::IfdMeta,
    geographic: bool,
    point: &dyn Fn(f64, f64) -> (f64, f64),
) -> Option<[f64; 4]> {
    const STEPS: u32 = 32;
    let mut acc = EdgeBoundsAcc::new(f64::INFINITY);
    let mut row_start = None;
    for iy in 0..=STEPS {
        let mut previous: Option<f64> = row_start;
        for ix in 0..=STEPS {
            let at = |i: u32, len: u32| f64::from(len) * f64::from(i) / f64::from(STEPS);
            let (mut x, y) = point(at(ix, ifd.width), at(iy, ifd.height));
            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            if geographic && let Some(p) = previous {
                x = p + (x - p + 180.0).rem_euclid(360.0) - 180.0;
            }
            if ix == 0 {
                row_start = Some(x);
            }
            previous = Some(x);
            acc.push_point(Some((x, y)));
        }
    }
    (acc.min_x <= acc.max_x && acc.min_y <= acc.max_y).then(|| acc.bounds())
}

/// Unwrapped WGS84 `[min_lon, min_lat, max_lon, max_lat]` of an image georeferenced in `crs`.
pub fn ifd_wgs84_bounds(crs: &CrsModel, ifd: &cogzilla_tiff::IfdMeta) -> [f64; 4] {
    let warped = ifd.gcp_poly.as_ref().and_then(|_| {
        warped_bounds(ifd, true, &|col, row| {
            let (x, y) = ifd.pixel_to_crs_pt(col, row);
            crs.to_lonlat_deg_raw(x, y)
        })
    });
    if let Some([west, south, east, north]) = warped {
        // West in [-180, 180), with east beyond 180 across the antimeridian.
        let (west, east) = if east - west >= 360.0 {
            (-180.0, 180.0)
        } else {
            let shift = 360.0 * ((west + 180.0) / 360.0).floor();
            (west - shift, east - shift)
        };
        return [west, south.max(-90.0), east, north.min(90.0)];
    }
    crs.wgs84_bounds_affine(&ifd.pixel_to_crs, ifd.width, ifd.height)
        .to_unwrapped_bounds()
        .to_array()
}

/// Convert a WebMercator EPSG:3857 bounding box to WGS84 `[min_lon, min_lat, max_lon, max_lat]`.
pub fn mercator_bbox_to_wgs84(bbox: [f64; 4]) -> [f64; 4] {
    let (lon0, lat0) = mercator_to_lonlat_deg(bbox[0], bbox[1]);
    let (lon1, lat1) = mercator_to_lonlat_deg(bbox[2], bbox[3]);
    [
        lon0.min(lon1),
        lat0.min(lat1),
        lon0.max(lon1),
        lat0.max(lat1),
    ]
}

pub async fn dataset_native_crs_and_bounds_with_ortho<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<(CrsModel, Option<u16>, [f64; 4]), TilerError> {
    let rpc = crate::ortho::resolve_cog_rpc_with_terrain(tiler, cog, ortho).await?;
    dataset_native_crs_and_bounds_resolved(tiler, cog, rpc.as_ref())
}

/// Native CRS, EPSG code and bounds for an already resolved sensor model.
pub fn dataset_native_crs_and_bounds_resolved<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    rpc: Option<&crate::ortho::ResolvedCogRpc>,
) -> Result<(CrsModel, Option<u16>, [f64; 4]), TilerError> {
    if let Some(resolved) = rpc {
        let rb = resolved.wgs84_bounds(cog.index.full_res());
        return Ok((CrsModel::WGS84, Some(4326), rb));
    }
    let crs = tiler.get_or_build_crs(cog)?;
    let (native_epsg, native_bounds) = cog_native_epsg_and_bounds(cog);
    Ok((crs, native_epsg, native_bounds))
}

/// Transform a WGS84 `[min_lon, min_lat, max_lon, max_lat]` bbox into `dst` CRS by densifying
/// along the 4 edges plus an interior lattice so curved/limited-domain projections (e.g. UTM,
/// NZTM, LAEA on global COGs) preserve their full projected envelope.
pub fn reproject_wgs84_bounds(wgs84: [f64; 4], dst: &CrsModel) -> Result<[f64; 4], TilerError> {
    project_wgs84_bounds(wgs84, dst)
        .ok_or_else(|| TilerError::BadRequest("bounds could not be projected to target CRS".into()))
}

/// Shared core of [`reproject_wgs84_bounds`]; `None` when the envelope cannot be projected.
pub(crate) fn project_wgs84_bounds(wgs84: [f64; 4], dst: &CrsModel) -> Option<[f64; 4]> {
    if !wgs84.iter().all(|v| v.is_finite()) {
        return None;
    }
    if dst.is_wgs84_degrees() {
        return Some(wgs84);
    }
    let [w, mut s, e, mut n] = wgs84;
    // Old `GridShifted { inner: TransverseMercator }` unwrapped only a grid bridge; a
    // Helmert-shifted TM was not clamped. Preserve that.
    let is_tm = matches!(dst.projection(), Projection::TransverseMercator(_))
        && !matches!(dst.datum_bridge(), cogzilla_proj::DatumBridge::Helmert(_));
    if is_tm {
        const MAX_TM_LAT: f64 = 89.35;
        s = s.clamp(-MAX_TM_LAT, MAX_TM_LAT);
        n = n.clamp(-MAX_TM_LAT, MAX_TM_LAT);
        if s >= n {
            return None;
        }
    }
    let span = LonSpan::from_west_east(w, e)?;
    let mut acc = EdgeBoundsAcc::new(f64::INFINITY);
    for (west, east) in span.parts() {
        if matches!(dst.projection(), Projection::PolarStereographic(_)) {
            let [x0, y0, x1, y1] = CrsModel::WGS84
                .transformer_to(dst)
                .bounds(cogzilla_proj::Bounds::from_array([west, s, east, n]))
                .ok()
                .map(cogzilla_proj::Bounds::to_array)?;
            acc.push_point(Some((x0, y0)));
            acc.push_point(Some((x1, y1)));
            continue;
        }
        let project = |dx, dy| Some(dst.from_lonlat_deg_raw(west + dx, s + dy));
        let (width, height) = (east - west, n - s);
        acc.walk_edges(width, height, 16, project);
        for iy in 1..8 {
            for ix in 1..8 {
                acc.push_point(project(
                    width * (f64::from(ix) / 8.0),
                    height * (f64::from(iy) / 8.0),
                ));
            }
        }
    }
    (acc.min_x < acc.max_x && acc.min_y < acc.max_y).then(|| acc.bounds())
}

/// Validate a render rectangle, unwrapping geographic longitudes from the requested west.
pub fn normalize_render_bbox(bbox: [f64; 4], dst_crs: &CrsModel) -> Result<[f64; 4], TilerError> {
    cogzilla_tms::geobox::normalize_bbox(bbox, dst_crs)
        .map_err(|_| TilerError::invalid_bbox(format!("{bbox:?}")))
}

/// Return the standard EPSG code for a COG's GeoKeys, or `None` for user-defined projected CRSes
/// (`ProjectedCSTypeGeoKey == 32767` or `ModelType == 1` / `ProjCoordTrans` without a standard EPSG).
pub fn cog_standard_epsg(gk: &cogzilla_tiff::GeoKeys) -> Option<u16> {
    if let Some(epsg) = gk.projected_cs_type.filter(|&c| c > 0 && c != 32767) {
        return Some(epsg);
    }
    if gk.model_type == Some(1)
        || gk.projected_cs_type == Some(32767)
        || gk.proj_coord_trans.is_some()
    {
        return None;
    }
    if gk.geographic_type == Some(4326) && gk.vertical_type == Some(4979) {
        return Some(4979);
    }
    Some(
        gk.geographic_type
            .filter(|&c| c > 0 && c != 32767)
            .unwrap_or(4326),
    )
}

/// Return the COG's native `(standard_epsg_opt, [minx, miny, maxx, maxy])` in its own CRS.
pub fn cog_native_epsg_and_bounds(cog: &cogzilla_io::OpenedCog) -> (Option<u16>, [f64; 4]) {
    let full = cog.index.full_res();
    let epsg = cog_standard_epsg(&cog.index.geo_keys);
    let w = full.width as f64;
    let h = full.height as f64;
    if full.gcp_poly.is_some() {
        let geographic =
            CrsModel::from_geokeys(&cog.index.geo_keys).is_ok_and(|crs| crs.is_geographic());
        let project = |col, row| full.pixel_to_crs_pt(col, row);
        // With no finite sample, fall through to the affine corners.
        if let Some(bounds) = warped_bounds(full, geographic, &project) {
            return (epsg, bounds);
        }
    }
    let corners = [
        full.pixel_to_crs.forward(0.0, 0.0),
        full.pixel_to_crs.forward(w, 0.0),
        full.pixel_to_crs.forward(0.0, h),
        full.pixel_to_crs.forward(w, h),
    ];
    let min_x = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let max_x = corners
        .iter()
        .map(|c| c.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let min_y = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let max_y = corners
        .iter()
        .map(|c| c.1)
        .fold(f64::NEG_INFINITY, f64::max);
    (epsg, [min_x, min_y, max_x, max_y])
}

/// Transform `(x, y)` from optional `coord_crs` (defaulting to WGS84 degrees) into
/// raw finite WGS84 `(lon, lat)` degrees.
pub(crate) fn raw_coord_to_wgs84(
    x: f64,
    y: f64,
    coord_crs: Option<&CrsModel>,
) -> Result<(f64, f64), TilerError> {
    if !x.is_finite() || !y.is_finite() {
        return Err(TilerError::BadRequest(format!(
            "point coordinates ({x}, {y}) must be finite"
        )));
    }
    let (lon, lat) = match coord_crs {
        None => (x, y),
        Some(crs) if crs.is_wgs84_degrees() => (x, y),
        Some(crs) if *crs == CrsModel::WEB_MERCATOR => mercator_to_lonlat_deg(x, y),
        Some(crs) => crs.to_lonlat_deg_raw(x, y),
    };
    if !lon.is_finite() || !lat.is_finite() {
        return Err(TilerError::BadRequest(
            "point coordinates could not be transformed to WGS84".into(),
        ));
    }
    Ok((lon, lat))
}

pub fn coord_to_lonlat(
    x: f64,
    y: f64,
    coord_crs: Option<&CrsModel>,
) -> Result<(f64, f64), TilerError> {
    let (lon, lat) = raw_coord_to_wgs84(x, y, coord_crs)?;
    if lat.abs() > 90.0 {
        return Err(TilerError::OutOfBounds(format!(
            "point ({x}, {y}) is outside dataset bounds"
        )));
    }
    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Err(TilerError::OutOfBounds(format!(
            "point ({x}, {y}) is outside dataset bounds"
        )));
    };
    Ok((norm_lon, lat))
}

pub fn bbox_to_wgs84(bbox: [f64; 4], coord_crs: Option<&CrsModel>) -> Result<[f64; 4], TilerError> {
    let Some(crs) = coord_crs else {
        return Ok(bbox);
    };
    if crs.is_wgs84_degrees() {
        return Ok(bbox);
    }
    if matches!(crs.projection(), Projection::Mollweide(_)) {
        return crs
            .transformer_to(&cogzilla_proj::CrsModel::WGS84)
            .bounds(cogzilla_proj::Bounds::from_array(bbox))
            .ok()
            .map(cogzilla_proj::Bounds::to_array)
            .ok_or_else(|| {
                TilerError::OutOfBounds(format!(
                    "bbox {bbox:?} is outside Mollweide projection domain"
                ))
            });
    }
    unproject_bbox_to_wgs84(bbox, crs).ok_or_else(|| {
        TilerError::BadRequest("bbox coordinates could not be transformed to WGS84".into())
    })
}

/// Shared core of [`bbox_to_wgs84`]: 8-point edge sampling with longitude unwrapping plus pole
/// containment (rotated-pole grids use [`cogzilla_proj::rotated_wgs84_bounds`]); `None` when no finite, non-degenerate envelope results.
pub(crate) fn unproject_bbox_to_wgs84(bbox: [f64; 4], crs: &CrsModel) -> Option<[f64; 4]> {
    if crs.is_wgs84_degrees() {
        return Some(bbox);
    }
    if matches!(crs.projection(), Projection::RotatedPole(_)) {
        // Eight samples miss the extrema of a wide rotated grid (#3278).
        return cogzilla_proj::rotated_wgs84_bounds(crs, bbox)
            .filter(|[w, s, e, n]| w < e && s < n);
    }
    let [x0, y0, x1, y1] = bbox;
    let mx = 0.5 * (x0 + x1);
    let my = 0.5 * (y0 + y1);
    let pts = [
        (x0, y0),
        (x1, y0),
        (x0, y1),
        (x1, y1),
        (mx, y0),
        (mx, y1),
        (x0, my),
        (x1, my),
    ];
    let (center_lon, center_lat) = crs.to_lonlat_deg_raw(mx, my);
    let mut ref_lon = if center_lon.is_finite() && center_lat.is_finite() {
        Some(center_lon)
    } else {
        None
    };
    let mut min_lon = f64::INFINITY;
    let mut min_lat = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    for (x, y) in pts {
        let (lo, la) = crs.to_lonlat_deg_raw(x, y);
        if lo.is_finite() && la.is_finite() {
            let r = *ref_lon.get_or_insert(lo);
            let mut delta = lo - r;
            if delta > 180.0 {
                delta -= 360.0;
            } else if delta < -180.0 {
                delta += 360.0;
            }
            let unwrapped = r + delta;
            min_lon = min_lon.min(unwrapped);
            max_lon = max_lon.max(unwrapped);
            min_lat = min_lat.min(la);
            max_lat = max_lat.max(la);
        }
    }
    if min_lon < -180.0 {
        min_lon += 360.0;
        max_lon += 360.0;
    }
    let is_line_pole = crs.is_geographic()
        || crs.is_web_mercator()
        || matches!(
            crs.projection(),
            Projection::WorldMercator
                | Projection::CylindricalEqualArea(_)
                | Projection::EqualEarth(_)
        );
    if !is_line_pole {
        let (bx0, bx1) = (x0.min(x1), x0.max(x1));
        let (by0, by1) = (y0.min(y1), y0.max(y1));
        for pole_lat in [90.0_f64, -90.0_f64] {
            let (px, py) = crs.from_lonlat_deg_raw(0.0, pole_lat);
            if !px.is_finite() || !py.is_finite() {
                continue;
            }
            // Polar stereographic latitude varies monotonically with distance to the pole.
            if matches!(crs.projection(), Projection::PolarStereographic(_)) {
                let (_, lat) = crs.to_lonlat_deg_raw(px.clamp(bx0, bx1), py.clamp(by0, by1));
                if lat.is_finite() {
                    min_lat = min_lat.min(lat);
                    max_lat = max_lat.max(lat);
                }
            }
            if px >= bx0 && px <= bx1 && py >= by0 && py <= by1 {
                min_lon = -180.0;
                max_lon = 180.0;
                if pole_lat > 0.0 {
                    max_lat = 90.0;
                } else {
                    min_lat = -90.0;
                }
            }
        }
    }
    if !min_lon.is_finite() || min_lon >= max_lon || min_lat >= max_lat {
        return None;
    }
    Some([min_lon, min_lat, max_lon, max_lat])
}

/// Check whether two WGS84 bounding boxes `[w, s, e, n]` intersect (handling antimeridian-crossing
/// bboxes where `w > e` or `e > 180`).
#[inline]
pub fn wgs84_bboxes_intersect(a: [f64; 4], b: [f64; 4]) -> bool {
    // Keep the tiler's ordered-latitude check before raster normalizes inverted endpoints.
    a[1] <= b[3] && b[1] <= a[3] && Bounds::from(a).intersects_wgs84(Bounds::from(b))
}

/// How deep, in source pixels, a tile spanning `span_px` of them must reach into a raster. Edge
/// or corner contact covers no area and is outside it, as in rio-tiler (#3189). The margin only
/// absorbs projection roundoff, so it shrinks with a tile much smaller than one pixel.
pub(crate) fn contact_tolerance_px(span_px: f64) -> f64 {
    if span_px.is_finite() {
        (1e-4 * span_px).clamp(1e-12, 1e-6)
    } else {
        1e-6
    }
}

/// `[x0, y0, x1, y1]` of a `width x height` pixel grid from `origin`, shrunk on each axis by the
/// contact tolerance for a tile whose corners project to `corners`.
pub(crate) fn contact_rect(
    origin: [f64; 2],
    [width, height]: [f64; 2],
    corners: &[[f64; 2]; 4],
) -> [f64; 4] {
    let [ex, ey] = [0, 1].map(|axis| {
        // A corner that does not project leaves the span unknown.
        let (lo, hi) = corners.iter().map(|c| c[axis]).fold(
            (f64::INFINITY, f64::NEG_INFINITY),
            |(lo, hi), v| {
                if v.is_finite() {
                    (lo.min(v), hi.max(v))
                } else {
                    (f64::NEG_INFINITY, f64::INFINITY)
                }
            },
        );
        contact_tolerance_px(hi - lo)
    });
    [
        origin[0] + ex,
        origin[1] + ey,
        origin[0] + width - ex,
        origin[1] + height - ey,
    ]
}

/// Whether `(lon, lat)` lies strictly inside `tb` in `dst_crs`, at whichever longitude turn is
/// nearest the box.
pub(crate) fn lonlat_strictly_inside(
    dst_crs: &CrsModel,
    [tx0, ty0, tx1, ty1]: [f64; 4],
    lon: f64,
    lat: f64,
) -> bool {
    let (center, _) = dst_crs.to_lonlat_deg_raw(0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1));
    let lon = if center.is_finite() {
        center + (lon - center + 180.0).rem_euclid(360.0) - 180.0
    } else {
        lon
    };
    let (x, y) = dst_crs.from_lonlat_deg_raw(lon, lat);
    // Strict, so a dataset corner on the boundary does not count. NaN fails every comparison.
    let (ex, ey) = (1e-7 * (tx1 - tx0), 1e-7 * (ty1 - ty0));
    x > tx0 + ex && x < tx1 - ex && y > ty0 + ey && y < ty1 - ey
}

/// [`wgs84_bboxes_intersect`] restricted to positive-area overlap.
pub(crate) fn wgs84_bboxes_overlap_strict(a: [f64; 4], b: [f64; 4]) -> bool {
    // Degrees. Up to 1e-9 absorbs the rounding of the two bounds' separate reprojections, less
    // for a box so small that this would swallow a real overlap.
    let overlaps = |overlap: f64, a_span: f64, b_span: f64| {
        let span = a_span.min(b_span);
        span > 0.0 && overlap > (1e-4 * span).clamp(1e-13, 1e-9)
    };
    let Some((x, y)) = LonSpan::from_west_east(a[0], a[2]).zip(LonSpan::from_west_east(b[0], b[2]))
    else {
        return false;
    };
    overlaps(a[3].min(b[3]) - a[1].max(b[1]), a[3] - a[1], b[3] - b[1])
        && x.parts().any(|(w, e)| {
            y.parts()
                .any(|(bw, be)| overlaps(e.min(be) - w.max(bw), x.width(), y.width()))
        })
}

/// Range of `t` in `[0, 1]` over which the segment `p -> q` lies inside `[x0, y0, x1, y1]`.
fn clip_segment(p: [f64; 2], q: [f64; 2], rect: [f64; 4]) -> Option<(f64, f64)> {
    let (mut enter, mut exit) = (0.0_f64, 1.0_f64);
    for axis in 0..2 {
        let (lo, hi) = (rect[axis] - p[axis], rect[axis + 2] - p[axis]);
        let d = q[axis] - p[axis];
        if d == 0.0 {
            if lo > 0.0 || hi < 0.0 {
                return None;
            }
            continue;
        }
        let (a, b) = (lo / d, hi / d);
        enter = enter.max(a.min(b));
        exit = exit.min(a.max(b));
    }
    (enter <= exit).then_some((enter, exit))
}

#[derive(Clone, Copy)]
enum EdgeSplit {
    Direct(f64),
    Speculative(f64),
}

impl EdgeSplit {
    fn frac(self) -> f64 {
        match self {
            Self::Direct(f) | Self::Speculative(f) => f,
        }
    }
}

type EdgeInterval = ((f64, [f64; 2]), (f64, [f64; 2]), u32, EdgeSplit);

/// Whether the tile edge between two projected samples enters `rect` (source pixels).
///
/// The chord between the samples only says where to look: the edge point there is projected, and
/// counts only if it lands in `rect` itself. A chord across a projection seam therefore never
/// matches, because no edge point projects onto it. Uses priority BFS (direct chord intersections
/// before speculative curvature/seam splits) with quadratic sagitta shrinkage so one subtree cannot
/// starve its sibling.
#[allow(clippy::too_many_arguments)]
fn edge_enters_rect(
    project: &dyn Fn(f64) -> [f64; 2],
    is_seam: &SeamTest<'_>,
    curvature_pad: &CurvaturePad<'_>,
    rect: [f64; 4],
    a: (f64, [f64; 2]),
    b: (f64, [f64; 2]),
    max_splits: u32,
    budget: &mut usize,
    queue: &mut std::collections::VecDeque<EdgeInterval>,
) -> bool {
    let classify = |p0: [f64; 2], p1: [f64; 2], level: u32| -> Option<EdgeSplit> {
        let p0_ok = p0[0].is_finite() && p0[1].is_finite();
        let p1_ok = p1[0].is_finite() && p1[1].is_finite();
        if p0_ok != p1_ok {
            // One endpoint fell outside the projection domain; bisect toward the valid half.
            Some(EdgeSplit::Speculative(0.5))
        } else if !p0_ok {
            None
        } else if is_seam(p0, p1) {
            Some(EdgeSplit::Speculative(0.5))
        } else if let Some((enter, exit)) = clip_segment(p0, p1, rect) {
            Some(EdgeSplit::Direct(0.5 * (enter + exit)))
        } else {
            // Circular sagitta scales as L^2 / (8R), so relative pad/L halves with each split.
            let ratio = 0.08 / f64::from(1u32 << level.min(16));
            let [pad_c, pad_r] = curvature_pad(p0, p1, ratio)?;
            let inflated = [
                rect[0] - pad_c,
                rect[1] - pad_r,
                rect[2] + pad_c,
                rect[3] + pad_r,
            ];
            (pad_c.is_finite()
                && pad_r.is_finite()
                && (pad_c > 0.0 || pad_r > 0.0)
                && clip_segment(p0, p1, inflated).is_some())
            .then_some(EdgeSplit::Speculative(0.5))
        }
    };

    if max_splits == 0 || *budget == 0 {
        return false;
    }
    let Some(first_split) = classify(a.1, b.1, 0) else {
        return false;
    };
    queue.clear();
    queue.push_back((a, b, 0, first_split));

    while *budget > 0 {
        let Some((s0, s1, level, split)) = queue.pop_front() else {
            break;
        };
        *budget -= 1;
        let t = s0.0 + split.frac() * (s1.0 - s0.0);
        let p = project(t);
        if p[0] >= rect[0] && p[0] <= rect[2] && p[1] >= rect[1] && p[1] <= rect[3] {
            return true;
        }
        let next_level = level + 1;
        if next_level < max_splits {
            for (c0, c1) in [(s0, (t, p)), ((t, p), s1)] {
                if let Some(child_split) = classify(c0.1, c1.1, next_level) {
                    let item = (c0, c1, next_level, child_split);
                    match child_split {
                        EdgeSplit::Direct(_) => queue.push_front(item),
                        EdgeSplit::Speculative(_) => queue.push_back(item),
                    }
                }
            }
        }
    }
    false
}

/// Whether a chord between two pixel points jumps a projection seam.
type SeamTest<'a> = dyn Fn([f64; 2], [f64; 2]) -> bool + 'a;
/// Pixel margin `[col, row]` by which an edge may bow off a chord, `None` if it is straight.
type CurvaturePad<'a> = dyn Fn([f64; 2], [f64; 2], f64) -> Option<[f64; 2]> + 'a;

/// Whether the outline of the tile box `tb` enters `rect`, where `project` maps a tile point to
/// source pixels. Samples each side, then subdivides between samples, so that a raster narrower
/// than the sample spacing cannot cross the tile unseen (#3485, #3189).
pub(crate) fn outline_enters_rect(
    project: &dyn Fn(f64, f64) -> [f64; 2],
    [tx0, ty0, tx1, ty1]: [f64; 4],
    rect: [f64; 4],
    is_seam: &SeamTest<'_>,
    curvature_pad: &CurvaturePad<'_>,
) -> bool {
    const STEPS: usize = 16;
    const MAX_SPLITS: u32 = 16;
    const MAX_INTERVAL_PROJECTIONS: usize = 24;
    const MAX_TILE_PROJECTIONS: usize = 256;
    let corners = [(tx0, ty0), (tx1, ty0), (tx0, ty1), (tx1, ty1)];
    // Corner indices of each side.
    const SIDES: [(usize, usize); 4] = [(0, 1), (2, 3), (0, 2), (1, 3)];
    let side_pt = |(a, b): (usize, usize), t: f64| {
        let ((ax, ay), (bx, by)) = (corners[a], corners[b]);
        project(ax + t * (bx - ax), ay + t * (by - ay))
    };
    let t = |i: usize| (i as f64) / (STEPS as f64);
    let mut outline = [[[f64::NAN; 2]; STEPS + 1]; 4];
    for (samples, side) in outline.iter_mut().zip(SIDES) {
        for (i, sample) in samples.iter_mut().enumerate() {
            *sample = side_pt(side, t(i));
            let [col, row] = *sample;
            if col >= rect[0] && col <= rect[2] && row >= rect[1] && row <= rect[3] {
                return true;
            }
        }
    }
    let mut tile_budget = MAX_TILE_PROJECTIONS;
    let mut queue = std::collections::VecDeque::new();
    outline.iter().zip(SIDES).any(|(samples, side)| {
        samples.windows(2).enumerate().any(|(i, pair)| {
            let mut interval_budget = MAX_INTERVAL_PROJECTIONS.min(tile_budget);
            let start = interval_budget;
            let hit = edge_enters_rect(
                &|t| side_pt(side, t),
                is_seam,
                curvature_pad,
                rect,
                (t(i), pair[0]),
                (t(i + 1), pair[1]),
                MAX_SPLITS,
                &mut interval_budget,
                &mut queue,
            );
            tile_budget -= start - interval_budget;
            hit
        })
    })
}

/// Whether the chord between source CRS points `p` and `q` jumps a seam of `crs`.
pub(crate) fn chord_crosses_seam(
    crs: &CrsModel,
    (px, py): (f64, f64),
    (qx, qy): (f64, f64),
) -> bool {
    if crs.is_geographic() {
        (px - qx).abs() > 180.0
    } else if crs.is_web_mercator() || matches!(crs.projection(), Projection::WorldMercator) {
        (px - qx).abs() > cogzilla_proj::ORIGIN_SHIFT
    } else if matches!(
        crs.projection(),
        Projection::CylindricalEqualArea(_) | Projection::EqualEarth(_)
    ) {
        (px - qx).abs() > 1_000_000.0
            && (crs.to_lonlat_deg_raw(px, py).0 - crs.to_lonlat_deg_raw(qx, qy).0).abs() > 180.0
    } else {
        false
    }
}

/// Geometric intersection test: returns `true` when a sampled point of the tile box `tb` in
/// `dst_crs` maps inside `(0..full.width, 0..full.height)` in `src_crs`, a corner/center of the
/// dataset maps strictly inside `tb`, or bounded outline subdivision finds a tile edge point inside the
/// dataset between samples (#3485). Failed / non-finite reprojections are treated as outside.
pub fn tile_box_intersects_cog(
    src_crs: &CrsModel,
    full: &cogzilla_tiff::IfdMeta,
    dst_crs: &CrsModel,
    tb: [f64; 4],
) -> bool {
    let [tx0, ty0, tx1, ty1] = tb;
    let wf = full.width as f64;
    let hf = full.height as f64;
    let lon_domain = src_crs.lon_domain(&full.pixel_to_crs, full.width);

    let project = |dx: f64, dy: f64| -> [f64; 2] {
        let (sx, sy) = dst_to_src_crs(dst_crs, src_crs, lon_domain, dx, dy);
        if !sx.is_finite() || !sy.is_finite() {
            return [f64::NAN; 2];
        }
        full.crs_to_pixel_pt(sx, sy).into()
    };
    let corners = [(tx0, ty0), (tx1, ty0), (tx0, ty1), (tx1, ty1)];
    let corner_px = corners.map(|(dx, dy)| project(dx, dy));
    // Pixel-edge coordinates: the raster covers `[0, width] x [0, height]`.
    let rect = contact_rect([0.0, 0.0], [wf, hf], &corner_px);
    // NaN and infinity fail these comparisons.
    let inside =
        |[col, row]: [f64; 2]| col >= rect[0] && col <= rect[2] && row >= rect[1] && row <= rect[3];
    let dst_pt_in_src = |dx: f64, dy: f64| inside(project(dx, dy));

    if dst_pt_in_src(0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)) {
        return true;
    }
    if corner_px.into_iter().any(inside) {
        return true;
    }

    for iy in 1..=3 {
        let y = ty0 + (iy as f64 / 4.0) * (ty1 - ty0);
        for ix in 1..=3 {
            let x = tx0 + (ix as f64 / 4.0) * (tx1 - tx0);
            if dst_pt_in_src(x, y) {
                return true;
            }
        }
    }

    let anchors = [
        (0.5 * wf, 0.5 * hf),
        (0.0, 0.0),
        (wf, 0.0),
        (0.0, hf),
        (wf, hf),
        (0.5 * wf, 0.0),
        (0.5 * wf, hf),
        (0.0, 0.5 * hf),
        (wf, 0.5 * hf),
    ];
    for (col, row) in anchors {
        let (sx, sy) = full.pixel_to_crs_pt(col, row);
        let (lon, lat) = src_crs.to_lonlat_deg_raw(sx, sy);
        if lonlat_strictly_inside(dst_crs, tb, lon, lat) {
            return true;
        }
    }

    // A thin raster can pass between all of the points above (#3485).
    let curved = src_crs != dst_crs;
    let inv_col_scale = full.crs_to_pixel.a.hypot(full.crs_to_pixel.b);
    let inv_row_scale = full.crs_to_pixel.d.hypot(full.crs_to_pixel.e);
    let curvature_pad = |p0: [f64; 2], p1: [f64; 2], ratio: f64| -> Option<[f64; 2]> {
        if !curved {
            return None;
        }
        if full.gcp_poly.is_none() {
            // Compute chord sagitta in source CRS units, then map through the inverse affine so
            // anisotropic pixels do not distort the curvature envelope.
            let (x0, y0) = full.pixel_to_crs_pt(p0[0], p0[1]);
            let (x1, y1) = full.pixel_to_crs_pt(p1[0], p1[1]);
            let crs_pad = ratio * (x1 - x0).hypot(y1 - y0);
            Some([crs_pad * inv_col_scale, crs_pad * inv_row_scale])
        } else {
            let pad = ratio * (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
            Some([pad, pad])
        }
    };
    let is_seam = |p: [f64; 2], q: [f64; 2]| {
        let pt = |[col, row]: [f64; 2]| full.pixel_to_crs_pt(col, row);
        chord_crosses_seam(src_crs, pt(p), pt(q))
    };
    outline_enters_rect(&project, tb, rect, &is_seam, &curvature_pad)
}

/// Check whether a requested tile intersects the dataset's footprint across all TileMatrixSets.
pub fn tile_intersects_cog_with_ortho<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    tms: &str,
    tile: TileCoord,
    buffer: f32,
    tile_size: u32,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<bool, TilerError> {
    let full = cog.index.full_res();
    if let Some(resolved) = crate::ortho::resolve_cog_rpc(cog, ortho)? {
        let (dst_crs, tb) = if let Some(tms_def) = cogzilla_tms::lookup_tms(tms) {
            let Some(tb) = tms_def.tile_bounds(tile.z, tile.x, tile.y, buffer, tile_size) else {
                return Ok(false);
            };
            (tms_def.crs_model()?, tb)
        } else {
            (
                CrsModel::WEB_MERCATOR,
                web_mercator_buffered_3857_bbox(tile.z, tile.x, tile.y, buffer, tile_size),
            )
        };
        return Ok(crate::ortho::tile_box_intersects_rpc(
            &resolved.model,
            full.width,
            full.height,
            ortho.dem_url.is_none().then_some(resolved.base_height),
            &dst_crs,
            tb,
        ));
    }
    let crs = tiler.get_or_build_crs_arc(cog)?;
    let [cw, cs, ce, cn] = cog.cached_wgs84_bounds(|| ifd_wgs84_bounds(&crs, full));
    if let Some(tms_def) = cogzilla_tms::lookup_tms(tms) {
        let Some(tb) = tms_def.tile_bounds(tile.z, tile.x, tile.y, buffer, tile_size) else {
            return Ok(false);
        };
        let dst_crs = tms_def.crs_model()?;
        if cw.is_finite() && cs.is_finite() && ce.is_finite() && cn.is_finite() {
            let is_cylindrical = full.gcp_poly.is_none()
                && full.pixel_to_crs.is_axis_aligned()
                && (crs.is_web_mercator()
                    || crs.is_geographic()
                    || (crs.datum_bridge().is_wgs84()
                        && matches!(crs.projection(), Projection::CylindricalEqualArea(_))));
            // #3265: Non-cylindrical projections (conic/azimuthal/polar/GCP) bow between edge
            // samples in WGS84. Pad the cheap WGS84 pre-filter by 2° so bowed edges never get
            // falsely rejected as 404 before exact `tile_box_intersects_cog` runs.
            let prefilter_box = if is_cylindrical {
                [cw, cs, ce, cn]
            } else {
                [
                    cw - 2.0,
                    (cs - 2.0).max(-90.0),
                    ce + 2.0,
                    (cn + 2.0).min(90.0),
                ]
            };
            let tb_wgs84 = match dst_crs {
                CrsModel::WEB_MERCATOR => Some(mercator_bbox_to_wgs84(tb)),
                CrsModel::WGS84 => Some(tb),
                _ => None,
            };
            if let Some(tb_wgs84) = tb_wgs84 {
                if !wgs84_bboxes_intersect(tb_wgs84, prefilter_box) {
                    return Ok(false);
                }
                // These boxes are the footprints themselves, so their overlap decides.
                if is_cylindrical {
                    return Ok(wgs84_bboxes_overlap_strict(tb_wgs84, prefilter_box));
                }
            }
        }
        return Ok(tile_box_intersects_cog(&crs, full, &dst_crs, tb));
    }
    let tb = web_mercator_buffered_3857_bbox(tile.z, tile.x, tile.y, buffer, tile_size);
    if cw.is_finite()
        && cs.is_finite()
        && ce.is_finite()
        && cn.is_finite()
        && !wgs84_bboxes_intersect(mercator_bbox_to_wgs84(tb), [cw, cs, ce, cn])
    {
        return Ok(false);
    }
    Ok(tile_box_intersects_cog(
        &crs,
        full,
        &CrsModel::WEB_MERCATOR,
        tb,
    ))
}

/// Compute the unrounded float native pixel dimensions `(w_f, h_f)` for a bounding box against
/// `ifd`, preserving exact aspect ratio before any integer rounding or `max_size` capping.
pub fn native_bbox_dims_in_crs_f64(
    ifd: &cogzilla_tiff::IfdMeta,
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
) -> (f64, f64) {
    grid_bbox_dims_in_crs_f64(
        &ifd.pixel_to_crs,
        (ifd.width, ifd.height),
        ifd.gcp_poly.is_none(),
        src_crs,
        dst_crs,
        wgs_bbox,
        dst_bbox,
    )
}

pub(crate) fn grid_bbox_dims_in_crs_f64(
    affine: &cogzilla_raster::Affine2D,
    (width, height): (u32, u32),
    use_affine: bool,
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
) -> (f64, f64) {
    let dx =
        if dst_bbox[2] < dst_bbox[0] && dst_bbox[0].abs() <= 180.0 && dst_bbox[2].abs() <= 180.0 {
            (dst_bbox[2] + 360.0) - dst_bbox[0]
        } else {
            (dst_bbox[2] - dst_bbox[0]).abs()
        };
    let dy = (dst_bbox[3] - dst_bbox[1]).abs();

    if dx > 1e-12 && dy > 1e-12 && width > 0 && height > 0 && use_affine {
        let (sx0, sy0) = affine.forward(0.0, 0.0);
        let (sx1, sy1) = affine.forward(width as f64, height as f64);
        let native_dims = || {
            let a = affine;
            let (w, h) = if a.is_axis_aligned() {
                (dx / a.a.abs(), dy / a.e.abs())
            } else {
                // Measure destination basis vectors in source pixels.
                let inv = a.invert()?;
                (dx * inv.a.hypot(inv.d), dy * inv.b.hypot(inv.e))
            };
            (w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0).then_some((w, h))
        };
        if (src_crs == dst_crs || (src_crs.is_geographic() && dst_crs.is_geographic()))
            && let Some(dims) = native_dims()
        {
            return dims;
        }
        let (lon0, mut lat0) = src_crs.to_lonlat_deg_raw(sx0, sy0);
        let (lon1, mut lat1) = src_crs.to_lonlat_deg_raw(sx1, sy1);
        let mut eff_h = height as f64;
        if src_crs.is_geographic()
            && dst_crs.is_web_mercator()
            && (lat0.abs() > cogzilla_proj::WEB_MERCATOR_MAX_LAT
                || lat1.abs() > cogzilla_proj::WEB_MERCATOR_MAX_LAT)
        {
            let orig_span = (lat1 - lat0).abs().max(1e-9);
            lat0 = lat0.clamp(
                -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                cogzilla_proj::WEB_MERCATOR_MAX_LAT,
            );
            lat1 = lat1.clamp(
                -cogzilla_proj::WEB_MERCATOR_MAX_LAT,
                cogzilla_proj::WEB_MERCATOR_MAX_LAT,
            );
            eff_h = (eff_h * ((lat1 - lat0).abs() / orig_span)).max(1.0);
        }
        let (dx0, dy0) = dst_crs.from_lonlat_deg_raw(lon0, lat0);
        let (dx1, dy1) = dst_crs.from_lonlat_deg_raw(lon1, lat1);
        if dx0.is_finite() && dy0.is_finite() && dx1.is_finite() && dy1.is_finite() {
            let src_diag_crs = (sx1 - sx0).hypot(sy1 - sy0);
            let same_crs = src_diag_crs > 0.0
                && (dx0 - sx0).hypot(dy0 - sy0) <= 1e-4 * src_diag_crs
                && (dx1 - sx1).hypot(dy1 - sy1) <= 1e-4 * src_diag_crs;
            if same_crs && let Some(dims) = native_dims() {
                return dims;
            }
            let mut ddx = if src_crs.is_geographic() && dst_crs.is_web_mercator() {
                (sx1 - sx0) * (cogzilla_proj::ORIGIN_SHIFT / 180.0)
            } else {
                dx1 - dx0
            };
            if dst_crs.is_geographic() && ddx.abs() > 180.0 {
                let (lon_mid, _) = src_crs.to_lonlat_deg_raw(0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1));
                if (lon_mid - 0.5 * (lon0 + lon1)).abs() > 90.0 {
                    ddx = if ddx > 0.0 { ddx - 360.0 } else { ddx + 360.0 };
                }
            }
            let ddy = dy1 - dy0;
            let px_diag = (width as f64).hypot(eff_h);
            let res = ddx.hypot(ddy) / px_diag;
            if res.is_finite() && res > 0.0 {
                return (dx / res, dy / res);
            }
        }
    }

    let [w, s, mut e, n] = wgs_bbox;
    if e < w {
        e += 360.0;
    }
    let mx = 0.5 * (w + e);
    let my = 0.5 * (s + n);
    let pts = [
        (w, s),
        (e, s),
        (w, n),
        (e, n),
        (mx, s),
        (mx, n),
        (w, my),
        (e, my),
    ];
    let mut cmin = f64::INFINITY;
    let mut cmax = f64::NEG_INFINITY;
    let mut rmin = f64::INFINITY;
    let mut rmax = f64::NEG_INFINITY;
    let Some(crs_to_px) = affine.invert() else {
        return (1.0, 1.0);
    };
    let lon_domain = src_crs.lon_domain(affine, width);
    for (lon, lat) in pts {
        let (sx, sy) = src_crs.from_lonlat_deg_raw(lon, lat);
        let sx = lon_domain.wrap(sx);
        if sx.is_finite() && sy.is_finite() {
            let (col, row) = crs_to_px.forward(sx, sy);
            if col.is_finite() && row.is_finite() {
                cmin = cmin.min(col);
                cmax = cmax.max(col);
                rmin = rmin.min(row);
                rmax = rmax.max(row);
            }
        }
    }
    if !cmin.is_finite() || !rmin.is_finite() {
        return (1.0, 1.0);
    }
    let nat_w = (cmax - cmin).abs();
    let nat_h = (rmax - rmin).abs();
    if dx <= 1e-12 || dy <= 1e-12 || nat_w <= 1e-6 || nat_h <= 1e-6 {
        return (nat_w.max(1.0), nat_h.max(1.0));
    }
    let area_px = (nat_w * nat_h).max(1.0);
    let res = ((dx * dy) / area_px).sqrt();
    if !res.is_finite() || res <= 0.0 {
        return (nat_w, nat_h);
    }
    (dx / res, dy / res)
}

/// Compute the native pixel dimensions `(w, h)` for a WGS84 bounding box against `ifd`,
/// matching GDAL `WarpedVRT` / `rio-tiler` suggested output sizing (preserving the target bbox
/// aspect ratio without upsampling past native resolution).
pub fn native_bbox_dims_in_crs(
    ifd: &cogzilla_tiff::IfdMeta,
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
) -> (u32, u32) {
    let (w_f, h_f) = native_bbox_dims_in_crs_f64(ifd, src_crs, dst_crs, wgs_bbox, dst_bbox);
    let max_d = w_f.max(h_f);
    if max_d > 4096.0 && max_d.is_finite() {
        let s = 4096.0 / max_d;
        (
            (w_f * s).round().clamp(1.0, 4096.0) as u32,
            (h_f * s).round().clamp(1.0, 4096.0) as u32,
        )
    } else {
        (
            w_f.round().clamp(1.0, 4096.0) as u32,
            h_f.round().clamp(1.0, 4096.0) as u32,
        )
    }
}

/// Pad a degenerate (point or axis-aligned line) WGS84 bbox slightly so zonal grids have non-zero area.
pub fn pad_degenerate_wgs84_bbox(wgs_b: &mut [f64; 4]) {
    if wgs_b[2] <= wgs_b[0] {
        wgs_b[0] -= 1e-4;
        wgs_b[2] += 1e-4;
    }
    if wgs_b[3] <= wgs_b[1] {
        wgs_b[1] -= 1e-4;
        wgs_b[3] += 1e-4;
    }
}

/// Destination pixel basis expressed in source pixel coordinates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PixelFootprint {
    col: (f64, f64),
    row: (f64, f64),
}

impl PixelFootprint {
    /// Basis at the middle of `bbox` for destination pixel edges `col` and `row`, in destination
    /// CRS units. `None` when neither grid is rotated, since plain axis scales are exact there.
    pub(crate) fn for_rotated_grids(
        ifd: &cogzilla_tiff::IfdMeta,
        src: &CrsModel,
        dst: &CrsModel,
        bbox: [f64; 4],
        col: (f64, f64),
        row: (f64, f64),
    ) -> Option<Self> {
        if ifd.crs_to_pixel.is_axis_aligned() && col.1 == 0. && row.0 == 0. {
            return None;
        }
        let (x, y) = (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]));
        let basis = |(dx, dy): (f64, f64)| {
            let (dx, dy) = if src == dst {
                (dx, dy)
            } else {
                let project =
                    |x, y| dst_to_src_crs(dst, src, cogzilla_proj::LonDomain::Unwrapped, x, y);
                let (sx, sy) = project(x, y);
                let (ex, ey) = project(x + dx, y + dy);
                let ex = if src.is_geographic() {
                    cogzilla_proj::unwrap_lon_near(ex, sx)
                } else {
                    ex
                };
                (ex - sx, ey - sy)
            };
            let a = &ifd.crs_to_pixel;
            (a.a * dx + a.b * dy, a.d * dx + a.e * dy)
        };
        let (col, row) = (basis(col), basis(row));
        [col.0, col.1, row.0, row.1]
            .iter()
            .all(|v| v.is_finite())
            .then_some(Self { col, row })
    }

    pub(crate) fn extent(self) -> (f64, f64) {
        (
            self.col.0.abs() + self.row.0.abs(),
            self.col.1.abs() + self.row.1.abs(),
        )
    }

    /// Source pixels per output pixel for a convolution kernel, chosen as `GDALWarpKernel` does:
    /// edge lengths up to a modest rotation (about 19 degrees), then the root of the pixel's area
    /// on both axes, as neither edge follows a source axis any more (#3337).
    pub(crate) fn kernel_scale(self) -> (f64, f64) {
        const TAN_MODEST_ANGLE: f64 = 0.35;
        let Self { col, row } = self;
        if col.1.abs() < TAN_MODEST_ANGLE * col.0 {
            (col.0.hypot(col.1), row.0.hypot(row.1))
        } else {
            let side = (col.0 * row.1 - col.1 * row.0).abs().sqrt();
            (side, side)
        }
    }

    pub(crate) fn oblique(self) -> bool {
        (self.col.0 != 0.0 && self.col.1 != 0.0) || (self.row.0 != 0.0 && self.row.1 != 0.0)
    }

    pub(crate) fn cells(
        self,
        u: f64,
        v: f64,
        src: &cogzilla_kernel::BandSource<'_>,
    ) -> impl Iterator<Item = (i32, i32, f64)> {
        let (sx, sy) = self.extent();
        let cols = footprint_cells(u, sx, src.ifd_w());
        let rows = footprint_cells(v, sy, src.ifd_h());
        let corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(x, y)| {
            [
                x * self.col.0 + y * self.row.0,
                x * self.col.1 + y * self.row.1,
            ]
        });
        rows.flat_map(move |row| {
            cols.clone().filter_map(move |col| {
                // Clip in cell-local coordinates to avoid cancellation at large raster offsets.
                let ring = corners.map(|[x, y]| {
                    [
                        x + (u - f64::from(col)) + 0.5,
                        y + (v - f64::from(row)) + 0.5,
                    ]
                });
                let area = unit_square_overlap_area(&ring);
                (area > 0.0).then_some((col, row, area))
            })
        })
    }

    pub(crate) fn extrema<T: Ord>(
        self,
        u: f64,
        v: f64,
        src: &cogzilla_kernel::BandSource<'_>,
        min: bool,
        sample: impl Fn(i32, i32) -> Option<T>,
    ) -> Option<T> {
        let values = self.cells(u, v, src).filter_map(|(x, y, _)| sample(x, y));
        if min { values.min() } else { values.max() }
    }

    pub(crate) fn sample(
        self,
        src: &cogzilla_kernel::BandSource<'_>,
        u: f64,
        v: f64,
        mode: cogzilla_kernel::ResampleMode,
    ) -> f64 {
        use cogzilla_kernel::ResampleMode::*;
        let mut samples = self
            .cells(u, v, src)
            .filter_map(|(x, y, area)| {
                let value = src.sample_f64_checked(x, y);
                (!value.is_nan()).then_some((value, area))
            })
            .peekable();
        if samples.peek().is_none() {
            return f64::NAN;
        }
        match mode {
            Min => samples.map(|s| s.0).fold(f64::INFINITY, f64::min),
            Max => samples.map(|s| s.0).fold(f64::NEG_INFINITY, f64::max),
            Sum => samples.map(|(v, a)| v * a).sum(),
            Average | Rms => {
                let (mut total, mut weight) = (0.0_f64, 0.0);
                for (v, a) in samples {
                    total = if mode == Rms {
                        total.hypot(v * a.sqrt())
                    } else {
                        total + v * a
                    };
                    weight += a;
                }
                if mode == Rms {
                    total / weight.sqrt()
                } else {
                    total / weight
                }
            }
            Mode => {
                let mut bins: Vec<(f64, f64)> = Vec::new();
                for (v, a) in samples {
                    if let Some(bin) = bins.iter_mut().find(|b| b.0 == v) {
                        bin.1 += a;
                    } else {
                        bins.push((v, a));
                    }
                }
                bins.into_iter()
                    .reduce(|a, b| if b.1 > a.1 { b } else { a })
                    .map_or(f64::NAN, |bin| bin.0)
            }
            Med | Q1 | Q3 => {
                // Drop floating-point boundary slivers so rotated/affine footprints match the
                // axis-aligned 1e-10 edge margin in cogzilla-kernel.
                let min_area = (self.col.0 * self.row.1 - self.col.1 * self.row.0).abs() * 1e-10;
                mode.order_statistic_by(
                    samples
                        .filter(|&(_, area)| area > min_area)
                        .map(|(value, _)| value),
                    f64::total_cmp,
                )
                .unwrap_or(f64::NAN)
            }
            _ => unreachable!("point kernel used with an area footprint"),
        }
    }
}

/// Transform a destination CRS coordinate `(x, y)` into `src_crs`, wrapping longitude into `lon_domain`.
pub(crate) fn dst_to_src_crs(
    dst_crs: &CrsModel,
    src_crs: &CrsModel,
    lon_domain: cogzilla_proj::LonDomain,
    x: f64,
    y: f64,
) -> (f64, f64) {
    let (sx, sy) = match *dst_crs {
        CrsModel::WEB_MERCATOR => cogzilla_proj::tiles::from_3857(src_crs, x, y),
        CrsModel::WGS84 => {
            let lon = if x > 180.0 {
                x - 360.0
            } else if x < -180.0 {
                x + 360.0
            } else {
                x
            };
            src_crs.from_lonlat_deg_raw(lon, y)
        }
        _ => {
            let (lon, lat) = dst_crs.to_lonlat_deg_raw(x, y);
            if lon.is_finite() && lat.is_finite() {
                src_crs.from_lonlat_deg_raw(lon, lat)
            } else {
                (f64::NAN, f64::NAN)
            }
        }
    };
    (lon_domain.wrap(sx), sy)
}

/// Context for [`project_dst_to_ifd_uv`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct DstToIfdUvContext<'a> {
    pub(crate) dst_crs: &'a CrsModel,
    pub(crate) src_crs: &'a CrsModel,
    pub(crate) lon_domain: cogzilla_proj::LonDomain,
    pub(crate) crs_to_pixel: &'a cogzilla_raster::Affine2D,
    pub(crate) gcp_poly: Option<&'a cogzilla_tiff::GcpPoly>,
    pub(crate) rpc_ctx: Option<&'a crate::ortho::ResolvedCogRpc>,
    pub(crate) dem: Option<&'a crate::ortho::PrefetchedDem>,
    pub(crate) rpc_scale_x: f64,
    pub(crate) rpc_scale_y: f64,
}

/// Project a destination CRS coordinate `(x_coord, y_coord)` to continuous IFD pixel coordinates `(u, v)`.
pub(crate) fn project_dst_to_ifd_uv(
    ctx: &DstToIfdUvContext<'_>,
    x_coord: f64,
    y_coord: f64,
) -> (f64, f64) {
    use cogzilla_proj::ElevationSampler;

    if let Some(resolved) = ctx.rpc_ctx {
        let (lon, lat) = crate::ortho::dst_xy_to_lonlat_deg(ctx.dst_crs, x_coord, y_coord);
        if !lon.is_finite() || !lat.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let elev = match ctx.dem {
            Some(d) => d.sample_lonlat(lon, lat).unwrap_or(resolved.base_height),
            None => resolved.base_height,
        };
        return resolved
            .model
            .forward_to_ifd_uv(lon, lat, elev, ctx.rpc_scale_x, ctx.rpc_scale_y);
    }
    let (sx, sy) = dst_to_src_crs(ctx.dst_crs, ctx.src_crs, ctx.lon_domain, x_coord, y_coord);
    if sx.is_finite() && sy.is_finite() {
        let (col, row) = match ctx.gcp_poly {
            Some(poly) => poly.crs_to_pixel(sx, sy),
            None => ctx.crs_to_pixel.forward(sx, sy),
        };
        (col - 0.5, row - 0.5)
    } else {
        (f64::NAN, f64::NAN)
    }
}

#[cfg(feature = "vector")]
#[inline]
fn unit_square_overlap_area(ring: &[[f64; 2]]) -> f64 {
    let clipped = cogzilla_kernel::vector::sutherland_hodgman_clip_ring(ring, 0., 0., 1., 1.);
    0.5 * cogzilla_kernel::vector::shoelace_2x_f64(&clipped).abs()
}

#[cfg(not(feature = "vector"))]
fn unit_square_overlap_area(ring: &[[f64; 2]]) -> f64 {
    let mut poly: Vec<[f64; 2]> = ring.to_vec();
    let clip_axis = |pts: &[[f64; 2]],
                     inside: &dyn Fn([f64; 2]) -> bool,
                     intersect: &dyn Fn([f64; 2], [f64; 2]) -> [f64; 2]|
     -> Vec<[f64; 2]> {
        if pts.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(pts.len() + 1);
        let mut prev = *pts.last().unwrap_or(&pts[0]);
        let mut prev_in = inside(prev);
        for &curr in pts {
            let curr_in = inside(curr);
            if curr_in {
                if !prev_in {
                    out.push(intersect(prev, curr));
                }
                out.push(curr);
            } else if prev_in {
                out.push(intersect(prev, curr));
            }
            prev = curr;
            prev_in = curr_in;
        }
        out
    };
    let lerp =
        |a: [f64; 2], b: [f64; 2], t: f64| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
    poly = clip_axis(&poly, &|p| p[0] >= 0.0, &|a, b| {
        lerp(a, b, (0.0 - a[0]) / (b[0] - a[0]))
    });
    poly = clip_axis(&poly, &|p| p[0] <= 1.0, &|a, b| {
        lerp(a, b, (1.0 - a[0]) / (b[0] - a[0]))
    });
    poly = clip_axis(&poly, &|p| p[1] >= 0.0, &|a, b| {
        lerp(a, b, (0.0 - a[1]) / (b[1] - a[1]))
    });
    poly = clip_axis(&poly, &|p| p[1] <= 1.0, &|a, b| {
        lerp(a, b, (1.0 - a[1]) / (b[1] - a[1]))
    });
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum.abs()
}

/// Transform the original map rectangle. Its WGS84 envelope is only for
/// intersection checks and would inflate bounds between projected CRSs.
pub fn map_output_bbox(
    raw: [f64; 4],
    src: Option<&CrsModel>,
    dst: &CrsModel,
) -> Result<[f64; 4], TilerError> {
    let wgs = CrsModel::WGS84;
    let src = src.unwrap_or(&wgs);
    let bounds = if src == dst {
        raw
    } else if src.is_wgs84_degrees() {
        reproject_wgs84_bounds(raw, dst)?
    } else if dst.is_wgs84_degrees() {
        bbox_to_wgs84(raw, Some(src))?
    } else {
        cogzilla_proj::transform_extent_direct(Bounds::from_array(raw), src, dst)
            .ok_or_else(|| TilerError::BadRequest("cannot project map bounds".into()))?
            .to_array()
    };
    normalize_render_bbox(bounds, dst)
}

/// Project `native_bounds` directly between projected CRSs when both `native_crs` and `dst_crs`
/// are non-geographic, falling back to `reproject_wgs84_bounds(wgs84_bounds, dst_crs)` otherwise,
/// and normalizing the output bounds in `dst_crs`.
pub fn map_projected_bounds_or_wgs84(
    native_bounds: [f64; 4],
    native_crs: &CrsModel,
    wgs84_bounds: [f64; 4],
    dst_crs: &CrsModel,
) -> Result<[f64; 4], TilerError> {
    if native_crs == dst_crs {
        return normalize_render_bbox(native_bounds, dst_crs);
    }
    if !native_crs.is_geographic()
        && !dst_crs.is_geographic()
        && let Ok(direct) = map_output_bbox(native_bounds, Some(native_crs), dst_crs)
    {
        return Ok(direct);
    }
    normalize_render_bbox(reproject_wgs84_bounds(wgs84_bounds, dst_crs)?, dst_crs)
}

/// Attach computed `statistics` onto a GeoJSON `Feature` or wrap a bare Geometry in a `Feature`.
pub fn attach_feature_statistics(
    mut geojson: serde_json::Value,
    stats: serde_json::Value,
) -> serde_json::Value {
    if geojson.get("type").and_then(|v| v.as_str()) == Some("Feature") {
        if let Some(props) = geojson
            .get_mut("properties")
            .and_then(|v| v.as_object_mut())
        {
            props.insert("statistics".into(), stats);
        } else if let Some(obj) = geojson.as_object_mut() {
            obj.insert(
                "properties".into(),
                serde_json::json!({"statistics": stats}),
            );
        }
        geojson
    } else {
        serde_json::json!({
            "type": "Feature",
            "geometry": geojson,
            "properties": { "statistics": stats },
        })
    }
}

#[cfg(test)]
mod tests;
