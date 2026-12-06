//! CRS parsing, bounding-box reprojection, and tile-footprint intersection helpers.

use cogzilla_proj::{CrsModel, TileCoord, mercator_to_lonlat_deg, tile_bounds_3857};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;

pub use cogzilla_zonal::parse_coord_crs_with_epsg;

/// Compute the buffered WebMercator (EPSG:3857) bounding box for tile `(z, x, y)`.
pub fn web_mercator_buffered_3857_bbox(
    z: u8,
    x: u32,
    y: u32,
    buffer: f32,
    tile_size: u32,
) -> [f64; 4] {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(TileCoord { z, x, y });
    let pad_x = (max_x - min_x) * (buffer as f64 / tile_size as f64);
    let pad_y = (max_y - min_y) * (buffer as f64 / tile_size as f64);
    [min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y]
}

pub fn dataset_native_crs_and_bounds_with_ortho<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<(CrsModel, Option<u16>, [f64; 4]), TilerError> {
    if let Some(resolved) = crate::ortho::resolve_cog_rpc(cog, ortho)? {
        let full = cog.index.full_res();
        let rb = resolved.model.wgs84_bounds(full.width, full.height, resolved.base_height);
        return Ok((CrsModel::Geographic, Some(4326), rb));
    }
    let crs = tiler.get_or_build_crs(cog)?;
    let (native_epsg, native_bounds) = cog_native_epsg_and_bounds(cog);
    Ok((crs, native_epsg, native_bounds))
}

/// Transform a WGS84 `[min_lon, min_lat, max_lon, max_lat]` bbox into `dst` CRS by densifying
/// along the 4 edges plus an interior lattice so curved/limited-domain projections (e.g. UTM,
/// NZTM, LAEA on global COGs) preserve their full projected envelope.
pub fn reproject_wgs84_bounds(wgs84: [f64; 4], dst: &CrsModel) -> Result<[f64; 4], TilerError> {
    if !wgs84.iter().all(|v| v.is_finite()) {
        return Err(TilerError::BadRequest(
            "bounds could not be projected to target CRS".into(),
        ));
    }
    project_wgs84_bounds(wgs84, dst).ok_or_else(|| {
        TilerError::BadRequest("bounds could not be projected to target CRS".into())
    })
}

/// Shared core of [`reproject_wgs84_bounds`]; `None` when the envelope cannot be projected.
pub(crate) fn project_wgs84_bounds(wgs84: [f64; 4], dst: &CrsModel) -> Option<[f64; 4]> {
    if dst.is_wgs84_degrees() {
        return Some(wgs84);
    }
    let [w, mut s, e, mut n] = wgs84;
    if matches!(dst, CrsModel::TransverseMercator(_)) {
        const MAX_TM_LAT: f64 = 89.35;
        s = s.clamp(-MAX_TM_LAT, MAX_TM_LAT);
        n = n.clamp(-MAX_TM_LAT, MAX_TM_LAT);
        if s >= n {
            return None;
        }
    }
    let antimeridian = e < w;
    let crosses_180 = antimeridian || e > 180.0;
    let lon_span = if antimeridian { (e + 360.0) - w } else { e - w };
    let wrap_lon = |lo: f64| if lo > 180.0 { lo - 360.0 } else { lo };
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut accum = |lo: f64, la: f64| {
        let (x, y) = dst.from_lonlat_deg(lo, la);
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    };
    const SAMPLES: usize = 16;
    for i in 0..=SAMPLES {
        let t = i as f64 / SAMPLES as f64;
        let lon = wrap_lon(w + lon_span * t);
        let lat = s + (n - s) * t;
        accum(lon, s);
        accum(lon, n);
        accum(wrap_lon(w), lat);
        accum(wrap_lon(e), lat);
        if crosses_180 {
            accum(180.0, lat);
            accum(-180.0, lat);
        }
    }
    const INTERIOR: usize = 8;
    for iy in 1..INTERIOR {
        let lat = s + (n - s) * (iy as f64 / INTERIOR as f64);
        for ix in 1..INTERIOR {
            let lon = wrap_lon(w + lon_span * (ix as f64 / INTERIOR as f64));
            accum(lon, lat);
        }
    }
    if !min_x.is_finite() || min_x >= max_x || min_y >= max_y {
        return None;
    }
    Some([min_x, min_y, max_x, max_y])
}

/// Validate a target rendering bbox and unwrap antimeridian-crossing geographic bboxes (`w > e`)
/// into `[w, s, e + 360, n]` so aspect ratio, `ModelPixelScale`, and pixel stepping are positive.
pub fn normalize_render_bbox(
    mut bbox: [f64; 4],
    dst_crs: &CrsModel,
) -> Result<[f64; 4], TilerError> {
    if !bbox.iter().all(|v| v.is_finite()) || bbox[1] >= bbox[3] {
        return Err(TilerError::invalid_bbox(format!(
            "[{}, {}, {}, {}]",
            bbox[0], bbox[1], bbox[2], bbox[3]
        )));
    }
    if dst_crs.is_geographic() && bbox[0] > bbox[2] {
        bbox[2] += 360.0;
    }
    if bbox[0] >= bbox[2] {
        return Err(TilerError::invalid_bbox(format!(
            "[{}, {}, {}, {}]",
            bbox[0], bbox[1], bbox[2], bbox[3]
        )));
    }
    Ok(bbox)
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
    Some(gk.geographic_type.filter(|&c| c > 0 && c != 32767).unwrap_or(4326))
}

/// Return the COG's native `(standard_epsg_opt, [minx, miny, maxx, maxy])` in its own CRS.
pub fn cog_native_epsg_and_bounds(cog: &cogzilla_io::OpenedCog) -> (Option<u16>, [f64; 4]) {
    let full = cog.index.full_res();
    let epsg = cog_standard_epsg(&cog.index.geo_keys);
    let w = full.width as f64;
    let h = full.height as f64;
    let corners = [
        full.pixel_to_crs.forward(0.0, 0.0),
        full.pixel_to_crs.forward(w, 0.0),
        full.pixel_to_crs.forward(0.0, h),
        full.pixel_to_crs.forward(w, h),
    ];
    let min_x = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let max_x = corners.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max);
    let min_y = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
    let max_y = corners.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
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
        Some(CrsModel::Epsg3857) => mercator_to_lonlat_deg(x, y),
        Some(crs) => crs.to_lonlat_deg(x, y),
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
        return Err(TilerError::NotFound(format!(
            "point ({x}, {y}) is outside dataset bounds"
        )));
    }
    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Err(TilerError::NotFound(format!(
            "point ({x}, {y}) is outside dataset bounds"
        )));
    };
    Ok((norm_lon, lat))
}

pub fn bbox_to_wgs84(
    bbox: [f64; 4],
    coord_crs: Option<&CrsModel>,
) -> Result<[f64; 4], TilerError> {
    let Some(crs) = coord_crs else {
        return Ok(bbox);
    };
    if crs.is_wgs84_degrees() {
        return Ok(bbox);
    }
    if matches!(crs.unshifted(), CrsModel::Mollweide(_)) {
        return crs.wgs84_bounds_of_bbox(bbox).ok_or_else(|| {
            TilerError::NotFound(format!("bbox {bbox:?} is outside Mollweide projection domain"))
        });
    }
    unproject_bbox_to_wgs84(bbox, crs).ok_or_else(|| {
        TilerError::BadRequest("bbox coordinates could not be transformed to WGS84".into())
    })
}

/// Shared core of [`bbox_to_wgs84`]: 8-point edge sampling with longitude unwrapping plus pole
/// containment; `None` when no finite, non-degenerate envelope results.
pub(crate) fn unproject_bbox_to_wgs84(bbox: [f64; 4], crs: &CrsModel) -> Option<[f64; 4]> {
    if crs.is_wgs84_degrees() {
        return Some(bbox);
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
    let (center_lon, center_lat) = crs.to_lonlat_deg(mx, my);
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
        let (lo, la) = crs.to_lonlat_deg(x, y);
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
            crs,
            CrsModel::WorldMercator
                | CrsModel::CylindricalEqualArea(_)
                | CrsModel::EqualEarth(_)
        );
    if !is_line_pole {
        let (bx0, bx1) = (x0.min(x1), x0.max(x1));
        let (by0, by1) = (y0.min(y1), y0.max(y1));
        for pole_lat in [90.0_f64, -90.0_f64] {
            let (px, py) = crs.from_lonlat_deg(0.0, pole_lat);
            if px.is_finite()
                && py.is_finite()
                && px >= bx0
                && px <= bx1
                && py >= by0
                && py <= by1
            {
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
    let [aw, as_, ae, an] = a;
    let [bw, bs, be, bn] = b;
    if !(aw.is_finite()
        && as_.is_finite()
        && ae.is_finite()
        && an.is_finite()
        && bw.is_finite()
        && bs.is_finite()
        && be.is_finite()
        && bn.is_finite())
    {
        return false;
    }
    if an < bs || as_ > bn {
        return false;
    }
    let split_lon = |w: f64, e: f64| -> [(f64, f64); 2] {
        if e - w >= 360.0 {
            return [(-180.0, 180.0), (f64::NAN, f64::NAN)];
        }
        if w > e {
            [(w.clamp(-180.0, 180.0), 180.0), (-180.0, e.clamp(-180.0, 180.0))]
        } else if w < -180.0 && e <= -180.0 {
            [((w + 360.0).max(-180.0), (e + 360.0).min(180.0)), (f64::NAN, f64::NAN)]
        } else if w < -180.0 {
            [(-180.0, e.min(180.0)), ((w + 360.0).max(-180.0), 180.0)]
        } else if e > 180.0 && w >= 180.0 {
            [((w - 360.0).max(-180.0), (e - 360.0).min(180.0)), (f64::NAN, f64::NAN)]
        } else if e > 180.0 {
            [(w.max(-180.0), 180.0), (-180.0, (e - 360.0).min(180.0))]
        } else {
            [(w, e), (f64::NAN, f64::NAN)]
        }
    };
    let segs_a = split_lon(aw, ae);
    let segs_b = split_lon(bw, be);
    for (w1, e1) in segs_a {
        if !w1.is_finite() {
            continue;
        }
        for (w2, e2) in segs_b {
            if !w2.is_finite() {
                continue;
            }
            if e1 >= w2 && w1 <= e2 {
                return true;
            }
        }
    }
    false
}

/// Exact geometric test: returns `true` iff at least one point of the tile box `tb` in `dst_crs`
/// maps onto `[0..full.width, 0..full.height]` in `src_crs`, OR a corner/center of the dataset
/// maps inside `tb`. Failed / non-finite reprojections are treated as outside (never as inside).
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

    let dst_pt_in_src = |dx: f64, dy: f64| -> bool {
        let (sx, sy) = match dst_crs {
            CrsModel::Epsg3857 => src_crs.from_3857(dx, dy),
            CrsModel::Geographic => {
                let lon = if dx > 180.0 {
                    dx - 360.0
                } else if dx < -180.0 {
                    dx + 360.0
                } else {
                    dx
                };
                src_crs.from_lonlat_deg(lon, dy)
            }
            other => {
                let (lon, lat) = other.to_lonlat_deg(dx, dy);
                if lon.is_finite() && lat.is_finite() {
                    src_crs.from_lonlat_deg(lon, lat)
                } else {
                    return false;
                }
            }
        };
        if !sx.is_finite() || !sy.is_finite() {
            return false;
        }
        let sx = lon_domain.wrap_lon_into_domain(sx);
        let (col, row) = full.crs_to_pixel_pt(sx, sy);
        col.is_finite()
            && row.is_finite()
            && col >= -0.5
            && col <= wf + 0.5
            && row >= -0.5
            && row <= hf + 0.5
    };

    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    for (dx, dy) in [(cx, cy), (tx0, ty0), (tx1, ty0), (tx0, ty1), (tx1, ty1)] {
        if dst_pt_in_src(dx, dy) {
            return true;
        }
    }

    const STEPS: usize = 16;
    for i in 1..STEPS {
        let t = (i as f64) / (STEPS as f64);
        let x = tx0 + t * (tx1 - tx0);
        let y = ty0 + t * (ty1 - ty0);
        if dst_pt_in_src(x, ty0)
            || dst_pt_in_src(x, ty1)
            || dst_pt_in_src(tx0, y)
            || dst_pt_in_src(tx1, y)
        {
            return true;
        }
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
        let (lon, lat) = src_crs.to_lonlat_deg(sx, sy);
        if !lon.is_finite() || !lat.is_finite() {
            continue;
        }
        let (dx, dy) = dst_crs.from_lonlat_deg(lon, lat);
        if dx.is_finite() && dy.is_finite() && dx >= tx0 && dx <= tx1 && dy >= ty0 && dy <= ty1 {
            return true;
        }
    }
    false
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
                CrsModel::Epsg3857,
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
    let [cw, cs, ce, cn] = cog.cached_wgs84_bounds(|| {
        crs.wgs84_bounds(
            &full.pixel_to_crs,
            full.gcp_poly.as_deref(),
            full.width,
            full.height,
        )
    });
    if let Some(tms_def) = cogzilla_tms::lookup_tms(tms) {
        let Some(tb) = tms_def.tile_bounds(tile.z, tile.x, tile.y, buffer, tile_size) else {
            return Ok(false);
        };
        let dst_crs = tms_def.crs_model()?;
        if cw.is_finite() && cs.is_finite() && ce.is_finite() && cn.is_finite() {
            match dst_crs {
                CrsModel::Epsg3857 => {
                    let (lon0, lat0) = mercator_to_lonlat_deg(tb[0], tb[1]);
                    let (lon1, lat1) = mercator_to_lonlat_deg(tb[2], tb[3]);
                    let tw = [lon0.min(lon1), lat0.min(lat1), lon0.max(lon1), lat0.max(lat1)];
                    if !wgs84_bboxes_intersect(tw, [cw, cs, ce, cn]) {
                        return Ok(false);
                    }
                    if full.gcp_poly.is_none()
                        && full.pixel_to_crs.is_axis_aligned()
                        && (crs.is_web_mercator()
                            || crs.is_geographic()
                            || matches!(*crs, CrsModel::CylindricalEqualArea(_)))
                    {
                        return Ok(true);
                    }
                }
                CrsModel::Geographic => {
                    if !wgs84_bboxes_intersect(tb, [cw, cs, ce, cn]) {
                        return Ok(false);
                    }
                    if full.gcp_poly.is_none()
                        && full.pixel_to_crs.is_axis_aligned()
                        && (crs.is_web_mercator()
                            || crs.is_geographic()
                            || matches!(*crs, CrsModel::CylindricalEqualArea(_)))
                    {
                        return Ok(true);
                    }
                }
                _ => {}
            }
        }
        return Ok(tile_box_intersects_cog(&crs, full, &dst_crs, tb));
    }
    let tb = web_mercator_buffered_3857_bbox(tile.z, tile.x, tile.y, buffer, tile_size);
    if cw.is_finite() && cs.is_finite() && ce.is_finite() && cn.is_finite() {
        let (lon0, lat0) = mercator_to_lonlat_deg(tb[0], tb[1]);
        let (lon1, lat1) = mercator_to_lonlat_deg(tb[2], tb[3]);
        if !wgs84_bboxes_intersect(
            [lon0.min(lon1), lat0.min(lat1), lon0.max(lon1), lat0.max(lat1)],
            [cw, cs, ce, cn],
        ) {
            return Ok(false);
        }
    }
    Ok(tile_box_intersects_cog(&crs, full, &CrsModel::Epsg3857, tb))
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
    let dx = if dst_bbox[2] < dst_bbox[0]
        && dst_bbox[0].abs() <= 180.0
        && dst_bbox[2].abs() <= 180.0
    {
        (dst_bbox[2] + 360.0) - dst_bbox[0]
    } else {
        (dst_bbox[2] - dst_bbox[0]).abs()
    };
    let dy = (dst_bbox[3] - dst_bbox[1]).abs();

    if dx > 1e-12 && dy > 1e-12 && ifd.width > 0 && ifd.height > 0 && ifd.gcp_poly.is_none() {
        let (sx0, sy0) = ifd.pixel_to_crs.forward(0.0, 0.0);
        let (sx1, sy1) = ifd.pixel_to_crs.forward(ifd.width as f64, ifd.height as f64);
        let both_geographic = src_crs.is_geographic() && dst_crs.is_geographic();
        if both_geographic {
            let w_res = ifd.pixel_to_crs.a.hypot(ifd.pixel_to_crs.d);
            let h_res = ifd.pixel_to_crs.b.hypot(ifd.pixel_to_crs.e);
            if w_res.is_finite() && h_res.is_finite() && w_res > 0.0 && h_res > 0.0 {
                return (dx / w_res, dy / h_res);
            }
        }
        let (lon0, mut lat0) = src_crs.to_lonlat_deg(sx0, sy0);
        let (lon1, mut lat1) = src_crs.to_lonlat_deg(sx1, sy1);
        let mut eff_h = ifd.height as f64;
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
        let (dx0, dy0) = dst_crs.from_lonlat_deg(lon0, lat0);
        let (dx1, dy1) = dst_crs.from_lonlat_deg(lon1, lat1);
        if dx0.is_finite() && dy0.is_finite() && dx1.is_finite() && dy1.is_finite() {
            let src_diag_crs = (sx1 - sx0).hypot(sy1 - sy0);
            let same_crs = src_diag_crs > 0.0
                && (dx0 - sx0).hypot(dy0 - sy0) <= 1e-4 * src_diag_crs
                && (dx1 - sx1).hypot(dy1 - sy1) <= 1e-4 * src_diag_crs;
            if same_crs {
                let w_res = ifd.pixel_to_crs.a.hypot(ifd.pixel_to_crs.d);
                let h_res = ifd.pixel_to_crs.b.hypot(ifd.pixel_to_crs.e);
                if w_res.is_finite() && h_res.is_finite() && w_res > 0.0 && h_res > 0.0 {
                    return (dx / w_res, dy / h_res);
                }
            }
            let mut ddx = if src_crs.is_geographic() && dst_crs.is_web_mercator() {
                (sx1 - sx0) * (cogzilla_proj::ORIGIN_SHIFT / 180.0)
            } else {
                dx1 - dx0
            };
            if dst_crs.is_geographic() && ddx.abs() > 180.0 {
                let (lon_mid, _) = src_crs.to_lonlat_deg(0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1));
                if (lon_mid - 0.5 * (lon0 + lon1)).abs() > 90.0 {
                    ddx = if ddx > 0.0 { ddx - 360.0 } else { ddx + 360.0 };
                }
            }
            let ddy = dy1 - dy0;
            let px_diag = (ifd.width as f64).hypot(eff_h);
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
    let Some(crs_to_px) = ifd.pixel_to_crs.invert() else {
        return (1.0, 1.0);
    };
    let lon_domain = src_crs.lon_domain(&ifd.pixel_to_crs, ifd.width);
    for (lon, lat) in pts {
        let (sx, sy) = src_crs.from_lonlat_deg(lon, lat);
        let sx = lon_domain.wrap_lon_into_domain(sx);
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

/// Nearest cell for a centre-based coordinate, with ties going to the greater index.
pub(crate) fn nearest_cell(c: f64) -> i32 {
    let base = c.floor();
    (base as i32).saturating_add(i32::from(c - base >= 0.5))
}

pub(crate) fn footprint_cells(c: f64, scale: f64, size: i32) -> std::ops::Range<i32> {
    let center = c + 0.5;
    let half = 0.5 * scale.abs().max(1e-6);
    ((center - half).floor() as i32).clamp(0, size)..((center + half).ceil() as i32).clamp(0, size)
}

/// Destination pixel basis expressed in source pixel coordinates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PixelFootprint {
    col: (f64, f64),
    row: (f64, f64),
}

impl PixelFootprint {
    pub(crate) fn for_rotated_ifd(
        ifd: &cogzilla_tiff::IfdMeta,
        src: &CrsModel,
        dst: &CrsModel,
        bbox: [f64; 4],
        dx: f64,
        dy: f64,
    ) -> Option<Self> {
        if ifd.crs_to_pixel.is_axis_aligned() {
            return None;
        }
        let (x, y) = (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]));
        let basis = |dx: f64, dy: f64| {
            let (dx, dy) = if src == dst {
                (dx, dy)
            } else {
                let project = |x, y| dst_to_src_crs(dst, src, cogzilla_proj::LonDomain::NONE, x, y);
                let (sx, sy) = project(x, y);
                let (ex, ey) = project(x + dx, y + dy);
                let ex = if src.is_geographic() { cogzilla_proj::unwrap_lon_near(ex, sx) } else { ex };
                (ex - sx, ey - sy)
            };
            let a = &ifd.crs_to_pixel;
            (a.a * dx + a.b * dy, a.d * dx + a.e * dy)
        };
        let col = basis(dx, 0.0);
        let row = basis(0.0, -dy);
        [col.0, col.1, row.0, row.1].iter().all(|v| v.is_finite()).then_some(Self { col, row })
    }

    pub(crate) fn extent(self) -> (f64, f64) {
        (self.col.0.abs() + self.row.0.abs(), self.col.1.abs() + self.row.1.abs())
    }

    pub(crate) fn oblique(self) -> bool {
        (self.col.0 != 0.0 && self.col.1 != 0.0) || (self.row.0 != 0.0 && self.row.1 != 0.0)
    }

    fn cells(
        self,
        u: f64,
        v: f64,
        src: &cogzilla_kernel::BandSource<'_>,
    ) -> impl Iterator<Item = (i32, i32, f64)> {
        let (sx, sy) = self.extent();
        let cols = footprint_cells(u, sx, src.ifd_w());
        let rows = footprint_cells(v, sy, src.ifd_h());
        let corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
            .map(|(x, y)| [x * self.col.0 + y * self.row.0, x * self.col.1 + y * self.row.1]);
        rows.flat_map(move |row| {
            cols.clone().filter_map(move |col| {
                // Clip in cell-local coordinates to avoid cancellation at large raster offsets.
                let ring =
                    corners.map(|[x, y]| [x + (u - f64::from(col)) + 0.5, y + (v - f64::from(row)) + 0.5]);
                let clipped =
                    cogzilla_kernel::vector::mvt::sutherland_hodgman_clip_ring(&ring, 0., 0., 1., 1.);
                let area = 0.5 * cogzilla_kernel::vector::shoelace_2x_f64(&clipped).abs();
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
                    total = if mode == Rms { total.hypot(v * a.sqrt()) } else { total + v * a };
                    weight += a;
                }
                if mode == Rms { total / weight.sqrt() } else { total / weight }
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
                bins.into_iter().reduce(|a, b| if b.1 > a.1 { b } else { a }).map_or(f64::NAN, |bin| bin.0)
            }
            Med | Q1 | Q3 => {
                let mut values: Vec<_> = samples.map(|s| s.0).collect();
                values.sort_unstable_by(f64::total_cmp);
                let q = if mode == Q1 {
                    0.25
                } else if mode == Q3 {
                    0.75
                } else {
                    0.5
                };
                let pos = q * (values.len() - 1) as f64;
                let (lo, hi) = (values[pos.floor() as usize], values[pos.ceil() as usize]);
                if lo == hi { lo } else { lo * (1.0 - pos.fract()) + hi * pos.fract() }
            }
            _ => unreachable!("point kernel used with an area footprint"),
        }
    }
}

pub(crate) fn is_footprint_resample(resample: cogzilla_kernel::ResampleMode) -> bool {
    use cogzilla_kernel::ResampleMode;
    matches!(
        resample,
        ResampleMode::Average
            | ResampleMode::Mode
            | ResampleMode::Rms
            | ResampleMode::Min
            | ResampleMode::Max
            | ResampleMode::Med
            | ResampleMode::Q1
            | ResampleMode::Q3
            | ResampleMode::Sum
    )
}

/// Transform a destination CRS coordinate `(x, y)` into `src_crs`, wrapping longitude into `lon_domain`.
pub(crate) fn dst_to_src_crs(
    dst_crs: &CrsModel,
    src_crs: &CrsModel,
    lon_domain: cogzilla_proj::LonDomain,
    x: f64,
    y: f64,
) -> (f64, f64) {
    let (sx, sy) = match dst_crs {
        CrsModel::Epsg3857 => src_crs.from_3857(x, y),
        CrsModel::Geographic => {
            let lon = if x > 180.0 {
                x - 360.0
            } else if x < -180.0 {
                x + 360.0
            } else {
                x
            };
            src_crs.from_lonlat_deg(lon, y)
        }
        other => {
            let (lon, lat) = other.to_lonlat_deg(x, y);
            if lon.is_finite() && lat.is_finite() {
                src_crs.from_lonlat_deg(lon, lat)
            } else {
                (f64::NAN, f64::NAN)
            }
        }
    };
    (lon_domain.wrap_lon_into_domain(sx), sy)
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
            Some(poly) => cogzilla_proj::gcp_crs_to_pixel(poly, sx, sy),
            None => ctx.crs_to_pixel.forward(sx, sy),
        };
        (col - 0.5, row - 0.5)
    } else {
        (f64::NAN, f64::NAN)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use cogzilla_io::{MemoryByteStore, OpenedCog};
    use cogzilla_raster::Affine2D;

    use super::*;

    fn synthetic_utm_cog(id: u64) -> OpenedCog {
        let pixel_to_crs = Affine2D {
            a: 10.0,
            b: 0.0,
            c: 500_000.0,
            d: 0.0,
            e: -10.0,
            f: 4_500_000.0,
        };
        let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(256, 256)
            .bands(3)
            .pixel_to_crs(pixel_to_crs)
            .offsets_and_counts(vec![0u64], vec![256 * 256 * 3])
            .build();
        let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
            .epsg(32618)
            .build();
        OpenedCog::from_index(id, "mem://utm.tif", index)
    }

    #[test]
    fn cached_wgs84_bounds_computes_once_and_crs_arc_is_shared() {
        let cog = synthetic_utm_cog(42);
        let calls = AtomicUsize::new(0);
        let b1 = cog.cached_wgs84_bounds(|| {
            calls.fetch_add(1, Ordering::Relaxed);
            [-75.0, 40.0, -74.9, 40.1]
        });
        let b2 = cog.cached_wgs84_bounds(|| {
            calls.fetch_add(1, Ordering::Relaxed);
            [0.0, 0.0, 0.0, 0.0]
        });
        assert_eq!(b1, [-75.0, 40.0, -74.9, 40.1]);
        assert_eq!(b2, b1);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        let cog2 = synthetic_utm_cog(43);
        let tiler = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
        let crs1 = tiler.get_or_build_crs_arc(&cog2).unwrap();
        let crs2 = tiler.get_or_build_crs_arc(&cog2).unwrap();
        assert!(Arc::ptr_eq(&crs1, &crs2));

        let full = cog2.index.full_res();
        let expected = crs1.wgs84_bounds(&full.pixel_to_crs, None, full.width, full.height);
        assert_eq!(tiler.cached_wgs84_bounds(&cog2).unwrap(), expected);
        // Second call returns the exact cached bounds from OpenedCog's OnceLock.
        assert_eq!(tiler.cached_wgs84_bounds(&cog2).unwrap(), expected);
    }
}
