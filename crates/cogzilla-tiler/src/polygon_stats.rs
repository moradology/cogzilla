//! [`DatasetReader`]-generic polygon zonal statistics (catalog-independent).

use cogzilla_proj::CrsModel;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{
    GeomKind, GridDesc, Window, compute_exact_polygon_stats_on_grid, ec_grid, project_mask_to_grid,
};
pub use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::error::TilerError;
use crate::plan::ReadOpts;
use crate::reader::DatasetReader;

/// Estimate peak transient working memory (bytes) for [`compute_dataset_polygon_stats`]
/// after [`DatasetReader::read`] returns `buf`: the larger of the conversion peak
/// (`typed_buf + alpha + f32_planes`) and the exact-zonal peak (`f32_planes + eval_bytes`).
pub(crate) fn estimate_dataset_zonal_working_bytes(
    w: usize,
    h: usize,
    bands: usize,
    typed_sample_bytes: usize,
    area_weighted: bool,
) -> Option<u64> {
    let n = cogzilla_rt::checked_working_bytes(&[w, h])?;
    let bands = bands.max(1);
    let planes_bytes = cogzilla_rt::checked_working_bytes(&[w, h, bands, 4])?;
    let stats_peak = crate::work::exact_grid_stats_bytes(w, h, bands, area_weighted)?;
    let typed_bytes =
        cogzilla_rt::checked_working_bytes(&[w, h, bands, typed_sample_bytes.max(1)])?;
    let convert_peak = typed_bytes.checked_add(n)?.checked_add(planes_bytes)?;
    Some(convert_peak.max(stats_peak))
}

pub(crate) fn reference_grid(info: crate::DatasetInfo) -> Result<Option<GeoBox>, TilerError> {
    if info.width == 0 || info.height == 0 {
        return Ok(None);
    }
    if let (Some(crs), Some(a)) = (info.crs, info.native_affine) {
        return Ok(Some(GeoBox::new(crs, a, info.width, info.height)?));
    }
    // Readers without a native affine expose only an approximate WGS84 grid.
    Ok(Some(GeoBox::from_bbox(
        info.bounds_wgs84,
        CrsModel::WGS84,
        info.width,
        info.height,
    )?))
}

/// Extend the first lattice before exactcover clamps the polygon to its extent.
#[cfg(feature = "stac")]
pub(crate) fn union_reference_grid(
    first: Option<GeoBox>,
    bounds: [f64; 4],
) -> Result<Option<GeoBox>, TilerError> {
    let Some(grid) = first else { return Ok(None) };
    let invalid = || TilerError::BadRequest("union exceeds the reference pixel grid".into());
    let inv = grid.affine.invert().ok_or_else(invalid)?;
    // Project densified edges, then enclose all four corners even on rotated grids.
    let [mut west, south, mut east, north] = crate::geo::reproject_wgs84_bounds(bounds, &grid.crs)?;
    if grid.crs.is_geographic() {
        if east < west {
            east += 360.0;
        }
        if east - west < 360.0 {
            // Shift compact geographic bounds onto the longitude turn nearest the reference grid,
            // whether the input arrived wrapped (`west > east`) or already unwrapped (`east > 180`).
            let centre = grid
                .affine
                .forward(f64::from(grid.width) / 2.0, f64::from(grid.height) / 2.0)
                .0;
            let turn = ((centre - west.midpoint(east)) / 360.0).round() * 360.0;
            (west, east) = (west + turn, east + turn);
        }
    }
    let (mut left, mut top) = (0_f64, 0_f64);
    let (mut right, mut bottom) = (f64::from(grid.width), f64::from(grid.height));
    for x in [west, east] {
        for y in [south, north] {
            let (col, row) = inv.forward(x, y);
            if !col.is_finite() || !row.is_finite() {
                return Err(invalid());
            }
            left = left.min(col.floor());
            top = top.min(row.floor());
            right = right.max(col.ceil());
            bottom = bottom.max(row.ceil());
        }
    }
    let (width, height) = (right - left, bottom - top);
    if width > f64::from(u32::MAX) || height > f64::from(u32::MAX) {
        return Err(invalid());
    }
    let mut affine = grid.affine;
    (affine.c, affine.f) = affine.forward(left, top);
    Ok(Some(GeoBox::new(
        grid.crs,
        affine,
        width as u32,
        height as u32,
    )?))
}

fn polygon_window(grid: &GeoBox, pm: &PolygonMask) -> Result<Option<Window>, TilerError> {
    let desc = GridDesc {
        width: grid.width,
        height: grid.height,
        pixel_to_crs: grid.affine,
        gcp_poly: None,
    };
    let projected = project_mask_to_grid(pm, &grid.crs, &desc, grid.crs.is_geographic())?;
    let window = projected.window();
    if !grid.crs.is_geographic()
        || !projected.clipped_outside()
        || window.is_none_or(|w| w.width != grid.width as usize)
        || !pm.lines().is_empty()
        || !pm.points().is_empty()
    {
        return Ok(window);
    }

    // Only polygon masks take this seam path. Lines and points use the original window.
    // exactcover includes copies within half a pixel of the seam before clipping.
    // Shift the grid instead, with wrapping disabled, to clip each copy separately.
    let mut union: Option<Window> = None;
    for shift in [0., -360., 360.] {
        let mut shifted = desc;
        shifted.pixel_to_crs.c += shift;
        let Some(w) = project_mask_to_grid(pm, &grid.crs, &shifted, false)?.window() else {
            continue;
        };
        union = Some(match union {
            None => w,
            Some(prev) => {
                let col = prev.col0.min(w.col0);
                let row = prev.row0.min(w.row0);
                Window::new(
                    col,
                    row,
                    prev.col_end().max(w.col_end()) - col,
                    prev.row_end().max(w.row_end()) - row,
                )
            }
        });
    }
    Ok(union)
}

fn polygon_grid(grid: GeoBox, pm: &PolygonMask, cap: u32) -> Result<Option<GeoBox>, TilerError> {
    let Some(win) = polygon_window(&grid, pm)? else {
        return Ok(None);
    };
    let (cols, rows) = (win.width as u32, win.height as u32);
    let (w, h) = crate::plan::dims::max_size_dims(cols, rows, cap);
    let mut a = grid.affine;
    (a.c, a.f) = a.forward(win.col0 as f64, win.row0 as f64);
    // Scale each pixel basis vector independently, keeping the same four corners.
    let sx = f64::from(cols) / f64::from(w);
    let sy = f64::from(rows) / f64::from(h);
    a.a *= sx;
    a.d *= sx;
    a.b *= sy;
    a.e *= sy;
    Ok(Some(GeoBox::new(grid.crs, a, w, h)?))
}

pub(crate) fn selected_names(
    bands: &crate::BandSelection,
    info: crate::DatasetInfo,
) -> Result<Vec<String>, TilerError> {
    let (style, count, metas) =
        crate::reader::resolve_band_selection(bands, info.band_count, |_| Vec::new())?;
    if let Some(indices) = style.direct_band_indices() {
        return indices
            .iter()
            .map(|&b| {
                let idx = crate::plan::stack::Band0::from_1based(b, info.band_count)?;
                Ok(info
                    .band_descriptions
                    .get(idx.as_usize())
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| format!("b{b}")))
            })
            .collect();
    }
    if metas.is_empty() {
        return Ok((1..=count).map(|i| format!("b{i}")).collect());
    }
    Ok(metas.into_iter().map(|m| m.name).collect())
}

/// Insert the `area` / `length` fields of an empty zone of `kind` (`area: 0.0` for polygons,
/// `area: null` plus `length: 0.0` for lines, `area: null` for points).
pub(crate) fn insert_empty_geom_fields(
    kind: GeomKind,
    o: &mut serde_json::Map<String, serde_json::Value>,
) {
    match kind {
        GeomKind::Polygon => {
            o.insert("area".into(), serde_json::json!(0.0));
        }
        GeomKind::Line => {
            o.insert("area".into(), serde_json::Value::Null);
            o.insert("length".into(), serde_json::json!(0.0));
        }
        GeomKind::Point => {
            o.insert("area".into(), serde_json::Value::Null);
        }
    }
}

fn empty_stats(
    names: Vec<String>,
    pm: &PolygonMask,
    opts: &StatsOptions,
    exact: bool,
) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    for (i, name) in names.iter().enumerate() {
        let mut stats = cogzilla_zonal::compute_f32_band_stats(&[], name, opts);
        if exact && let Some(obj) = stats.as_object_mut() {
            insert_empty_geom_fields(pm.geom_kind(), obj);
        }
        out.insert(format!("b{}", i + 1), stats);
    }
    serde_json::Value::Object(out)
}

/// Compute zonal statistics for a single [`PolygonMask`] against any [`DatasetReader`] by reading
/// a [`GeoBox`] sized up to `max_size` and applying exact coverage-weighted polygon statistics.
pub async fn compute_dataset_polygon_stats<R: DatasetReader>(
    reader: &R,
    pm: &PolygonMask,
    bbox_wgs84: [f64; 4],
    max_size: u32,
    read_opts: &ReadOpts,
    stats_opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    compute_dataset_polygon_stats_with_mode(
        reader, pm, bbox_wgs84, max_size, read_opts, stats_opts, true,
    )
    .await
}

/// Like [`compute_dataset_polygon_stats`], selecting between exact sub-pixel coverage weighting
/// (`exact = true`) and pixel-center binary containment (`exact = false`) while sharing `GeoBox`
/// sizing, `reader.read`, working-memory reservation, and alpha masking.
pub async fn compute_dataset_polygon_stats_with_mode<R: DatasetReader>(
    reader: &R,
    pm: &PolygonMask,
    bbox_wgs84: [f64; 4],
    max_size: u32,
    read_opts: &ReadOpts,
    stats_opts: &StatsOptions,
    exact: bool,
) -> Result<serde_json::Value, TilerError> {
    let cap = crate::MaxSize::from_raw(max_size).capped(4096);
    let reference = reader
        .stats_reference_grid(bbox_wgs84, &read_opts.ortho)
        .await?;
    let window = if let Some(grid) = reference {
        let Some(window) = polygon_grid(grid, pm, cap)? else {
            // Only a geometric miss is empty. Propagate all actual reader failures.
            return Ok(empty_stats(
                reader.stats_band_names(bbox_wgs84, read_opts).await?,
                pm,
                stats_opts,
                exact,
            ));
        };
        Some(window)
    } else {
        None
    };
    let geobox = if stats_opts.width.is_some() || stats_opts.height.is_some() {
        let (w, h) = reader
            .native_stats_dims(
                bbox_wgs84,
                stats_opts.width,
                stats_opts.height,
                &read_opts.ortho,
            )
            .await?;
        GeoBox::from_bbox(bbox_wgs84, CrsModel::WGS84, w, h)?
    } else if let Some(window) = window {
        window
    } else {
        let (w, h) = if max_size == 0 {
            let (w, h) = reader
                .native_stats_dims(bbox_wgs84, None, None, &read_opts.ortho)
                .await?;
            crate::plan::dims::max_size_dims(w, h, cap)
        } else {
            crate::plan::dims::aspect_preserving_dims(bbox_wgs84, cap)
        };
        GeoBox::from_bbox(bbox_wgs84, CrsModel::WGS84, w, h)?
    };
    let (w, h) = (geobox.width, geobox.height);
    // Let `reader.read` admit its own I/O & decode buffers without holding a nested reservation
    // for downstream conversion/coverage buffers that do not exist yet (#1904).
    let buf = reader.read(&geobox, read_opts).await?;
    let sample_bytes = match &buf.storage {
        crate::buffer::RasterStorage::ContiguousChw { data, .. } => {
            data.sample_type().bytes_per_sample().max(1)
        }
        crate::buffer::RasterStorage::Heterogeneous(bands) => bands
            .iter()
            .map(|b| match b {
                crate::buffer::BandBuffer::Scalar(p) => p.sample_type().bytes_per_sample(),
                crate::buffer::BandBuffer::ComplexF32 { .. } => 8,
                crate::buffer::BandBuffer::ComplexF64 { .. } => 16,
            })
            .max()
            .unwrap_or(4)
            .max(1),
    };
    let mut work_lease = cogzilla_rt::WorkingMemoryLease::inert();
    if let Some(budget) = reader.working_mem() {
        crate::work::resize_lease_checked(
            budget,
            &mut work_lease,
            cogzilla_rt::WorkingMemorySite::StatisticsPolygonPlanes,
            estimate_dataset_zonal_working_bytes(
                buf.width(),
                buf.height(),
                buf.bands(),
                sample_bytes,
                stats_opts.area_weighted,
            ),
        )?;
    }
    let alpha = buf.mask.as_alpha_slice();
    let (mut planes, mut keys, mut names) = (
        Vec::with_capacity(buf.bands()),
        Vec::with_capacity(buf.bands()),
        Vec::with_capacity(buf.bands()),
    );
    for b in 0..buf.bands() {
        let mut p = buf
            .band_to_f32(b)
            .ok_or_else(|| TilerError::BadRequest(format!("missing band {b}")))?;
        if let Some(alpha) = alpha {
            for (v, &a) in p.iter_mut().zip(alpha) {
                if a == 0 {
                    *v = f32::NAN;
                }
            }
        }
        let key = format!("b{}", b + 1);
        let name = buf
            .band_meta
            .get(b)
            .map(|m| m.name.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| key.clone());
        planes.push(p);
        keys.push(key);
        names.push(name);
    }
    let n_bands = planes.len();
    drop(buf);
    if !exact {
        let (w_us, h_us) = (w as usize, h as usize);
        let mut center_inside = vec![false; w_us * h_us];
        for r in 0..h_us {
            for c in 0..w_us {
                let (x, y) = geobox.affine.forward(c as f64 + 0.5, r as f64 + 0.5);
                let (lon, lat) = crate::ortho::dst_xy_to_lonlat_deg(&geobox.crs, x, y);
                if pm.contains(lon, lat) {
                    center_inside[r * w_us + c] = true;
                }
            }
        }
        let mut out = serde_json::Map::new();
        for ((mut p, key), name) in planes.into_iter().zip(keys).zip(names) {
            for (v, &inside) in p.iter_mut().zip(&center_inside) {
                if !inside {
                    *v = f32::NAN;
                }
            }
            out.insert(
                key,
                cogzilla_zonal::compute_f32_band_stats(&p, &name, stats_opts),
            );
        }
        return Ok(serde_json::Value::Object(out));
    }
    let stats_peak = crate::work::exact_grid_stats_bytes(
        w as usize,
        h as usize,
        n_bands.max(1),
        stats_opts.area_weighted,
    )
    .unwrap_or(u64::MAX);
    work_lease.shrink_to(stats_peak);
    let band_slices: Vec<(&str, &str, &[f32])> = planes
        .iter()
        .enumerate()
        .map(|(i, p)| (keys[i].as_str(), names[i].as_str(), p.as_slice()))
        .collect();
    let grid = ec_grid(&geobox.affine, w, h, geobox.crs.is_geographic())?;
    Ok(compute_exact_polygon_stats_on_grid(
        &band_slices,
        &grid,
        &geobox.crs,
        pm,
        stats_opts,
    )?)
}

#[cfg(test)]
mod tests;
