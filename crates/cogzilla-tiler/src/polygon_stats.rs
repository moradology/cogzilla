//! [`DatasetReader`]-generic polygon zonal statistics (catalog-independent).

use cogzilla_proj::CrsModel;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::compute_exact_grid_polygon_stats_in_crs;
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
    if let (Some(crs), Some(a)) = (info.crs, info.native_affine)
        && a.b == 0.
        && a.d == 0.
    {
        return Ok(Some(GeoBox::new(crs, a, info.width, info.height)?));
    }
    // Readers without an axis-aligned affine expose only an approximate WGS84 grid.
    Ok(Some(GeoBox::from_bbox(
        info.bounds_wgs84,
        CrsModel::WGS84,
        info.width,
        info.height,
    )?))
}

// Round outwards on the reference lattice, allowing for projection noise at cell edges.
// The lattice may extend beyond the reference scene for multi-scene reads.
fn cell_span(lo: f64, hi: f64, origin: f64, step: f64) -> (f64, f64, u32) {
    let index = |x: f64| {
        let i = (x - origin) / step;
        if (i - i.round()).abs() < 1e-9 {
            i.round()
        } else {
            i
        }
    };
    let start = index(lo).floor();
    let end = index(hi).ceil().max(start + 1.);
    (
        origin + start * step,
        origin + end * step,
        (end - start) as u32,
    )
}

fn polygon_grid(grid: GeoBox, pm: &PolygonMask, cap: u32) -> Result<GeoBox, TilerError> {
    let [left, bottom, right, top] = pm
        .densified_bbox_in_crs(&grid.crs)
        .ok_or_else(|| TilerError::BadRequest("cannot project statistics geometry".into()))?;
    let a = grid.affine;
    let (x0, x1, w) = cell_span(left, right, a.c, a.a.abs());
    let (y0, y1, h) = cell_span(bottom, top, a.f, a.e.abs());
    let (w, h) = crate::plan::dims::max_size_dims(w, h, cap);
    Ok(GeoBox::from_bbox([x0, y0, x1, y1], grid.crs, w, h)?)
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
    } else if let Some(grid) = reader
        .stats_reference_grid(bbox_wgs84, &read_opts.ortho)
        .await?
    {
        polygon_grid(grid, pm, cap)?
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
    Ok(compute_exact_grid_polygon_stats_in_crs(
        &band_slices,
        geobox.bounds(),
        &geobox.crs,
        w as usize,
        h as usize,
        pm,
        stats_opts,
    )?)
}

#[cfg(test)]
mod tests;
