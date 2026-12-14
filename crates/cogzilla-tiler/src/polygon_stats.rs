//! [`DatasetReader`]-generic polygon zonal statistics (catalog-independent).

use cogzilla_proj::CrsModel;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::compute_exact_grid_polygon_stats;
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
    let dim = max_size.clamp(16, 4096);
    let dx = (bbox_wgs84[2] - bbox_wgs84[0]).abs().max(1e-9);
    let dy = (bbox_wgs84[3] - bbox_wgs84[1]).abs().max(1e-9);
    let (w, h) = if max_size == 0 {
        let info = reader.try_info()?;
        let (w, h) = if info.width == 0 || info.height == 0 {
            crate::plan::dims::aspect_preserving_dims(bbox_wgs84, 4096)
        } else {
            crate::plan::dims::native_window_dims(
                bbox_wgs84,
                info.bounds_wgs84,
                info.width,
                info.height,
            )
        };
        crate::plan::dims::resolve_query_dims(w, h, stats_opts.width, stats_opts.height)
    } else if dx >= dy {
        (dim, ((dim as f64 * (dy / dx)).round() as u32).clamp(1, dim))
    } else {
        (((dim as f64 * (dx / dy)).round() as u32).clamp(1, dim), dim)
    };
    let geobox = GeoBox::from_bbox(bbox_wgs84, CrsModel::WGS84, w, h)?;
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
            let lat = bbox_wgs84[3] - (r as f64 + 0.5) * dy / (h as f64);
            for c in 0..w_us {
                let lon = bbox_wgs84[0] + (c as f64 + 0.5) * dx / (w as f64);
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
    Ok(compute_exact_grid_polygon_stats(
        &band_slices,
        bbox_wgs84,
        w as usize,
        h as usize,
        pm,
        stats_opts,
    )?)
}
