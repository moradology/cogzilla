//! [`DatasetReader`]-generic polygon zonal statistics (catalog-independent).

use cogzilla_proj::CrsModel;
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{
    GeomKind, GridDesc, HistDtype, Window, compute_exact_polygon_stats_on_grid, ec_grid,
    project_mask_to_grid,
};
pub use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::buffer::RasterBuffer;
use crate::error::TilerError;
use crate::plan::ReadOpts;
use crate::reader::DatasetReader;

/// Estimate peak transient working memory (bytes) for [`compute_dataset_polygon_stats`]
/// after [`DatasetReader::read`] returns `buf`: the larger of the conversion peak
/// (`typed_buf + alpha + planes`) and the exact-zonal peak (`planes + eval_bytes`), for planes of
/// `plane_sample_bytes` per sample.
pub(crate) fn estimate_dataset_zonal_working_bytes(
    w: usize,
    h: usize,
    bands: usize,
    typed_sample_bytes: usize,
    plane_sample_bytes: usize,
    area_weighted: bool,
) -> Option<u64> {
    let n = cogzilla_rt::checked_working_bytes(&[w, h])?;
    let bands = bands.max(1);
    let planes_bytes = cogzilla_rt::checked_working_bytes(&[w, h, bands, plane_sample_bytes])?;
    let stats_peak = zonal_stats_peak_bytes(w, h, bands, plane_sample_bytes, area_weighted)?;
    let typed_bytes =
        cogzilla_rt::checked_working_bytes(&[w, h, bands, typed_sample_bytes.max(1)])?;
    let convert_peak = typed_bytes.checked_add(n)?.checked_add(planes_bytes)?;
    Some(convert_peak.max(stats_peak))
}

/// Bytes held while the reducers run: every band plane and the exact-zonal scratch.
fn zonal_stats_peak_bytes(
    w: usize,
    h: usize,
    bands: usize,
    plane_sample_bytes: usize,
    area_weighted: bool,
) -> Option<u64> {
    cogzilla_rt::checked_working_bytes(&[w, h, bands, plane_sample_bytes])?
        .checked_add(crate::work::exact_zonal_eval_bytes(w, h, area_weighted)?)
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
        crate::reader::resolve_band_selection(bands, info.band_count, None, |_| Vec::new())?;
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
    // Reduce in `f64` if any band holds values that `f32` rounds or overflows (#3088).
    let wide = (0..buf.bands()).any(|b| {
        buf.band_slice(b)
            .is_some_and(|s| s.sample_type().needs_f64())
    });
    // WASM has room for one copy of the reducers, so there `f64` serves every type.
    let reduce_f64 = wide || cfg!(target_arch = "wasm32");
    let plane_bytes = if reduce_f64 { 8 } else { 4 };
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
                plane_bytes,
                stats_opts.area_weighted,
            ),
        )?;
    }
    let zone = ZoneOnGrid {
        geobox: &geobox,
        pm,
        opts: stats_opts.clone(),
        exact,
    };
    if reduce_f64 {
        zone.stats_f64(buf, work_lease, !wide)
    } else {
        zone.stats(
            buf,
            work_lease,
            RasterBuffer::band_to_f32,
            f32::NAN,
            |_| None,
            cogzilla_zonal::compute_f32_band_stats,
        )
    }
}

/// Round categories as the `f32` reducers do, so that `0.1` matches a sample of `0.1_f32`. A category
/// outside the range of `f32` matches nothing and stays as it is.
fn round_categories_to_f32(opts: &mut StatsOptions) {
    for c in opts.categories.iter_mut().flatten() {
        if c.abs() <= f64::from(f32::MAX) {
            *c = f64::from(*c as f32);
        }
    }
}

/// The bin edge precision that the `f32` reducers infer for a band, if it is not the `Float64` of
/// the `f64` reducers.
fn narrow_bin_dtype(plane: &[f64]) -> Option<HistDtype> {
    let inferred = HistDtype::infer(plane.iter().map(|&v| v as f32));
    (inferred == HistDtype::Float32).then_some(inferred)
}

struct ZoneOnGrid<'a> {
    geobox: &'a GeoBox,
    pm: &'a PolygonMask,
    opts: StatsOptions,
    exact: bool,
}

impl ZoneOnGrid<'_> {
    /// Whether the center of each pixel lies in the zone.
    fn centers_inside(&self) -> Vec<bool> {
        let (w, h) = (self.geobox.width, self.geobox.height);
        let mut inside = Vec::with_capacity(w as usize * h as usize);
        for r in 0..h {
            for c in 0..w {
                let (col, row) = (f64::from(c) + 0.5, f64::from(r) + 0.5);
                let (x, y) = self.geobox.affine.forward(col, row);
                let (lon, lat) = crate::ortho::dst_xy_to_lonlat_deg(&self.geobox.crs, x, y);
                inside.push(self.pm.contains(lon, lat));
            }
        }
        inside
    }

    /// Statistics of every band of `buf`, reduced as `f64`. `narrow` samples fit `f32`, and give
    /// what the `f32` reducers would.
    fn stats_f64(
        mut self,
        buf: RasterBuffer,
        work_lease: cogzilla_rt::WorkingMemoryLease,
        narrow: bool,
    ) -> Result<serde_json::Value, TilerError> {
        let infer = narrow && self.opts.hist_dtype.is_none();
        if narrow {
            round_categories_to_f32(&mut self.opts);
        }
        self.stats(
            buf,
            work_lease,
            RasterBuffer::band_to_f64,
            f64::NAN,
            if infer { narrow_bin_dtype } else { |_| None },
            cogzilla_zonal::compute_f64_band_stats,
        )
    }

    /// Statistics of every band of `buf`, reduced as `T`. `bin_dtype` gives the bin edge precision
    /// of a band's valid samples unless the caller chose one; `None` is that of the reducers.
    fn stats<T: cogzilla_zonal::Sample>(
        mut self,
        buf: RasterBuffer,
        mut work_lease: cogzilla_rt::WorkingMemoryLease,
        band_plane: fn(&RasterBuffer, usize) -> Option<Vec<T>>,
        nan: T,
        bin_dtype: fn(&[T]) -> Option<HistDtype>,
        dense_stats: fn(&[T], &str, &StatsOptions) -> serde_json::Value,
    ) -> Result<serde_json::Value, TilerError> {
        let alpha = buf.mask.as_alpha_slice();
        let n_bands = buf.bands();
        let mut planes = Vec::with_capacity(n_bands);
        for b in 0..n_bands {
            let mut p = band_plane(&buf, b)
                .ok_or_else(|| TilerError::BadRequest(format!("missing band {b}")))?;
            if let Some(alpha) = alpha {
                for (v, &a) in p.iter_mut().zip(alpha) {
                    if a == 0 {
                        *v = nan;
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
            planes.push((key, name, p));
        }
        drop(buf);
        let requested = self.opts.hist_dtype;
        if !self.exact {
            let inside = self.centers_inside();
            let mut out = serde_json::Map::new();
            for (key, name, mut p) in planes {
                for (v, &inside) in p.iter_mut().zip(&inside) {
                    if !inside {
                        *v = nan;
                    }
                }
                self.opts.hist_dtype = requested.or_else(|| bin_dtype(&p));
                out.insert(key, dense_stats(&p, &name, &self.opts));
            }
            return Ok(serde_json::Value::Object(out));
        }
        let (w, h) = (self.geobox.width, self.geobox.height);
        let stats_peak = zonal_stats_peak_bytes(
            w as usize,
            h as usize,
            n_bands.max(1),
            size_of::<T>(),
            self.opts.area_weighted,
        )
        .unwrap_or(u64::MAX);
        work_lease.shrink_to(stats_peak);
        let crs = &self.geobox.crs;
        let grid = ec_grid(&self.geobox.affine, w, h, crs.is_geographic())?;
        let bands: Vec<(&str, &str, &[T])> = planes
            .iter()
            .map(|(key, name, p)| (key.as_str(), name.as_str(), p.as_slice()))
            .collect();
        let mut out = serde_json::Map::new();
        let mut rest = bands.as_slice();
        // One pass over the zone serves each run of bands with the same bin edge precision.
        while let Some(&(_, _, first)) = rest.first() {
            self.opts.hist_dtype = requested.or_else(|| bin_dtype(first));
            let mut n = 1;
            while n < rest.len()
                && requested.or_else(|| bin_dtype(rest[n].2)) == self.opts.hist_dtype
            {
                n += 1;
            }
            let (run, tail) = rest.split_at(n);
            let mut stats =
                compute_exact_polygon_stats_on_grid(run, &grid, crs, self.pm, &self.opts)?;
            for &(key, ..) in run {
                out.insert(key.to_string(), stats[key].take());
            }
            rest = tail;
        }
        Ok(serde_json::Value::Object(out))
    }
}

#[cfg(test)]
mod tests;
