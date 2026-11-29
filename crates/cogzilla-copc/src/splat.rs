//! Point filtering, halo-padded raster splatting (`dsm`, `dtm`, `chm`, `intensity`, `density`),
//! small-radius IDW void interpolation (`w = 1 / r^2`), and direct spatial point sampling.

use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
use cogzilla_proj::CrsModel;
use cogzilla_proj::mercator::lonlat_deg_to_mercator;

use crate::CopcError;
use crate::laz::CopcPoint;

/// Rasterization / analytics mode for COPC point clouds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CopcMode {
    #[default]
    Dsm,
    Dtm,
    Chm,
    Intensity,
    Density,
}

impl CopcMode {
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dsm" => Some(Self::Dsm),
            "dtm" => Some(Self::Dtm),
            "chm" => Some(Self::Chm),
            "intensity" => Some(Self::Intensity),
            "density" => Some(Self::Density),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dsm => "dsm",
            Self::Dtm => "dtm",
            Self::Chm => "chm",
            Self::Intensity => "intensity",
            Self::Density => "density",
        }
    }

    /// Default bounded IDW void-fill radius in pixels.
    #[inline]
    pub fn default_max_fill_px(self) -> u32 {
        match self {
            Self::Dtm | Self::Chm => 4,
            Self::Dsm | Self::Intensity => 2,
            Self::Density => 0,
        }
    }

    pub fn band_description(self) -> &'static str {
        match self {
            Self::Dsm => "dsm_m",
            Self::Dtm => "dtm_m",
            Self::Chm => "chm_m",
            Self::Intensity => "intensity",
            Self::Density => "density_pts_per_m2",
        }
    }
}

/// Optional LAS return-number filter (`?return_filter=all|first|last|ground`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReturnFilter {
    #[default]
    All,
    First,
    Last,
    Ground,
}

impl ReturnFilter {
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Some(Self::All),
            "first" => Some(Self::First),
            "last" => Some(Self::Last),
            "ground" => Some(Self::Ground),
            _ => None,
        }
    }

    #[inline]
    pub fn matches(self, pt: &CopcPoint) -> bool {
        match self {
            Self::All => true,
            Self::First => pt.return_number == 1,
            Self::Last => pt.number_of_returns > 0 && pt.return_number == pt.number_of_returns,
            Self::Ground => pt.classification == 2,
        }
    }
}

/// 256-bit LAS 1.4 classification bitmask (`?classes=2,6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassMask {
    all: bool,
    bits: [u64; 4],
}

impl Default for ClassMask {
    fn default() -> Self {
        Self::ALL
    }
}

impl ClassMask {
    pub const ALL: Self = Self {
        all: true,
        bits: [u64::MAX; 4],
    };

    pub fn from_classes(classes: &[u8]) -> Self {
        let mut bits = [0u64; 4];
        for &c in classes {
            bits[(c >> 6) as usize] |= 1u64 << (c & 63);
        }
        Self { all: false, bits }
    }

    pub fn parse_csv(raw: &str) -> Result<Self, CopcError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CopcError::InvalidHeader(
                "classes filter must not be empty".into(),
            ));
        }
        let mut list = Vec::new();
        for tok in trimmed.split(',') {
            let t = tok.trim();
            let c: u8 = t.parse().map_err(|_| {
                CopcError::InvalidHeader(format!(
                    "invalid LAS classification '{t}' in classes= (expected 0..=255)"
                ))
            })?;
            list.push(c);
        }
        Ok(Self::from_classes(&list))
    }

    #[inline]
    pub fn is_all(self) -> bool {
        self.all
    }

    #[inline]
    pub fn matches(self, class: u8) -> bool {
        self.all || ((self.bits[(class >> 6) as usize] >> (class & 63)) & 1) != 0
    }
}

/// Options controlling point filtering and void interpolation during splatting.
#[derive(Debug, Clone, Copy)]
pub struct SplatOptions {
    pub mode: CopcMode,
    pub classes: Option<ClassMask>,
    pub return_filter: ReturnFilter,
    pub max_fill_px: u32,
    pub intensity_max: bool,
}

impl SplatOptions {
    pub fn new(mode: CopcMode) -> Self {
        Self {
            mode,
            classes: None,
            return_filter: ReturnFilter::All,
            max_fill_px: mode.default_max_fill_px(),
            intensity_max: false,
        }
    }
}

/// Target raster grid specification in `dst_crs` (already padded by `halo_px` on each side).
#[derive(Debug, Clone, Copy)]
pub struct SplatGridSpec {
    pub width: u32,
    pub height: u32,
    /// `[min_x, min_y, max_x, max_y]` in `dst_crs`.
    pub dst_bbox: [f64; 4],
    /// Coarse bounding box `[min_x, min_y, max_x, max_y]` in `src_crs` for fast pre-reprojection culling.
    pub src_cull_bbox: [f64; 4],
    /// Cell area in square metres (used for `mode=density`).
    pub cell_area_m2: f64,
}

#[inline]
fn same_crs_identity(src: &CrsModel, dst: &CrsModel) -> bool {
    std::ptr::eq(src, dst)
        || (src.is_wgs84_degrees() && dst.is_wgs84_degrees())
        || (src.is_web_mercator() && dst.is_web_mercator())
}

#[inline]
fn project_src_to_dst(src: &CrsModel, dst: &CrsModel, x: f64, y: f64) -> (f64, f64) {
    if same_crs_identity(src, dst) {
        return (x, y);
    }
    let (lon, lat) = if src.is_wgs84_degrees() {
        (x, y)
    } else {
        src.to_lonlat_deg(x, y)
    };
    if !lon.is_finite() || !lat.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if dst.is_wgs84_degrees() {
        (lon, lat)
    } else if matches!(dst, CrsModel::Epsg3857) {
        lonlat_deg_to_mercator(lon, lat)
    } else {
        dst.from_lonlat_deg(lon, lat)
    }
}

/// Splat decoded COPC chunks onto a regular `f32` grid in `dst_crs`, applying optional
/// small-radius IDW (`w = 1 / r^2`) void fill while preserving exterior `NaN`s.
pub fn splat_points_to_f32(
    chunks: &[&[CopcPoint]],
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
    grid: &SplatGridSpec,
    opts: &SplatOptions,
) -> Vec<f32> {
    let w = grid.width as usize;
    let h = grid.height as usize;
    let n = w.saturating_mul(h);
    if n == 0 {
        return Vec::new();
    }

    let dx = (grid.dst_bbox[2] - grid.dst_bbox[0]) / (w as f64);
    let dy = (grid.dst_bbox[3] - grid.dst_bbox[1]) / (h as f64);
    if !dx.is_finite() || dx <= 0.0 || !dy.is_finite() || dy <= 0.0 {
        return vec![f32::NAN; n];
    }
    let inv_dx = 1.0 / dx;
    let inv_dy = 1.0 / dy;
    let min_x = grid.dst_bbox[0];
    let max_y = grid.dst_bbox[3];

    let [cull_minx, cull_miny, cull_maxx, cull_maxy] = grid.src_cull_bbox;

    // Effective classification filter:
    // - For `Dtm`, default to ground class 2 when caller didn't supply `?classes=`.
    // - For `Chm`, DSM uses caller's `?classes=` (or all) while DTM uses ground class 2
    //   (or caller's `?classes=` if explicitly restricted and includes ground).
    let primary_mask = match opts.mode {
        CopcMode::Dtm => opts.classes.unwrap_or_else(|| ClassMask::from_classes(&[2])),
        _ => opts.classes.unwrap_or(ClassMask::ALL),
    };
    let dtm_mask = ClassMask::from_classes(&[2]);

    match opts.mode {
        CopcMode::Dsm | CopcMode::Dtm => {
            let take_max = opts.mode == CopcMode::Dsm;
            let mut out = vec![f32::NAN; n];
            for pts in chunks {
                for pt in *pts {
                    if !opts.return_filter.matches(pt) || !primary_mask.matches(pt.classification) {
                        continue;
                    }
                    if pt.x < cull_minx || pt.x > cull_maxx || pt.y < cull_miny || pt.y > cull_maxy
                    {
                        continue;
                    }
                    let (gx, gy) = project_src_to_dst(src_crs, dst_crs, pt.x, pt.y);
                    let col_f = ((gx - min_x) * inv_dx).floor();
                    let row_f = ((max_y - gy) * inv_dy).floor();
                    if col_f >= 0.0 && col_f < (w as f64) && row_f >= 0.0 && row_f < (h as f64) {
                        let idx = (row_f as usize) * w + (col_f as usize);
                        let z = pt.z_m as f32;
                        if z.is_finite() {
                            let cur = out[idx];
                            if cur.is_nan() || (take_max && z > cur) || (!take_max && z < cur) {
                                out[idx] = z;
                            }
                        }
                    }
                }
            }
            if opts.max_fill_px > 0 {
                idw_fill_in_place(&mut out, w, h, opts.max_fill_px);
            }
            out
        }
        CopcMode::Chm => {
            let mut dsm = vec![f32::NAN; n];
            let mut dtm = vec![f32::NAN; n];
            for pts in chunks {
                for pt in *pts {
                    if !opts.return_filter.matches(pt) {
                        continue;
                    }
                    if pt.x < cull_minx || pt.x > cull_maxx || pt.y < cull_miny || pt.y > cull_maxy
                    {
                        continue;
                    }
                    let is_dsm = primary_mask.matches(pt.classification);
                    let is_dtm = dtm_mask.matches(pt.classification);
                    if !is_dsm && !is_dtm {
                        continue;
                    }
                    let (gx, gy) = project_src_to_dst(src_crs, dst_crs, pt.x, pt.y);
                    let col_f = ((gx - min_x) * inv_dx).floor();
                    let row_f = ((max_y - gy) * inv_dy).floor();
                    if col_f >= 0.0 && col_f < (w as f64) && row_f >= 0.0 && row_f < (h as f64) {
                        let idx = (row_f as usize) * w + (col_f as usize);
                        let z = pt.z_m as f32;
                        if !z.is_finite() {
                            continue;
                        }
                        if is_dsm && (dsm[idx].is_nan() || z > dsm[idx]) {
                            dsm[idx] = z;
                        }
                        if is_dtm && (dtm[idx].is_nan() || z < dtm[idx]) {
                            dtm[idx] = z;
                        }
                    }
                }
            }
            let fill_r = opts.max_fill_px.max(1);
            idw_fill_in_place(&mut dtm, w, h, fill_r);
            let mut chm = vec![f32::NAN; n];
            for i in 0..n {
                let s = dsm[i];
                let t = dtm[i];
                if s.is_finite() && t.is_finite() {
                    chm[i] = (s - t).max(0.0);
                }
            }
            if opts.max_fill_px > 0 {
                idw_fill_in_place(&mut chm, w, h, opts.max_fill_px.min(2));
            }
            chm
        }
        CopcMode::Intensity => {
            let mut sum = vec![0.0f64; n];
            let mut cnt = vec![0u32; n];
            let mut max_v = vec![f32::NAN; n];
            for pts in chunks {
                for pt in *pts {
                    if !opts.return_filter.matches(pt) || !primary_mask.matches(pt.classification) {
                        continue;
                    }
                    if pt.x < cull_minx || pt.x > cull_maxx || pt.y < cull_miny || pt.y > cull_maxy
                    {
                        continue;
                    }
                    let (gx, gy) = project_src_to_dst(src_crs, dst_crs, pt.x, pt.y);
                    let col_f = ((gx - min_x) * inv_dx).floor();
                    let row_f = ((max_y - gy) * inv_dy).floor();
                    if col_f >= 0.0 && col_f < (w as f64) && row_f >= 0.0 && row_f < (h as f64) {
                        let idx = (row_f as usize) * w + (col_f as usize);
                        let val = f32::from(pt.intensity);
                        if opts.intensity_max {
                            if max_v[idx].is_nan() || val > max_v[idx] {
                                max_v[idx] = val;
                            }
                        } else {
                            sum[idx] += f64::from(pt.intensity);
                            cnt[idx] = cnt[idx].saturating_add(1);
                        }
                    }
                }
            }
            let mut out = if opts.intensity_max {
                max_v
            } else {
                let mut mean = vec![f32::NAN; n];
                for i in 0..n {
                    if cnt[i] > 0 {
                        mean[i] = (sum[i] / f64::from(cnt[i])) as f32;
                    }
                }
                mean
            };
            if opts.max_fill_px > 0 {
                idw_fill_in_place(&mut out, w, h, opts.max_fill_px);
            }
            out
        }
        CopcMode::Density => {
            let mut cnt = vec![0u32; n];
            for pts in chunks {
                for pt in *pts {
                    if !opts.return_filter.matches(pt) || !primary_mask.matches(pt.classification) {
                        continue;
                    }
                    if pt.x < cull_minx || pt.x > cull_maxx || pt.y < cull_miny || pt.y > cull_maxy
                    {
                        continue;
                    }
                    let (gx, gy) = project_src_to_dst(src_crs, dst_crs, pt.x, pt.y);
                    let col_f = ((gx - min_x) * inv_dx).floor();
                    let row_f = ((max_y - gy) * inv_dy).floor();
                    if col_f >= 0.0 && col_f < (w as f64) && row_f >= 0.0 && row_f < (h as f64) {
                        let idx = (row_f as usize) * w + (col_f as usize);
                        cnt[idx] = cnt[idx].saturating_add(1);
                    }
                }
            }
            let inv_area = if grid.cell_area_m2.is_finite() && grid.cell_area_m2 > 0.0 {
                1.0 / grid.cell_area_m2
            } else {
                1.0
            };
            let mut out = vec![f32::NAN; n];
            for i in 0..n {
                if cnt[i] > 0 {
                    out[i] = (f64::from(cnt[i]) * inv_area) as f32;
                }
            }
            out
        }
    }
}

/// Bounded small-radius inverse-distance-weighted (`w(r) = 1 / r^2`) void interpolation.
/// Only originally populated pixels contribute, so exterior voids beyond `max_fill_px` remain `NaN`.
pub fn idw_fill_in_place(grid: &mut [f32], width: usize, height: usize, max_fill_px: u32) {
    if max_fill_px == 0 || width == 0 || height == 0 || grid.len() != width * height {
        return;
    }
    let mut any_valid = false;
    let mut any_nan = false;
    for &v in grid.iter() {
        if v.is_finite() {
            any_valid = true;
        } else {
            any_nan = true;
        }
        if any_valid && any_nan {
            break;
        }
    }
    if !any_valid || !any_nan {
        return;
    }

    let r = max_fill_px as isize;
    let r2 = r * r;
    let mut offsets: Vec<(isize, isize, f64)> = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            let d2 = dx * dx + dy * dy;
            if d2 > 0 && d2 <= r2 {
                offsets.push((dx, dy, 1.0 / (d2 as f64)));
            }
        }
    }

    let src = grid.to_vec();
    for y in 0..height {
        let yi = y as isize;
        let row_off = y * width;
        for x in 0..width {
            if src[row_off + x].is_finite() {
                continue;
            }
            let xi = x as isize;
            let mut sum_wv = 0.0f64;
            let mut sum_w = 0.0f64;
            for &(dx, dy, w) in &offsets {
                let nx = xi + dx;
                let ny = yi + dy;
                if nx >= 0 && nx < (width as isize) && ny >= 0 && ny < (height as isize) {
                    let v = src[(ny as usize) * width + (nx as usize)];
                    if v.is_finite() {
                        sum_wv += w * f64::from(v);
                        sum_w += w;
                    }
                }
            }
            if sum_w > 0.0 {
                grid[row_off + x] = (sum_wv / sum_w) as f32;
            }
        }
    }
}

/// Package an `f32` grid into a [`DecodedBand`] with exact [`BlockStats`] for `BandSource::new`.
pub fn splat_points_to_band(grid: &[f32], width: u32, height: u32) -> DecodedBand {
    let n = (width as usize) * (height as usize);
    let mut slab = AlignedF32Slab::new_uninit(n);
    let dst = slab.as_mut_slice();
    dst.copy_from_slice(&grid[..n]);

    let mut any_valid = false;
    let mut any_nodata = false;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &v in dst.iter() {
        if v.is_finite() {
            any_valid = true;
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        } else {
            any_nodata = true;
        }
    }
    let stats = if !any_valid {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata: false,
            no_nodata: !any_nodata,
            min,
            max,
        }
    };
    DecodedBand {
        width,
        height,
        data: BandData::F32(slab),
        stats,
    }
}

/// Direct spatial point query in source CRS coordinates `(qx, qy)` over decoded chunks
/// within `search_radius_m` (used by `GET /copc/point` and `POST /copc/points`).
pub fn sample_point_value(
    chunks: &[&[CopcPoint]],
    qx: f64,
    qy: f64,
    search_radius_m: f64,
    opts: &SplatOptions,
) -> f64 {
    let r = search_radius_m.max(1e-6);
    let r2 = r * r;
    let primary_mask = match opts.mode {
        CopcMode::Dtm => opts.classes.unwrap_or_else(|| ClassMask::from_classes(&[2])),
        _ => opts.classes.unwrap_or(ClassMask::ALL),
    };
    let dtm_mask = ClassMask::from_classes(&[2]);

    match opts.mode {
        CopcMode::Dsm => {
            let mut best = f64::NEG_INFINITY;
            let mut found = false;
            for pts in chunks {
                for pt in *pts {
                    if !opts.return_filter.matches(pt) || !primary_mask.matches(pt.classification) {
                        continue;
                    }
                    let d2 = (pt.x - qx).powi(2) + (pt.y - qy).powi(2);
                    if d2 <= r2 && pt.z_m.is_finite() && (!found || pt.z_m > best) {
                        best = pt.z_m;
                        found = true;
                    }
                }
            }
            if found { best } else { f64::NAN }
        }
        CopcMode::Dtm => {
            let mut sum_wv = 0.0f64;
            let mut sum_w = 0.0f64;
            let mut exact_sum = 0.0f64;
            let mut exact_cnt = 0u64;
            for pts in chunks {
                for pt in *pts {
                    if !opts.return_filter.matches(pt) || !primary_mask.matches(pt.classification) {
                        continue;
                    }
                    let d2 = (pt.x - qx).powi(2) + (pt.y - qy).powi(2);
                    if d2 <= r2 && pt.z_m.is_finite() {
                        if d2 < 1e-12 {
                            exact_sum += pt.z_m;
                            exact_cnt += 1;
                        } else if exact_cnt == 0 {
                            let w = 1.0 / d2;
                            sum_wv += w * pt.z_m;
                            sum_w += w;
                        }
                    }
                }
            }
            if exact_cnt > 0 {
                exact_sum / (exact_cnt as f64)
            } else if sum_w > 0.0 {
                sum_wv / sum_w
            } else {
                f64::NAN
            }
        }
        CopcMode::Chm => {
            let mut dsm_best = f64::NEG_INFINITY;
            let mut dsm_found = false;
            let mut dtm_wv = 0.0f64;
            let mut dtm_w = 0.0f64;
            let mut dtm_exact: Option<f64> = None;
            for pts in chunks {
                for pt in *pts {
                    if !opts.return_filter.matches(pt) || !pt.z_m.is_finite() {
                        continue;
                    }
                    let d2 = (pt.x - qx).powi(2) + (pt.y - qy).powi(2);
                    if d2 > r2 {
                        continue;
                    }
                    if primary_mask.matches(pt.classification) && (!dsm_found || pt.z_m > dsm_best)
                    {
                        dsm_best = pt.z_m;
                        dsm_found = true;
                    }
                    if dtm_mask.matches(pt.classification) {
                        if d2 < 1e-12 {
                            dtm_exact = Some(pt.z_m);
                        } else if dtm_exact.is_none() {
                            let w = 1.0 / d2;
                            dtm_wv += w * pt.z_m;
                            dtm_w += w;
                        }
                    }
                }
            }
            let dtm_val = dtm_exact.or_else(|| (dtm_w > 0.0).then_some(dtm_wv / dtm_w));
            match (dsm_found, dtm_val) {
                (true, Some(t)) => (dsm_best - t).max(0.0),
                _ => f64::NAN,
            }
        }
        CopcMode::Intensity => {
            let mut sum_wv = 0.0f64;
            let mut sum_w = 0.0f64;
            let mut exact_sum = 0.0f64;
            let mut exact_cnt = 0u64;
            let mut max_v = f64::NEG_INFINITY;
            let mut found = false;
            for pts in chunks {
                for pt in *pts {
                    if !opts.return_filter.matches(pt) || !primary_mask.matches(pt.classification) {
                        continue;
                    }
                    let d2 = (pt.x - qx).powi(2) + (pt.y - qy).powi(2);
                    if d2 <= r2 {
                        let v = f64::from(pt.intensity);
                        if opts.intensity_max {
                            if !found || v > max_v {
                                max_v = v;
                                found = true;
                            }
                        } else if d2 < 1e-12 {
                            exact_sum += v;
                            exact_cnt += 1;
                        } else if exact_cnt == 0 {
                            let w = 1.0 / d2;
                            sum_wv += w * v;
                            sum_w += w;
                        }
                    }
                }
            }
            if opts.intensity_max {
                if found { max_v } else { f64::NAN }
            } else if exact_cnt > 0 {
                exact_sum / (exact_cnt as f64)
            } else if sum_w > 0.0 {
                sum_wv / sum_w
            } else {
                f64::NAN
            }
        }
        CopcMode::Density => {
            let mut count = 0u64;
            for pts in chunks {
                for pt in *pts {
                    if !opts.return_filter.matches(pt) || !primary_mask.matches(pt.classification) {
                        continue;
                    }
                    let d2 = (pt.x - qx).powi(2) + (pt.y - qy).powi(2);
                    if d2 <= r2 {
                        count += 1;
                    }
                }
            }
            if count == 0 {
                f64::NAN
            } else {
                (count as f64) / (std::f64::consts::PI * r2)
            }
        }
    }
}
