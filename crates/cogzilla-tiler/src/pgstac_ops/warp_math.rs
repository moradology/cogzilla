//! Pure GDAL-parity warp math, asset band selection, and pixel-selection limits.

use cogzilla_kernel::pixel_selection::{Fold, Sample, Selection};
use cogzilla_kernel::point_expr::Program;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;
use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use cogzilla_raster::SampleType;

use crate::error::TilerError;

/// The largest side of a `bbox` or `feature` image.
pub const MAX_PART_SIDE: u32 = 4096;

/// The most a `median` may hold of its scenes at once.
pub const MAX_HELD_BYTES: usize = 256 * 1024 * 1024;

/// The most a pixel selection may work in, beside the scenes it reads.
pub const MAX_WORKING_BYTES: usize = 512 * 1024 * 1024;

/// How far, in source pixels, a position drawn along a row of a picture may be from the exact one.
pub const PICTURE_TOLERANCE: f64 = 1.0 / 1024.0;

/// The size asked for a `bbox` or `feature` image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PartSize {
    /// `{width}x{height}` in the path.
    Exact(u32, u32),
    /// From the query string; whatever is missing follows the data's own resolution.
    Query { max_size: Option<u32>, width: Option<u32>, height: Option<u32> },
}

/// Output size of a part of a raster, by rio-tiler's rules. `res` is the raster's
/// resolution in the output coordinate system.
pub fn part_dims(size: PartSize, bbox: [f64; 4], res: f64) -> (u64, u64) {
    let native_w = ((bbox[2] - bbox[0]) / res).round().max(1.0);
    let native_h = ((bbox[3] - bbox[1]) / res).round().max(1.0);
    let ratio = native_h / native_w;
    let (w, h) = match size {
        PartSize::Exact(w, h) => (f64::from(w), f64::from(h)),
        PartSize::Query { width: Some(w), height: Some(h), .. } => (f64::from(w), f64::from(h)),
        PartSize::Query { width: Some(w), .. } => (f64::from(w), (f64::from(w) * ratio).ceil()),
        PartSize::Query { height: Some(h), .. } => ((f64::from(h) / ratio).ceil(), f64::from(h)),
        PartSize::Query { max_size: Some(m), .. } if native_w.max(native_h) >= f64::from(m) => {
            if ratio > 1.0 {
                ((f64::from(m) / ratio).ceil(), f64::from(m))
            } else {
                (f64::from(m), (f64::from(m) * ratio).ceil())
            }
        }
        PartSize::Query { .. } => (native_w, native_h),
    };
    (w.max(1.0) as u64, h.max(1.0) as u64)
}

/// One entry of `assets`: a name and, after a `|`, TiTiler's options for that asset.
#[derive(Debug, Clone, PartialEq)]
pub struct AssetSpec {
    pub name: String,
    /// `bidx=1,2`: the bands to take, counted from one.
    pub indexes: Option<Vec<u16>>,
    /// `expression=b1*2`: band math over this asset's own bands. It wins over `bidx`.
    pub expression: Option<String>,
}

/// What an asset gives to the stacked bands of an item.
#[derive(Debug)]
pub enum AssetBands {
    /// These of its bands, counted from zero.
    Pick(Vec<usize>),
    /// The results of band math over its own bands.
    Math(Program),
}

/// The bands an asset with `bands` bands contributes, and how TiTiler describes them.
pub fn asset_bands(spec: &AssetSpec, bands: usize, as_band: bool) -> Result<(AssetBands, Vec<String>), TilerError> {
    let (out, mut descriptions) = if let Some(expression) = &spec.expression {
        let program = Program::parse(expression, bands).map_err(TilerError::BadRequest)?;
        let descriptions: Vec<String> =
            program.sources().map(|part| format!("{}_{part}", spec.name)).collect();
        (AssetBands::Math(program), descriptions)
    } else {
        let picked: Vec<usize> = match &spec.indexes {
            None => (0..bands).collect(),
            Some(indexes) => indexes
                .iter()
                .map(|&i| {
                    usize::from(i).checked_sub(1).filter(|i| *i < bands).ok_or_else(|| {
                        let known: Vec<String> = (1..=bands).map(|b| b.to_string()).collect();
                        let tail = if bands == 1 { "," } else { "" };
                        TilerError::BadRequest(format!(
                            "band index {i} out of range (not in ({}{tail}))",
                            known.join(", ")
                        ))
                    })
                })
                .collect::<Result<_, _>>()?,
        };
        let descriptions = picked.iter().map(|i| format!("{}_b{}", spec.name, i + 1)).collect();
        (AssetBands::Pick(picked), descriptions)
    };
    if as_band {
        if descriptions.len() != 1 {
            return Err(TilerError::BadRequest(
                "Can't use `asset_as_band` for multibands asset".into(),
            ));
        }
        descriptions = vec![spec.name.clone()];
    }
    Ok((out, descriptions))
}

impl AssetBands {
    /// The contribution for whole planes, one per band of the asset.
    pub fn planes(&self, bands: &[Vec<f32>]) -> Vec<Vec<f64>> {
        match self {
            AssetBands::Pick(picked) => {
                picked.iter().map(|&i| bands[i].iter().map(|v| f64::from(*v)).collect()).collect()
            }
            AssetBands::Math(program) => {
                let len = bands.first().map_or(0, Vec::len);
                let mut out = vec![Vec::with_capacity(len); program.len()];
                let mut pixel = vec![0f64; bands.len()];
                for i in 0..len {
                    let mut any = false;
                    for (value, band) in pixel.iter_mut().zip(bands) {
                        *value = f64::from(band[i]);
                        any |= !band[i].is_nan();
                    }
                    for (part, plane) in out.iter_mut().enumerate() {
                        let v = if any { program.eval(part, &pixel) } else { f64::NAN };
                        plane.push(if v.is_finite() { v } else { f64::NAN });
                    }
                }
                out
            }
        }
    }

    /// `f64` twin of [`Self::planes`], preserving full precision for wide rasters.
    pub fn planes_f64(&self, bands: &[Vec<f64>]) -> Vec<Vec<f64>> {
        match self {
            AssetBands::Pick(picked) => picked.iter().map(|&i| bands[i].clone()).collect(),
            AssetBands::Math(program) => {
                let len = bands.first().map_or(0, Vec::len);
                let mut out = vec![Vec::with_capacity(len); program.len()];
                let mut pixel = vec![0f64; bands.len()];
                for i in 0..len {
                    let mut any = false;
                    for (value, band) in pixel.iter_mut().zip(bands) {
                        *value = band[i];
                        any |= !band[i].is_nan();
                    }
                    for (part, plane) in out.iter_mut().enumerate() {
                        let v = if any { program.eval(part, &pixel) } else { f64::NAN };
                        plane.push(if v.is_finite() { v } else { f64::NAN });
                    }
                }
                out
            }
        }
    }

    /// The contribution for one pixel, given every band of the asset there.
    pub fn pixel(&self, bands: &[f64], out: &mut Vec<f64>) {
        match self {
            AssetBands::Pick(picked) => out.extend(picked.iter().map(|&i| bands[i])),
            AssetBands::Math(program) => out.extend((0..program.len()).map(|part| {
                let v = program.eval(part, bands);
                if v.is_finite() { v } else { f64::NAN }
            })),
        }
    }
}

/// Band math over whole planes, in double precision; a result that is not a number is no data.
pub fn band_math(expression: &str, bands: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, TilerError> {
    let program = Program::parse(expression, bands.len()).map_err(TilerError::BadRequest)?;
    if !program.plain() {
        return Err(TilerError::BadRequest(format!(
            "expression '{expression}' is read on points and statistics; pictures and arrays take arithmetic and the functions of one argument"
        )));
    }
    let len = bands.first().map_or(0, Vec::len);
    let mut out = vec![vec![f32::NAN; len]; program.len()];
    let mut pixel = vec![0f64; bands.len()];
    for i in 0..len {
        let mut any = false;
        for (value, band) in pixel.iter_mut().zip(bands) {
            *value = f64::from(band[i]);
            any |= !band[i].is_nan();
        }
        if !any {
            continue;
        }
        for (part, plane) in out.iter_mut().enumerate() {
            let v = program.eval(part, &pixel);
            if v.is_finite() {
                plane[i] = cogzilla_kernel::band_math_nan_to_num(v as f32);
            }
        }
    }
    Ok(out)
}

/// `f64` twin of [`band_math`], preserving full double precision for wide rasters.
pub fn band_math_f64(expression: &str, bands: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, TilerError> {
    let program = Program::parse(expression, bands.len()).map_err(TilerError::BadRequest)?;
    if !program.plain() {
        return Err(TilerError::BadRequest(format!(
            "expression '{expression}' is read on points and statistics; pictures and arrays take arithmetic and the functions of one argument"
        )));
    }
    let len = bands.first().map_or(0, Vec::len);
    let mut out = vec![vec![f64::NAN; len]; program.len()];
    let mut pixel = vec![0f64; bands.len()];
    for i in 0..len {
        let mut any = false;
        for (value, band) in pixel.iter_mut().zip(bands) {
            *value = band[i];
            any |= !band[i].is_nan();
        }
        if !any {
            continue;
        }
        for (part, plane) in out.iter_mut().enumerate() {
            let v = program.eval(part, &pixel);
            if v.is_finite() {
                plane[i] = v;
            }
        }
    }
    Ok(out)
}

/// A fold for a pixel selection, refused before anything is read when holding every scene
/// or working through them would take too much.
pub fn fold_within_limits<T: Sample>(
    method: Selection,
    quality_expr: Option<&str>,
    scenes: usize,
    bands: usize,
    pixels: usize,
    of_a_tile: bool,
) -> Result<Fold<T>, TilerError> {
    fold_within_limits_with_score_bands(
        method,
        quality_expr,
        scenes,
        bands,
        bands,
        pixels,
        of_a_tile,
    )
}

/// Like [`fold_within_limits`], with a distinct `score_bands` count for `quality_expr`
/// when a top-level expression reduces or reshapes the raw input band stack.
pub fn fold_within_limits_with_score_bands<T: Sample>(
    method: Selection,
    quality_expr: Option<&str>,
    scenes: usize,
    bands: usize,
    score_bands: usize,
    pixels: usize,
    of_a_tile: bool,
) -> Result<Fold<T>, TilerError> {
    let name = method.name();
    if Fold::<T>::held_bytes(method, scenes, bands, pixels) > MAX_HELD_BYTES {
        return Err(TilerError::BadRequest(if of_a_tile {
            format!("{scenes} items are too many for pixel_selection={name} at this tile size; narrow the search or lower items_limit")
        } else {
            format!("{scenes} items are too many for pixel_selection={name} at this size; narrow the search, lower items_limit or pass max_size")
        }));
    }
    check_working_bytes(Fold::<T>::working_bytes(method, bands, pixels))?;
    Fold::try_new_with_score_bands(method, bands, score_bands, pixels, quality_expr)
        .map_err(|e| TilerError::BadRequest(e.to_string()))
}

pub fn check_working_bytes(bytes: usize) -> Result<(), TilerError> {
    if bytes > MAX_WORKING_BYTES {
        return Err(TilerError::BadRequest(
            "the image is too large for this pixel_selection; pass max_size, or width and height".into(),
        ));
    }
    Ok(())
}

/// Whether samples of this kind can hold `named`.
pub fn nodata_fits(named: f64, kind: SampleType) -> bool {
    use SampleType as T;
    let within = |lo: f64, hi: f64| named >= lo && named <= hi;
    match kind {
        T::Uint8 => within(0.0, f64::from(u8::MAX)),
        T::Int8 => within(f64::from(i8::MIN), f64::from(i8::MAX)),
        T::Uint16 => within(0.0, f64::from(u16::MAX)),
        T::Int16 => within(f64::from(i16::MIN), f64::from(i16::MAX)),
        T::Uint32 => within(0.0, f64::from(u32::MAX)),
        T::Int32 => within(f64::from(i32::MIN), f64::from(i32::MAX)),
        _ => true,
    }
}

/// Whether the tile engine gathers too little of a raster for this method at this zoom.
pub fn engine_gathers_too_little(crs: &CrsModel, cog: &OpenedCog, resample: ResampleMode, zoom: u8) -> bool {
    if !matches!(
        resample,
        ResampleMode::Average | ResampleMode::Mode | ResampleMode::Gauss | ResampleMode::Rms | ResampleMode::Min
            | ResampleMode::Max | ResampleMode::Med | ResampleMode::Q1 | ResampleMode::Q3 | ResampleMode::Sum
    ) {
        return false;
    }
    let full = cog.index.full_res();
    let coarsest = cog.index.ifds.iter().map(|ifd| ifd.width).min().unwrap_or(full.width).max(1);
    let covered = warped_resolution(crs, cog, true).map(|res| res * f64::from(full.width) / f64::from(coarsest));
    let of_tile = 40_075_016.685_578_49 / (256.0 * f64::from(1u32 << u32::from(zoom).min(30)));
    covered.is_none_or(|covered| of_tile > 2.0 * covered)
}

/// A raster's resolution on a grid in `dst_crs`, as GDAL's warp works it out.
pub fn warped_resolution_crs(crs: &CrsModel, cog: &OpenedCog, dst_crs: &CrsModel) -> Option<f64> {
    let full = cog.index.full_res();
    let (w, h) = (f64::from(full.width), f64::from(full.height));
    let corner = |col: f64, row: f64| {
        let (x, y) = full.pixel_to_crs.forward(col, row);
        let (lon, lat) = crs.to_lonlat_deg(x, y);
        dst_crs.from_lonlat_deg(lon, lat)
    };
    let (ul, lr) = (corner(0.0, 0.0), corner(w, h));
    let res = (lr.0 - ul.0).hypot(lr.1 - ul.1) / w.hypot(h);
    (res.is_finite() && res > 0.0).then_some(res)
}

/// A raster's resolution on a grid in degrees, or in Web Mercator metres.
pub fn warped_resolution(crs: &CrsModel, cog: &OpenedCog, mercator: bool) -> Option<f64> {
    let dst = if mercator { CrsModel::Epsg3857 } else { CrsModel::Geographic };
    warped_resolution_crs(crs, cog, &dst)
}

/// GDAL's default grid for a raster warped to WGS84: where it starts and its pixel size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wgs84Grid {
    pub west: f64,
    pub north: f64,
    pub res: f64,
}

/// The corner of the raster's extent in WGS84 (or Web Mercator when `mercator` is true).
pub fn warped_grid(crs: &CrsModel, cog: &OpenedCog, mercator: bool) -> Option<Wgs84Grid> {
    let res = warped_resolution(crs, cog, mercator)?;
    let full = cog.index.full_res();
    let (w, h) = (f64::from(full.width), f64::from(full.height));
    let (mut west, mut north) = (f64::INFINITY, f64::NEG_INFINITY);
    let steps = ((w.min(h) / 50.0 + 0.5) as u32).clamp(20, 100);
    for i in 0..=steps {
        let f = f64::from(i) / f64::from(steps);
        for (col, row) in [(f * w, 0.0), (f * w, h), (0.0, f * h), (w, f * h)] {
            let (x, y) = full.pixel_to_crs.forward(col, row);
            let (lon, lat) = crs.to_lonlat_deg(x, y);
            let (across, up) = if mercator { lonlat_deg_to_mercator(lon, lat) } else { (lon, lat) };
            if across.is_finite() && up.is_finite() {
                west = west.min(across);
                north = north.max(up);
            }
        }
    }
    (west.is_finite() && north.is_finite()).then_some(Wgs84Grid { west, north, res })
}

impl Wgs84Grid {
    /// rio-tiler's `align_bounds_with_dataset`: the box grown outwards to whole pixels.
    ///
    /// Pixel indices within a small relative tolerance of an integer are snapped before
    /// `floor`/`ceil` so 1-ULP resolution drift (e.g. from platform `hypot`) does not add a
    /// spurious row or column.
    pub fn align(&self, [w, s, e, n]: [f64; 4]) -> [f64; 4] {
        let snap = |v: f64| {
            let r = v.round();
            if (v - r).abs() <= 1e-11 * r.abs().max(1.0) { r } else { v }
        };
        let col0 = snap((w - self.west) / self.res).floor();
        let col1 = snap((e - self.west) / self.res).ceil();
        let row0 = snap((self.north - n) / self.res).floor();
        let row1 = snap((self.north - s) / self.res).ceil();
        [
            self.west + col0 * self.res,
            self.north - row1 * self.res,
            self.west + col1 * self.res,
            self.north - row0 * self.res,
        ]
    }
}

/// The overview GDAL reads when a window of `native` pixels is asked for at `out` pixels.
pub fn gdal_overview_level(sizes: &[(u32, u32)], native: (u64, u64), out: (usize, usize)) -> usize {
    let Some(&(full_w, full_h)) = sizes.first() else {
        return 0;
    };
    let wanted = (native.0 as f64 / out.0.max(1) as f64).min(native.1 as f64 / out.1.max(1) as f64);
    let (mut best, mut best_factor) = (0usize, 0f64);
    for (level, &(w, h)) in sizes.iter().enumerate().skip(1) {
        let factor = (f64::from(full_w) / f64::from(w.max(1))).min(f64::from(full_h) / f64::from(h.max(1)));
        if factor < wanted * 1.2 && factor > best_factor {
            (best, best_factor) = (level, factor);
        }
    }
    best
}

/// GDAL's approximate transformer along one output row.
pub fn approx_scanline(exact: &impl Fn(usize) -> (f64, f64), out: &mut [(f64, f64)], tolerance: f64) {
    let mut todo = vec![(0usize, out.len())];
    while let Some((lo, hi)) = todo.pop() {
        let points = hi - lo;
        if points <= 5 {
            for (k, slot) in out[lo..hi].iter_mut().enumerate() {
                *slot = exact(lo + k);
            }
            continue;
        }
        let middle = (points - 1) / 2;
        let ((u0, v0), (um, vm), (u1, v1)) = (exact(lo), exact(lo + middle), exact(hi - 1));
        let span = (points - 1) as f64;
        let (du, dv) = ((u1 - u0) / span, (v1 - v0) / span);
        let error = (u0 + du * middle as f64 - um).abs() + (v0 + dv * middle as f64 - vm).abs();
        if error.is_finite() && error <= tolerance {
            for (k, slot) in out[lo..hi].iter_mut().enumerate() {
                *slot = (u0 + du * k as f64, v0 + dv * k as f64);
            }
        } else if error.is_finite() {
            todo.push((lo, lo + middle));
            todo.push((lo + middle, hi));
        } else {
            for (k, slot) in out[lo..hi].iter_mut().enumerate() {
                *slot = exact(lo + k);
            }
        }
    }
}

/// Quadratic scanline interpolation with quarter/three-quarter checks and jump detection.
pub fn curved_scanline(exact: &impl Fn(usize) -> (f64, f64), out: &mut [(f64, f64)], tolerance: f64) {
    if out.len() <= 9 {
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = exact(k);
        }
        return;
    }
    let end = out.len() - 1;
    let mut todo = vec![(0usize, end, exact(0), exact(end / 2), exact(end))];
    while let Some((lo, hi, p0, pm, p1)) = todo.pop() {
        let last = hi - lo;
        let middle = last / 2;
        if last < 9 {
            for k in 0..=last {
                out[lo + k] = if k == 0 {
                    p0
                } else if k == middle {
                    pm
                } else if k == last {
                    p1
                } else {
                    exact(lo + k)
                };
            }
            continue;
        }
        let (m, n) = (middle as f64, last as f64);
        let through = |p0: f64, pm: f64, p1: f64| {
            let c = ((p1 - p0) / n - (pm - p0) / m) / (n - m);
            (p0, (pm - p0) / m - c * m, c)
        };
        let (u, v) = (through(p0.0, pm.0, p1.0), through(p0.1, pm.1, p1.1));
        let at = |k: usize| {
            let x = k as f64;
            (u.0 + x * (u.1 + x * u.2), v.0 + x * (v.1 + x * v.2))
        };
        let (quarter, three_quarters) = (middle / 2, middle + (last - middle) / 2);
        let (q1, q3) = (exact(lo + quarter), exact(lo + three_quarters));
        let (first, second) = ((at(quarter).0 - q1.0, at(quarter).1 - q1.1), (at(three_quarters).0 - q3.0, at(three_quarters).1 - q3.1));
        let finite = (first.0 + first.1 + second.0 + second.1).is_finite();
        let error = first.0.abs().max(first.1.abs()).max(second.0.abs()).max(second.1.abs());
        let lopsided = (first.0 + second.0).abs().max((first.1 + second.1).abs());
        if finite && error <= tolerance && lopsided <= tolerance / 8.0 {
            for (k, slot) in out[lo..=hi].iter_mut().enumerate() {
                *slot = at(k);
            }
        } else if finite {
            todo.push((lo, lo + middle, p0, q1, pm));
            todo.push((lo + middle, hi, pm, q3, p1));
        } else {
            for (k, slot) in out[lo..=hi].iter_mut().enumerate() {
                *slot = exact(lo + k);
            }
        }
    }
}

/// Whether a position drawn along a picture's row is close enough to the edge of a source pixel.
pub fn near_pixel_edge(p: f64) -> bool {
    let part = p - p.floor();
    !(2.0 * PICTURE_TOLERANCE..=1.0 - 2.0 * PICTURE_TOLERANCE).contains(&part)
}

/// Where every column of one row of the grid reads from, a stretch of `block` columns at a time.
pub fn row_source_positions(exact: &impl Fn(usize) -> (f64, f64), block: usize, every_pixel: bool, out: &mut [(f64, f64)]) {
    let block = block.max(1);
    for (n, stretch) in out.chunks_mut(block).enumerate() {
        if every_pixel {
            curved_scanline(&|i| exact(n * block + i), stretch, PICTURE_TOLERANCE);
        } else {
            approx_scanline(&|i| exact(n * block + i), stretch, 0.125);
        }
    }
}

/// The source pixel `(col, row)` that a drawn position names in a level `width` x `height`.
#[inline]
pub fn source_cell(
    drawn: (f64, f64),
    (width, height): (u32, u32),
    every_pixel: bool,
    exact: impl FnOnce() -> (f64, f64),
) -> Option<(i32, i32)> {
    let (w, h) = (f64::from(width), f64::from(height));
    let inside = |u: f64, v: f64| u >= 0.0 && v >= 0.0 && u + 1e-10 <= w && v + 1e-10 <= h;
    let (mut u, mut v) = drawn;
    if (!inside(u, v) && u > -1.0 && v > -1.0 && u < w + 1.0 && v < h + 1.0)
        || (every_pixel && u.is_finite() && v.is_finite() && (near_pixel_edge(u) || near_pixel_edge(v)))
    {
        (u, v) = exact();
    }
    (u.is_finite() && v.is_finite() && inside(u, v)).then(|| {
        (((u + 1e-10).floor() as i32).min(width as i32 - 1), ((v + 1e-10).floor() as i32).min(height as i32 - 1))
    })
}

/// How GDAL goes about a warped read, which decides the pixels it takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WarpPath {
    Direct,
    Blocks,
}

/// Little-endian `f32` values as the renderer hands them over.
pub fn f32s(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect()
}

/// Little-endian `f64` values as the renderer hands them over.
pub fn f64s(raw: &[u8]) -> Vec<f64> {
    raw.as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c)).collect()
}

/// Planes read with a resampling that makes values between the raster's own, clamped to the raster's type.
pub fn in_raster_type(mut planes: Vec<Vec<f32>>, sample_type: SampleType, unscale: bool) -> Vec<Vec<f32>> {
    let range = sample_type.storable_range().map(|(lo, hi)| (lo as f32, hi as f32));
    if let (false, Some((low, high))) = (unscale, range) {
        for plane in &mut planes {
            for v in plane.iter_mut() {
                *v = v.round().clamp(low, high);
            }
        }
    }
    planes
}

/// `f64` twin of [`in_raster_type`], preserving full precision for wide integer rasters.
pub fn in_raster_type_f64(mut planes: Vec<Vec<f64>>, sample_type: SampleType, unscale: bool) -> Vec<Vec<f64>> {
    if let (false, Some((low, high))) = (unscale, sample_type.storable_range()) {
        for plane in &mut planes {
            for v in plane.iter_mut() {
                *v = v.round().clamp(low, high);
            }
        }
    }
    planes
}

/// A plane brought to another size by taking, for each pixel, the one its centre falls in.
pub fn resize_nearest<T: Copy>(plane: Vec<T>, (w, h): (usize, usize), (out_w, out_h): (usize, usize)) -> Vec<T> {
    if (w, h) == (out_w, out_h) {
        return plane;
    }
    let mut out = Vec::with_capacity(out_w * out_h);
    for j in 0..out_h {
        let row = ((j * 2 + 1) * h / (out_h * 2)).min(h - 1) * w;
        out.extend((0..out_w).map(|i| plane[row + ((i * 2 + 1) * w / (out_w * 2)).min(w - 1)]));
    }
    out
}

/// Reproject a posted GeoJSON Feature or FeatureCollection from Web Mercator metres to WGS84 degrees.
pub fn posted_geojson_3857_to_4326(body: &[u8]) -> Option<Vec<u8>> {
    use serde_json::{Value, json};
    fn turn(coordinates: &mut Value) {
        let Some(list) = coordinates.as_array_mut() else { return };
        match (list.first().and_then(Value::as_f64), list.get(1).and_then(Value::as_f64)) {
            (Some(x), Some(y)) => {
                let (lon, lat) = cogzilla_proj::mercator_to_lonlat_deg(x, y);
                (list[0], list[1]) = (json!(lon), json!(lat));
            }
            _ => list.iter_mut().for_each(turn),
        }
    }
    fn geometry(of: &mut Value) {
        if let Some(members) = of.get_mut("geometries").and_then(Value::as_array_mut) {
            members.iter_mut().for_each(geometry);
        }
        if let Some(coordinates) = of.get_mut("coordinates") {
            turn(coordinates);
        }
    }
    let mut doc = serde_json::from_slice::<Value>(body).ok()?;
    match doc.get_mut("features").and_then(Value::as_array_mut) {
        Some(features) => features.iter_mut().filter_map(|f| f.get_mut("geometry")).for_each(geometry),
        None => {
            if let Some(g) = doc.get_mut("geometry") {
                geometry(g);
            }
        }
    }
    serde_json::to_vec(&doc).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f64_warp_math_preserves_uint32_int32_float64_precision_1281() {
        let u32_plane = vec![0.0, 4_294_967_295.0, 16_777_217.0, 4_294_967_294.0, 2_147_483_647.0];
        let clamped = in_raster_type_f64(vec![u32_plane.clone()], SampleType::Uint32, false);
        assert_eq!(clamped[0], u32_plane);

        let i32_plane = vec![16_777_217.0, 2_147_483_646.0, -16_777_217.0, -2_147_483_647.0];
        let clamped_i32 = in_raster_type_f64(vec![i32_plane.clone()], SampleType::Int32, false);
        assert_eq!(clamped_i32[0], i32_plane);

        let f64_plane = vec![-1e300, 1e300, 0.6, 1.000_000_000_000_000_2];
        let clamped_f64 = in_raster_type_f64(vec![f64_plane.clone()], SampleType::Float64, false);
        assert_eq!(
            clamped_f64[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            f64_plane.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let resized = resize_nearest(f64_plane.clone(), (2, 2), (2, 2));
        assert_eq!(
            resized.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            f64_plane.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let picked = AssetBands::Pick(vec![0]).planes_f64(std::slice::from_ref(&u32_plane));
        assert_eq!(picked[0], u32_plane);
    }

    #[test]
    fn wgs84_grid_align_snaps_glibc_hypot_rounding_2034() {
        let grid = Wgs84Grid { west: 0.0, north: 6.4, res: 0.099_999_999_999_999_99 };
        let aligned = grid.align([0.0, 0.0, 9.6, 6.4]);
        let own = PartSize::Query { max_size: None, width: None, height: None };
        assert_eq!(part_dims(own, aligned, grid.res), (96, 64));
        assert!(aligned[0].abs() < 1e-12, "west drifted: {}", aligned[0]);
        assert!(aligned[1].abs() < 1e-12, "south drifted to extra row: {}", aligned[1]);
        assert!((aligned[2] - 9.6).abs() < 1e-12, "east drifted: {}", aligned[2]);
        assert!((aligned[3] - 6.4).abs() < 1e-12, "north drifted: {}", aligned[3]);
    }

    #[test]
    fn wgs84_grid_align_snaps_near_integer_floor_and_ceil_drift() {
        let grid = Wgs84Grid { west: -120.0, north: 40.0, res: 0.1 };
        let eps = 1e-14;
        // West and north nudged outward by a few ULPs (floor boundary); east and south nudged
        // outward by a few ULPs (ceil boundary). None should add a spurious pixel.
        let aligned = grid.align([
            -119.5 - eps,
            39.0 - eps,
            -118.0 + eps,
            39.8 + eps,
        ]);
        assert!((aligned[0] - -119.5).abs() < 1e-12, "west: {}", aligned[0]);
        assert!((aligned[1] - 39.0).abs() < 1e-12, "south: {}", aligned[1]);
        assert!((aligned[2] - -118.0).abs() < 1e-12, "east: {}", aligned[2]);
        assert!((aligned[3] - 39.8).abs() < 1e-12, "north: {}", aligned[3]);

        // Large pixel indices (~1e6) with 1-ULP drift still snap cleanly.
        let big = Wgs84Grid { west: 0.0, north: 1_000_000.0, res: 1.0 - f64::EPSILON };
        let big_aligned = big.align([0.0, 0.0, 1_000_000.0, 1_000_000.0]);
        let own = PartSize::Query { max_size: None, width: None, height: None };
        assert_eq!(part_dims(own, big_aligned, big.res), (1_000_000, 1_000_000));
    }

    #[test]
    fn wgs84_grid_align_grows_genuinely_fractional_bounds_outward() {
        let grid = Wgs84Grid { west: 0.0, north: 10.0, res: 0.5 };
        // 0.01 px (= 0.005 deg) past every edge must still expand outward by one whole pixel.
        let delta = 0.01 * grid.res;
        let aligned = grid.align([1.0 - delta, 8.0 - delta, 2.0 + delta, 9.0 + delta]);
        assert_eq!(aligned, [0.5, 7.5, 2.5, 9.5]);

        // Non-finite inputs do not panic or turn into spurious finite values.
        let nan_aligned = grid.align([f64::NAN, 8.0, f64::INFINITY, f64::NEG_INFINITY]);
        assert!(nan_aligned[0].is_nan());
        assert_eq!(nan_aligned[1], 8.0);
        assert!(nan_aligned[2].is_infinite());
        assert!(nan_aligned[3].is_infinite());
    }
}
