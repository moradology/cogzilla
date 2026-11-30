use super::*;

/// A raster's resolution on a grid in `dst_crs`, as GDAL's warp works it out:
/// the raster's diagonal there over its diagonal in pixels.
pub(super) fn warped_resolution_crs(crs: &CrsModel, cog: &cogzilla_io::OpenedCog, dst_crs: &CrsModel) -> Option<f64> {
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

/// A raster's resolution on a grid in degrees, or in Web Mercator metres, as GDAL's warp
/// works it out: the raster's diagonal there over its diagonal in pixels.
pub(super) fn warped_resolution(crs: &CrsModel, cog: &cogzilla_io::OpenedCog, mercator: bool) -> Option<f64> {
    let dst = if mercator { CrsModel::Epsg3857 } else { CrsModel::Geographic };
    warped_resolution_crs(crs, cog, &dst)
}

/// GDAL's default grid for a raster warped to WGS84: where it starts and its pixel size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Wgs84Grid {
    pub(super) west: f64,
    pub(super) north: f64,
    pub(super) res: f64,
}

/// The corner of the raster's extent in WGS84, from points along each edge as GDAL samples
/// them (one every fifty pixels, between twenty and a hundred steps), and the resolution
/// of [`wgs84_resolution`]. With `mercator` the same for a raster warped to Web Mercator:
/// the corner and the pixel size are then in metres.
pub(super) fn warped_grid(crs: &CrsModel, cog: &cogzilla_io::OpenedCog, mercator: bool) -> Option<Wgs84Grid> {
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
    pub(super) fn align(&self, [w, s, e, n]: [f64; 4]) -> [f64; 4] {
        let col0 = ((w - self.west) / self.res).floor();
        let col1 = ((e - self.west) / self.res).ceil();
        let row0 = ((self.north - n) / self.res).floor();
        let row1 = ((self.north - s) / self.res).ceil();
        [
            self.west + col0 * self.res,
            self.north - row1 * self.res,
            self.west + col1 * self.res,
            self.north - row0 * self.res,
        ]
    }
}

/// The overview GDAL reads when a window of `native` pixels is asked for at `out` pixels:
/// the most reduced one whose reduction stays under 1.2 times that of the less reduced
/// axis. `sizes` are the raster's levels, the full resolution first.
pub(super) fn gdal_overview_level(sizes: &[(u32, u32)], native: (u64, u64), out: (usize, usize)) -> usize {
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

/// GDAL's approximate transformer along one output row: the exact source position at the
/// two ends, a straight line between them when the middle is within an eighth of a pixel
/// of it, otherwise the same on each half. `exact` gives the position for a column.
pub(super) fn approx_scanline(exact: &impl Fn(usize) -> (f64, f64), out: &mut [(f64, f64)], tolerance: f64) {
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
            // Part of the row is outside the projection: no line to draw.
            for (k, slot) in out[lo..hi].iter_mut().enumerate() {
                *slot = exact(lo + k);
            }
        }
    }
}

/// A row of a picture: the exact source position at the two ends and the middle of a
/// stretch, and a curve through the three for the columns between. The curve is checked
/// against the exact position a quarter and three quarters of the way along, and the
/// stretch is halved until it passes. A straight line through the ends, which is what GDAL
/// draws, is off by the row's whole bend; the curve is off only by how that bend changes
/// along the row, which for a map projection is next to nothing, so a row costs a handful
/// of projections and still lands within a thousandth of a pixel. The two halves of a
/// stretch share its middle, and the columns it was checked at are their middles, so
/// halving costs each half only its own two checks.
pub(super) fn curved_scanline(exact: &impl Fn(usize) -> (f64, f64), out: &mut [(f64, f64)], tolerance: f64) {
    // Nine columns or fewer are worked out one by one.
    if out.len() <= 9 {
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = exact(k);
        }
        return;
    }
    let end = out.len() - 1;
    // A stretch is its first and last column and the exact positions at those two and at
    // the column midway.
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
        // The curve through the three, as `a + b x + c x^2` at column `x` of the stretch,
        // worked out once so that a column costs two multiplications a coordinate.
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
        // How far the curve is from the exact position at the two columns it is checked at.
        let (quarter, three_quarters) = (middle / 2, middle + (last - middle) / 2);
        let (q1, q3) = (exact(lo + quarter), exact(lo + three_quarters));
        let (first, second) = ((at(quarter).0 - q1.0, at(quarter).1 - q1.1), (at(three_quarters).0 - q3.0, at(three_quarters).1 - q3.1));
        // Any of the five positions outside the projection leaves one of these not a number.
        let finite = (first.0 + first.1 + second.0 + second.1).is_finite();
        let error = first.0.abs().max(first.1.abs()).max(second.0.abs()).max(second.1.abs());
        // What a smooth row leaves at the two columns is equal and opposite, bar a sliver.
        // A row that jumps, as a longitude does where it wraps, leaves them lopsided by at
        // least a quarter of the jump, even when the row's bend hides the jump from each
        // column on its own. Held to an eighth of the tolerance, no jump of more than half
        // the tolerance is drawn across, and a row that is smooth but for one jump is
        // nowhere more than twice the tolerance out: the margin the check at a source
        // pixel's edge is built on. That is not a bound on any row whatever: one that
        // wiggles between the five columns looked at is not seen, and no projection does.
        let lopsided = (first.0 + second.0).abs().max((first.1 + second.1).abs());
        if finite && error <= tolerance && lopsided <= tolerance / 8.0 {
            for (k, slot) in out[lo..=hi].iter_mut().enumerate() {
                *slot = at(k);
            }
        } else if finite {
            todo.push((lo, lo + middle, p0, q1, pm));
            todo.push((lo + middle, hi, pm, q3, p1));
        } else {
            // Part of the row is outside the projection: no curve to draw.
            for (k, slot) in out[lo..=hi].iter_mut().enumerate() {
                *slot = exact(lo + k);
            }
        }
    }
}

/// How far, in source pixels, a position drawn along a row of a picture may be from the
/// exact one. Positions within twice this of a source pixel's edge are worked out exactly.
pub(super) const PICTURE_TOLERANCE: f64 = 1.0 / 1024.0;

/// Whether a position drawn along a picture's row is close enough to the edge of a source
/// pixel that the exact position could be in the pixel next to it.
pub(super) fn near_pixel_edge(p: f64) -> bool {
    let part = p - p.floor();
    !(2.0 * PICTURE_TOLERANCE..=1.0 - 2.0 * PICTURE_TOLERANCE).contains(&part)
}

/// Where every column of one row of the grid reads from, a stretch of `block` columns at
/// a time: for a picture the checked curve, otherwise GDAL's straight lines.
pub(super) fn row_source_positions(exact: &impl Fn(usize) -> (f64, f64), block: usize, every_pixel: bool, out: &mut [(f64, f64)]) {
    let block = block.max(1);
    for (n, stretch) in out.chunks_mut(block).enumerate() {
        if every_pixel {
            curved_scanline(&|i| exact(n * block + i), stretch, PICTURE_TOLERANCE);
        } else {
            approx_scanline(&|i| exact(n * block + i), stretch, 0.125);
        }
    }
}

/// The source pixel, as (column, row), that a position drawn along a row names in a level
/// `width` by `height`, or none when it is outside the level. `exact` works the position
/// out again where the drawn one cannot be trusted to name the right pixel.
#[inline]
pub(super) fn source_cell(
    drawn: (f64, f64),
    (width, height): (u32, u32),
    every_pixel: bool,
    exact: impl FnOnce() -> (f64, f64),
) -> Option<(i32, i32)> {
    let (w, h) = (f64::from(width), f64::from(height));
    let inside = |u: f64, v: f64| u >= 0.0 && v >= 0.0 && u + 1e-10 <= w && v + 1e-10 <= h;
    let (mut u, mut v) = drawn;
    // A position less than a pixel outside the raster is worked out again exactly.
    if !inside(u, v) && u > -1.0 && v > -1.0 && u < w + 1.0 && v < h + 1.0 {
        (u, v) = exact();
    } else if every_pixel && u.is_finite() && v.is_finite() {
        // A position drawn between two exact ones is off by no more than the
        // tolerance, which only matters next to the edge of a source pixel: there
        // it could name the neighbour. Those are worked out exactly, so the pixel
        // taken is always the one the projection itself gives.
        if near_pixel_edge(u) || near_pixel_edge(v) {
            (u, v) = exact();
        }
    }
    (u.is_finite() && v.is_finite() && inside(u, v)).then(|| {
        (((u + 1e-10).floor() as i32).min(width as i32 - 1), ((v + 1e-10).floor() as i32).min(height as i32 - 1))
    })
}

/// How GDAL goes about a warped read, which decides the pixels it takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum WarpPath {
    /// Every band of the raster is asked for: one warp straight onto the output grid,
    /// from the source overview that suits it.
    Direct,
    /// Only some bands are: the warped raster is read block by block, 512 pixels wide,
    /// through its own overview when the output is smaller, and that is then resized.
    Blocks,
}

/// Every band of one raster on a WGS84 grid, or with `mercator` on a Web Mercator one, read the way GDAL's nearest-neighbour warp
/// reads it: from the overview GDAL would pick, each output pixel taking the source pixel
/// its centre falls in. A pixel outside the raster, or without data, is NaN. `native` is
/// the size of the grid at the raster's own resolution. With `only`, bands counted from
/// one, the other bands are neither fetched nor held: their planes come back empty.
#[allow(clippy::too_many_arguments)]
pub(super) async fn warp_nearest(
    engine: &TileEngine,
    cog: &Arc<cogzilla_io::OpenedCog>,
    crs: &CrsModel,
    bounds: [f64; 4],
    mercator: bool,
    (width, height): (usize, usize),
    native: (u64, u64),
    path: WarpPath,
    unscale: bool,
    pool: bool,
    only: &[u16],
    every_pixel: bool,
    nodata: Option<f32>,
) -> Result<Vec<Vec<f32>>, EngineError> {
    if let (Some(named), Some(ifd)) = (nodata, cog.index.ifds.first())
        && !nodata_fits(named, ifd.sample_type)
    {
        return Err(EngineError::BadRequest(format!("`nodata` of {named} is not a value the raster's samples can hold")));
    }
    let sizes: Vec<(u32, u32)> = cog.index.ifds.iter().map(|i| (i.width, i.height)).collect();
    // The grid the warp is worked out on, and how wide a stretch of a row GDAL
    // approximates in one go.
    let (level, (grid_w, grid_h), block) = match path {
        WarpPath::Direct => (gdal_overview_level(&sizes, native, (width, height)), (width, height), width),
        WarpPath::Blocks => {
            // The warped raster has one overview per source overview, reduced as much.
            let (full_w, full_h) = sizes.first().copied().unwrap_or((1, 1));
            let reduced: Vec<(u32, u32)> = sizes
                .iter()
                .map(|&(w, h)| {
                    let across = native.0 as f64 / (f64::from(full_w) / f64::from(w.max(1)));
                    let down = native.1 as f64 / (f64::from(full_h) / f64::from(h.max(1)));
                    (((across + 0.5) as u32).max(1), ((down + 0.5) as u32).max(1))
                })
                .collect();
            let level = gdal_overview_level(&reduced, native, (width, height));
            let grid = if level == 0 { (native.0 as usize, native.1 as usize) } else { (reduced[level].0 as usize, reduced[level].1 as usize) };
            // Each output row is worked out along a whole row of that grid. A box far
            // larger than what is asked of it makes the grid enormous; past what a
            // picture's own rows cost many times over, the direct road is taken.
            if grid.0 > 16 * width.max(MAX_PART_SIDE as usize) {
                (gdal_overview_level(&sizes, native, (width, height)), (width, height), width)
            } else {
                (level, grid, grid.0.min(512))
            }
        }
    };
    let ifd = &cog.index.ifds[level];
    let bands = ifd.samples_per_pixel as usize;
    let (dx, dy) = ((bounds[2] - bounds[0]) / grid_w as f64, (bounds[3] - bounds[1]) / grid_h as f64);

    // Where each output pixel reads from, as (column, row) of the level. With `pool`
    // this and the sampling below are worked out on the pool for heavy work, so that the
    // rasters of a mosaic are worked out side by side and not on the workers that serve
    // requests; one raster of a tile is quicker done here than handed over.
    let (cog_for_cells, crs_for_cells) = (cog.clone(), crs.clone());
    let work = move || {
    let (cog, crs) = (cog_for_cells, crs_for_cells);
    let ifd = &cog.index.ifds[level];
    let mut cells: Vec<(i32, i32)> = Vec::with_capacity(width * height);
    let mut row_positions = vec![(0f64, 0f64); grid_w];
    let (mut c0, mut c1, mut r0, mut r1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
    let mut worked_row = usize::MAX;
    for j in 0..height {
        // The row and columns of the grid an output pixel takes: its own, or when the
        // grid is being resized the one its centre falls in.
        let grid_row = if grid_h == height { j } else { ((2 * j + 1) * grid_h / (2 * height)).min(grid_h - 1) };
        let lat = bounds[3] - (grid_row as f64 + 0.5) * dy;
        let exact = |i: usize| {
            let across = bounds[0] + (i as f64 + 0.5) * dx;
            // The grid is in degrees, or in Web Mercator metres for a map tile. A raster
            // in Web Mercator is then on the grid's own terms: going through degrees and
            // back would leave noise where pixel centres fall on source pixel edges.
            if mercator && matches!(crs, CrsModel::Epsg3857) {
                return ifd.crs_to_pixel.forward(across, lat);
            }
            let (lon, lat) = if mercator { mercator_to_lonlat_deg(across, lat) } else { (across, lat) };
            let (x, y) = crs.from_lonlat_deg(lon, lat);
            ifd.crs_to_pixel.forward(x, y)
        };
        if grid_row != worked_row {
            row_source_positions(&exact, block, every_pixel, &mut row_positions);
            worked_row = grid_row;
        }
        for i in 0..width {
            let grid_col = if grid_w == width { i } else { ((2 * i + 1) * grid_w / (2 * width)).min(grid_w - 1) };
            match source_cell(row_positions[grid_col], (ifd.width, ifd.height), every_pixel, || exact(grid_col)) {
                Some((col, row)) => {
                    (c0, c1, r0, r1) = (c0.min(col), c1.max(col), r0.min(row), r1.max(row));
                    cells.push((col, row));
                }
                None => cells.push((-1, -1)),
            }
        }
    }
    (cells, c0, c1, r0, r1)
    };
    let (cells, c0, c1, r0, r1) = if pool { engine.store.run_heavy_cpu(work).await? } else { work() };
    let read = |band: usize| only.is_empty() || only.contains(&(band as u16 + 1));
    if c0 > c1 {
        return Ok((0..bands).map(|b| if read(b) { vec![f32::NAN; width * height] } else { Vec::new() }).collect());
    }

    let (tx0, tx1) = (c0 as u32 / ifd.tile_width, c1 as u32 / ifd.tile_width);
    let (ty0, ty1) = (r0 as u32 / ifd.tile_height, r1 as u32 / ifd.tile_height);
    let (grid_w, grid_h) = (tx1 - tx0 + 1, ty1 - ty0 + 1);
    let planar = ifd.planar_config == cogzilla_tiff::PlanarConfig::Planar;
    let fetches = if planar { bands } else { 1 };
    let mut tiles = Vec::with_capacity(fetches);
    // A raster stored band by band is fetched band by band, and every band's blocks are
    // held until the planes are made: what that comes to is bounded before any is read.
    let held = (0..fetches).filter(|b| !planar || read(*b)).count() as u64
        * u64::from(grid_w) * u64::from(grid_h) * u64::from(ifd.tile_width) * u64::from(ifd.tile_height) * 4;
    if planar && held > MAX_WORKING_BYTES as u64 {
        return Err(EngineError::BadRequest(
            "the bands asked for are too many to read at this size; choose fewer with `bidx`".into(),
        ));
    }
    for plane in 0..fetches {
        if planar && !read(plane) {
            tiles.push(Vec::new());
            continue;
        }
        let mut indices = Vec::with_capacity((grid_w * grid_h) as usize);
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                indices.push(Some(ifd.tile_index(tx, ty, plane as u16) as u32));
            }
        }
        tiles.push(engine.store.get_blocks(cog, level, &indices).await?);
    }

    let cog_for_planes = cog.clone();
    let skip: Vec<bool> = if only.is_empty() { Vec::new() } else { (0..bands).map(|b| !read(b)).collect() };
    let work = move || {
    let cog = cog_for_planes;
    let ifd = &cog.index.ifds[level];
    let mut planes = Vec::with_capacity(bands);
    for band in 0..bands {
        if !skip.is_empty() && skip[band] {
            planes.push(Vec::new());
            continue;
        }
        let blocks: Vec<Option<&cogzilla_codec::DecodedBand>> = if planar {
            tiles[band].iter().map(|t| t.as_ref().and_then(|t| t.bands.first())).collect()
        } else {
            tiles[0].iter().map(|t| t.as_ref().and_then(|t| t.bands.get(band))).collect()
        };
        let mut source = cogzilla_kernel::BandSource::new(
            ifd.width,
            ifd.height,
            ifd.tile_width,
            ifd.tile_height,
            tx0,
            ty0,
            grid_w,
            grid_h,
            &blocks,
        );
        // A `nodata` of the request's own is told from the raster's values as stored.
        if unscale && nodata.is_none() {
            let scale = cog.index.scales.get(band).copied().unwrap_or(1.0);
            let offset = cog.index.offsets.get(band).copied().unwrap_or(0.0);
            source = source.with_scale_offset(scale, offset);
        }
        planes.push(cells.iter().map(|&(col, row)| source.sample_checked(col, row)).collect::<Vec<f32>>());
    }
    if let Some(named) = nodata {
        // The request's value stands in the place of the raster's own, as in GDAL: where
        // the raster had none, its own value is a number again, and each band is without
        // data where it holds the value named. A pixel some bands of which are left is
        // still drawn, and a mosaic fills the others from the items below.
        let own = cog.index.nodata.filter(|n| !n.is_nan());
        for plane in planes.iter_mut().filter(|p| !p.is_empty()) {
            for (v, &(col, _)) in plane.iter_mut().zip(&cells) {
                if col < 0 {
                    continue;
                }
                if let (true, Some(own)) = (v.is_nan(), own) {
                    *v = own;
                }
                if *v == named {
                    *v = f32::NAN;
                }
            }
        }
        if unscale {
            for (band, plane) in planes.iter_mut().enumerate() {
                let scale = cog.index.scales.get(band).copied().unwrap_or(1.0);
                let offset = cog.index.offsets.get(band).copied().unwrap_or(0.0);
                if scale != 1.0 || offset != 0.0 {
                    plane.iter_mut().for_each(|v| *v = *v * scale + offset);
                }
            }
        }
    }
    planes
    };
    Ok(if pool { engine.store.run_heavy_cpu(work).await? } else { work() })
}

/// A shape's rings, lines and points in the pixels of a grid over `bounds`, which is in
/// degrees or Web Mercator metres; the shape is in degrees whatever the grid is in.
pub(super) fn rings_on_grid(mask: &PolygonMask, bounds: [f64; 4], (width, height): (usize, usize), mercator: bool) -> zonal::GridShape {
    let (dx, dy) = ((bounds[2] - bounds[0]) / width as f64, (bounds[3] - bounds[1]) / height as f64);
    let on_grid = |&(lon, lat): &(f64, f64)| {
        let (across, up) = if mercator { lonlat_deg_to_mercator(lon, lat) } else { (lon, lat) };
        ((across - bounds[0]) / dx, (bounds[3] - up) / dy)
    };
    zonal::GridShape {
        polygons: mask.polygons.iter().map(|polygon| polygon.iter().map(|ring| ring.iter().map(on_grid).collect()).collect()).collect(),
        lines: mask.lines.iter().map(|line| line.iter().map(on_grid).collect()).collect(),
        points: mask.points.iter().map(on_grid).collect(),
    }
}

/// Little-endian `f32` values as the renderer hands them over.
pub(super) fn f32s(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect()
}

/// Bands of one raster on a grid in degrees or Web Mercator metres through the shared
/// renderer, for the resampling methods other than nearest neighbour. A shape is burned
/// by the renderer on a grid in degrees; on one in metres the caller burns it.
#[allow(clippy::too_many_arguments)]
pub(super) async fn resampled_planes(
    engine: &TileEngine,
    cog: &Arc<cogzilla_io::OpenedCog>,
    bounds: [f64; 4],
    mercator: bool,
    (width, height): (usize, usize),
    bands: &[u16],
    shape: Option<&PolygonMask>,
    resample: ResampleMode,
    unscale: bool,
    nodata: Option<f32>,
) -> Result<Vec<Vec<f32>>, EngineError> {
    let mut planes = Vec::with_capacity(bands.len());
    let cogs = std::slice::from_ref(cog);
    let (w, h) = (width as u32, height as u32);
    for band in bands {
        let one = BandRequest::Single {
            band_1based: *band,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        };
        let raw = if mercator {
            cogzilla_tiler::bbox::render_mercator_bbox(&engine.tiler, cogs, bounds, w, h, &one, resample, OutputFormat::RawF32, nodata, None, None, false, unscale).await?
        } else {
            render_wgs84_bbox(&engine.tiler, cogs, bounds, w, h, shape, &one, resample, OutputFormat::RawF32, nodata, None, None, shape.is_some(), unscale).await?
        };
        if raw.len() != width * height * 4 {
            return Err(EngineError::BadRequest("unexpected array size from the renderer".into()));
        }
        planes.push(f32s(&raw));
    }
    Ok(planes)
}

/// Planes read with a resampling that makes values between the raster's own, as GDAL's
/// warp leaves them: in the raster's type, so whole for a raster of whole numbers. What is
/// done with them after (statistics, band math, a picture) starts from there.
pub(super) fn in_raster_type(mut planes: Vec<Vec<f32>>, sample_type: SampleType, unscale: bool) -> Vec<Vec<f32>> {
    // A cubic kernel overshoots: the type's own storable range holds what it can
    // (e.g. Uint1 -> 0..1, Uint4 -> 0..15, Uint12 -> 0..4095).
    let range = sample_type
        .storable_range()
        .map(|(lo, hi)| (lo as f32, hi as f32));
    if let (false, Some((low, high))) = (unscale, range) {
        for plane in &mut planes {
            for v in plane.iter_mut() {
                // NaN, a pixel without data, stays NaN through both.
                *v = v.round().clamp(low, high);
            }
        }
    }
    planes
}

/// A plane brought to another size by taking, for each pixel, the one its centre falls in.
pub(super) fn resize_nearest(plane: Vec<f32>, (w, h): (usize, usize), (out_w, out_h): (usize, usize)) -> Vec<f32> {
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

