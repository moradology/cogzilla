//! Horizontal datum shift grids (PROJ GeoTIFF / GTG style), as pure in-memory data.
//!
//! Loading lives in `cogzilla-tiler`; this module only samples and applies a grid.

/// A regular lon/lat grid of horizontal offsets (in degrees) from a source datum to WGS84.
///
/// [`Self::west_deg`] / [`Self::north_deg`] locate pixel `(0, 0)` as in the GeoTIFF tiepoint: its centre for
/// `PixelIsPoint`, its outer corner for `PixelIsArea`. Offsets are stored east- and
/// north-positive in degrees, whatever the file's units and sign convention were.
#[derive(Clone)]
pub struct ShiftGrid {
    west_deg: f64,
    north_deg: f64,
    step_lon_deg: f64,
    step_lat_deg: f64,
    width: usize,
    height: usize,
    pixel_is_point: bool,
    dlon_deg: Vec<f64>,
    dlat_deg: Vec<f64>,
    id: u64,
}

impl std::fmt::Debug for ShiftGrid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShiftGrid")
            .field("west_deg", &self.west_deg)
            .field("north_deg", &self.north_deg)
            .field("step_deg", &(self.step_lon_deg, self.step_lat_deg))
            .field("size", &(self.width, self.height))
            .field("pixel_is_point", &self.pixel_is_point)
            .field("id", &format_args!("{:016x}", self.id))
            .finish()
    }
}

impl PartialEq for ShiftGrid {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.width == other.width && self.height == other.height
    }
}

impl ShiftGrid {
    const MAX_INVERSE_ITERS: usize = 10;
    const INVERSE_TOL_DEG: f64 = 1e-12;
    const INVERSE_CHECK_DEG: f64 = 1e-10;

    /// Build a grid from row-major (north to south) east/north offsets in degrees. Returns
    /// `None` unless the grid is at least 2×2, steps are finite and positive, and both offset
    /// arrays hold `width * height` values.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        west_deg: f64,
        north_deg: f64,
        step_lon_deg: f64,
        step_lat_deg: f64,
        width: usize,
        height: usize,
        pixel_is_point: bool,
        dlon_deg: Vec<f64>,
        dlat_deg: Vec<f64>,
    ) -> Option<Self> {
        let n = width.checked_mul(height)?;
        let ok = width >= 2
            && height >= 2
            && dlon_deg.len() == n
            && dlat_deg.len() == n
            && west_deg.is_finite()
            && north_deg.is_finite()
            && step_lon_deg.is_finite()
            && step_lat_deg.is_finite()
            && step_lon_deg > 0.0
            && step_lat_deg > 0.0;
        if !ok {
            return None;
        }
        // FNV-1a over the geometry and offsets: a stable identity for caches and `PartialEq`.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bits: u64| {
            for b in bits.to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        for v in [west_deg, north_deg, step_lon_deg, step_lat_deg] {
            mix(v.to_bits());
        }
        mix(width as u64);
        mix(height as u64);
        mix(u64::from(pixel_is_point));
        dlon_deg.iter().chain(&dlat_deg).for_each(|v| mix(v.to_bits()));
        Some(Self {
            west_deg,
            north_deg,
            step_lon_deg,
            step_lat_deg,
            width,
            height,
            pixel_is_point,
            dlon_deg,
            dlat_deg,
            id: h,
        })
    }

    /// Stable content hash identifying this grid.
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub fn west_deg(&self) -> f64 {
        self.west_deg
    }

    #[inline]
    pub fn north_deg(&self) -> f64 {
        self.north_deg
    }

    #[inline]
    pub fn step_lon_deg(&self) -> f64 {
        self.step_lon_deg
    }

    #[inline]
    pub fn step_lat_deg(&self) -> f64 {
        self.step_lat_deg
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub fn pixel_is_point(&self) -> bool {
        self.pixel_is_point
    }

    /// Whether the columns tile the full 360° without a duplicated closing column, so the last
    /// column interpolates back to the first.
    #[inline]
    fn periodic(&self) -> bool {
        (self.width as f64 * self.step_lon_deg - 360.0).abs() < 1e-6
    }

    #[inline]
    fn half(&self) -> f64 {
        if self.pixel_is_point { 0.0 } else { 0.5 }
    }

    /// Fractional column of `lon_deg`, wrapping by ±360° into the grid's longitude span
    /// (`0..width` for periodic grids, else nominally `0..=width - 1`).
    fn col(&self, lon_deg: f64) -> f64 {
        let at = |lon: f64| (lon - self.west_deg) / self.step_lon_deg - self.half();
        let c = at(lon_deg);
        if self.periodic() {
            let w = self.width as f64;
            let r = c.rem_euclid(w);
            return if r >= w { 0.0 } else { r };
        }
        let last = (self.width - 1) as f64;
        if c < 0.0 {
            let w = at(lon_deg + 360.0);
            if w <= last {
                return w;
            }
        } else if c > last {
            let w = at(lon_deg - 360.0);
            if w >= 0.0 {
                return w;
            }
        }
        c
    }

    /// Bilinear `(dlon_deg, dlat_deg)` at a source-datum point, or `None` outside the grid or
    /// next to a non-finite sample.
    pub fn sample(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let col = self.col(lon_deg);
        let row = (self.north_deg - lat_deg) / self.step_lat_deg - self.half();
        const EPS: f64 = 1e-9;
        let periodic = self.periodic();
        let last_c = if periodic { self.width as f64 } else { (self.width - 1) as f64 };
        let last_r = (self.height - 1) as f64;
        if !(-EPS..=last_c + EPS).contains(&col) || !(-EPS..=last_r + EPS).contains(&row) {
            return None;
        }
        let (col, row) = (col.clamp(0.0, last_c), row.clamp(0.0, last_r));
        let (c0, c1) = if periodic {
            let c0 = (col.floor() as usize).min(self.width - 1);
            (c0, (c0 + 1) % self.width)
        } else {
            let c0 = (col.floor() as usize).min(self.width - 2);
            (c0, c0 + 1)
        };
        let r0 = (row.floor() as usize).min(self.height - 2);
        let (fx, fy) = (col - c0 as f64, row - r0 as f64);
        let (top, bot) = (r0 * self.width, (r0 + 1) * self.width);
        let idx = [top + c0, top + c1, bot + c0, bot + c1];
        let w = [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy];
        let interp = |v: &[f64]| -> Option<f64> {
            let mut acc = 0.0;
            for (k, wk) in idx.iter().zip(w) {
                let s = v[*k];
                if !s.is_finite() {
                    return None;
                }
                acc += wk * s;
            }
            Some(acc)
        };
        Some((interp(&self.dlon_deg)?, interp(&self.dlat_deg)?))
    }

    /// Source datum → target (WGS84) degrees.
    #[inline]
    pub fn forward(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        let (dlon, dlat) = self.sample(lon_deg, lat_deg)?;
        Some((lon_deg + dlon, lat_deg + dlat))
    }

    /// Clamp a point into the grid's sampling domain (longitude only for non-periodic grids).
    fn clamp_to_domain(&self, lon_deg: f64, lat_deg: f64) -> (f64, f64) {
        let col = self.col(lon_deg);
        let lon = if self.periodic() {
            lon_deg
        } else {
            let c = col.clamp(0.0, (self.width - 1) as f64);
            lon_deg + (c - col) * self.step_lon_deg
        };
        let half = self.half();
        let top = self.north_deg - half * self.step_lat_deg;
        let bottom = top - (self.height - 1) as f64 * self.step_lat_deg;
        (lon, lat_deg.clamp(bottom, top))
    }

    /// Target (WGS84) → source datum degrees by fixed-point iteration on [`Self::forward`].
    ///
    /// Iterates are kept inside the grid so targets just past its edge still resolve. Returns
    /// `None` unless the iteration converges to a source point whose forward shift reproduces
    /// the target.
    pub fn inverse(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let (mut lon, mut lat) = self.clamp_to_domain(lon_deg, lat_deg);
        for _ in 0..Self::MAX_INVERSE_ITERS {
            let (dlon, dlat) = self.sample(lon, lat)?;
            let (nlon, nlat) = self.clamp_to_domain(lon_deg - dlon, lat_deg - dlat);
            let done = (nlon - lon).abs() <= Self::INVERSE_TOL_DEG
                && (nlat - lat).abs() <= Self::INVERSE_TOL_DEG;
            (lon, lat) = (nlon, nlat);
            if done {
                let (fl, ft) = self.forward(lon, lat)?;
                let ok = (fl - lon_deg).abs() <= Self::INVERSE_CHECK_DEG
                    && (ft - lat_deg).abs() <= Self::INVERSE_CHECK_DEG;
                return ok.then_some((lon, lat));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests;
