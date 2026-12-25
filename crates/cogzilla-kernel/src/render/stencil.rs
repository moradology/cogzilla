//! Checked point sampling. The caller supplies source values, with missing cells represented by NaN.

use super::{ResampleFloat, cubic_weights};

/// 32-bit checked point stencil specialized for [`super::BandSource`] (`0 <= ifd_w, ifd_h <= i32::MAX`)
/// so `wasm32` resampling hot loops emit pure 32-bit `i32`/`u32` ops with zero `i64` widening.
pub(super) struct BandStencil {
    pub(super) x: i32,
    pub(super) y: i32,
    fx: f32,
    fy: f32,
    dims: (u32, u32),
    periodic_x: bool,
}

impl BandStencil {
    #[inline]
    pub(super) fn for_band(src: &super::BandSource<'_>, u: f32, v: f32) -> Option<Self> {
        if !src.contains_sample(u, v) {
            return None;
        }
        let (x, fx) = src.floor_x(u);
        let (y, fy) = src.floor_y(v);
        Some(Self {
            x,
            y,
            fx,
            fy,
            periodic_x: src.periodic_x(),
            dims: (src.ifd_w().max(0) as u32, src.ifd_h().max(0) as u32),
        })
    }

    #[inline(always)]
    fn in_bounds(&self, x: i32, y: i32) -> bool {
        // Since `self.dims <= (i32::MAX as u32, i32::MAX as u32)`, both negative coordinates and
        // `i32::MAX` wrapping additions cast to `>= 0x8000_0000 > self.dims` in one unsigned check.
        (self.periodic_x || (x as u32) < self.dims.0) && (y as u32) < self.dims.1
    }

    #[inline]
    pub(super) fn bilinear(&self, read: impl Fn(i32, i32) -> f32) -> f32 {
        let mut sum = 0.0f32;
        let mut valid = 0.0f32;
        let mut total = 0.0f32;
        // Equal taps return their value, as `sum / valid` can miss it by an ULP and tilt flat terrain.
        let mut tap = 0.0f32;
        let mut equal = true;
        for (dy, wy) in [1.0 - self.fy, self.fy].into_iter().enumerate() {
            for (dx, wx) in [1.0 - self.fx, self.fx].into_iter().enumerate() {
                let x = self.x.wrapping_add(dx as i32);
                let y = self.y.wrapping_add(dy as i32);
                let weight = wx * wy;
                if weight != 0.0 && self.in_bounds(x, y) {
                    total += weight;
                    let value = read(x, y);
                    if !value.is_nan() {
                        equal &= valid == 0.0 || value == tap;
                        tap = value;
                        sum += value * weight;
                        valid += weight;
                    }
                }
            }
        }
        if valid >= 0.5 * total && valid > f32::POINT_WEIGHT_EPS {
            if equal { tap } else { sum / valid }
        } else {
            f32::NAN
        }
    }

    #[inline]
    pub(super) fn cubic_weights(&self) -> ([f32; 4], [f32; 4]) {
        (cubic_weights(self.fx), cubic_weights(self.fy))
    }

    #[inline]
    pub(super) fn cubic(&self, read: impl Fn(i32, i32) -> f32) -> f32 {
        let (wx, wy) = self.cubic_weights();
        let mut sum = 0.0f32;
        for (dy, wy) in wy.into_iter().enumerate() {
            if wy == 0.0 {
                continue;
            }
            for (dx, wx) in wx.into_iter().enumerate() {
                if wx == 0.0 {
                    continue;
                }
                let x = self.x.wrapping_add(dx as i32 - 1);
                let y = self.y.wrapping_add(dy as i32 - 1);
                if !self.in_bounds(x, y) {
                    return self.bilinear(&read);
                }
                let value = read(x, y);
                if value.is_nan() {
                    return self.bilinear(&read);
                }
                sum += value * (wx * wy);
            }
        }
        sum
    }
}

struct PointStencil<T> {
    x: i64,
    y: i64,
    fx: T,
    fy: T,
    dims: (i64, i64),
    topology: cogzilla_raster::AxisTopology,
}

impl PointStencil<f64> {
    #[inline]
    fn new(
        u: f64,
        v: f64,
        dims: (i64, i64),
        topology: cogzilla_raster::AxisTopology,
    ) -> Option<Self> {
        if u >= i64::MAX as f64
            || v >= i64::MAX as f64
            || !(-0.5..=dims.0 as f64 - 0.5).contains(&u)
            || !(-0.5..=dims.1 as f64 - 0.5).contains(&v)
        {
            return None;
        }
        let (x, y) = (u.floor(), v.floor());
        Some(Self {
            x: x as i64,
            y: y as i64,
            fx: u - x,
            fy: v - y,
            dims,
            topology,
        })
    }
}

impl<T: ResampleFloat> PointStencil<T> {
    #[inline]
    fn in_bounds(&self, x: i64, y: i64) -> bool {
        (0..self.dims.0).contains(&x) && (0..self.dims.1).contains(&y)
    }

    #[inline]
    pub(super) fn bilinear(&self, read: impl Fn(i64, i64) -> T) -> T {
        let one = T::from_f64(1.0);
        let mut sum = T::ZERO;
        let mut valid = T::ZERO;
        let mut total = T::ZERO;
        let mut tap = T::ZERO;
        let mut equal = true;
        for (dy, wy) in [one - self.fy, self.fy].into_iter().enumerate() {
            for (dx, wx) in [one - self.fx, self.fx].into_iter().enumerate() {
                let (x, y) = (
                    self.topology.resolve_index(self.x + dx as i64),
                    self.y + dy as i64,
                );
                let weight = wx * wy;
                if weight != T::ZERO && self.in_bounds(x, y) {
                    total += weight;
                    let value = read(x, y);
                    if !value.is_nan() {
                        equal &= valid == T::ZERO || value == tap;
                        tap = value;
                        sum += value * weight;
                        valid += weight;
                    }
                }
            }
        }
        if valid >= T::from_f64(0.5) * total && valid > T::POINT_WEIGHT_EPS {
            if equal { tap } else { sum / valid }
        } else {
            T::NAN
        }
    }

    #[inline]
    pub(super) fn cubic_weights(&self) -> ([T; 4], [T; 4]) {
        (cubic_weights(self.fx), cubic_weights(self.fy))
    }

    #[inline]
    pub(super) fn cubic(&self, read: impl Fn(i64, i64) -> T) -> T {
        let (wx, wy) = self.cubic_weights();
        let mut sum = T::ZERO;
        for (dy, wy) in wy.into_iter().enumerate() {
            if wy == T::ZERO {
                continue;
            }
            for (dx, wx) in wx.into_iter().enumerate() {
                if wx == T::ZERO {
                    continue;
                }
                let (x, y) = (
                    self.topology.resolve_index(self.x + dx as i64 - 1),
                    self.y + dy as i64 - 1,
                );
                if !self.in_bounds(x, y) {
                    return self.bilinear(read);
                }
                let value = read(x, y);
                if value.is_nan() {
                    return self.bilinear(read);
                }
                sum += value * (wx * wy);
            }
        }
        sum
    }
}

/// Bilinear interpolation at a pixel-center coordinate. Requires half the in-raster weight to be valid.
#[inline]
pub fn checked_bilinear(u: f64, v: f64, dims: (i64, i64), read: impl Fn(i64, i64) -> f64) -> f64 {
    checked_bilinear_on_axis(u, v, dims, cogzilla_raster::AxisTopology::Bounded, read)
}

/// Checked bilinear interpolation with explicit horizontal connectivity.
#[inline]
pub fn checked_bilinear_on_axis(
    u: f64,
    v: f64,
    dims: (i64, i64),
    topology: cogzilla_raster::AxisTopology,
    read: impl Fn(i64, i64) -> f64,
) -> f64 {
    PointStencil::new(u, v, dims, topology).map_or(f64::NAN, |p| p.bilinear(read))
}

/// Catmull–Rom interpolation with bilinear fallback when a contributing tap is missing.
#[inline]
pub fn checked_cubic(u: f64, v: f64, dims: (i64, i64), read: impl Fn(i64, i64) -> f64) -> f64 {
    checked_cubic_on_axis(u, v, dims, cogzilla_raster::AxisTopology::Bounded, read)
}

/// Checked cubic interpolation with explicit horizontal connectivity.
#[inline]
pub fn checked_cubic_on_axis(
    u: f64,
    v: f64,
    dims: (i64, i64),
    topology: cogzilla_raster::AxisTopology,
    read: impl Fn(i64, i64) -> f64,
) -> f64 {
    PointStencil::new(u, v, dims, topology).map_or(f64::NAN, |p| p.cubic(read))
}
