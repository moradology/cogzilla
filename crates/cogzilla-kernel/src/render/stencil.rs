//! Checked point sampling. The caller supplies source values, with missing cells represented by NaN.

use super::{ResampleFloat, cubic_weights};

pub(super) struct PointStencil<T> {
    pub(super) x: i64,
    pub(super) y: i64,
    fx: T,
    fy: T,
    dims: (i64, i64),
}

impl PointStencil<f32> {
    #[inline]
    pub(super) fn for_band(src: &super::BandSource<'_>, u: f32, v: f32) -> Option<Self> {
        if !src.contains_sample(u, v) {
            return None;
        }
        let (x, fx) = super::fast_floor_i32(u);
        let (y, fy) = super::fast_floor_i32(v);
        Some(Self {
            x: x.into(),
            y: y.into(),
            fx,
            fy,
            dims: (src.ifd_w().into(), src.ifd_h().into()),
        })
    }
}

impl PointStencil<f64> {
    #[inline]
    fn new(u: f64, v: f64, dims: (i64, i64)) -> Option<Self> {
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
        for (dy, wy) in [one - self.fy, self.fy].into_iter().enumerate() {
            for (dx, wx) in [one - self.fx, self.fx].into_iter().enumerate() {
                let (x, y) = (self.x + dx as i64, self.y + dy as i64);
                let weight = wx * wy;
                if weight != T::ZERO && self.in_bounds(x, y) {
                    total += weight;
                    let value = read(x, y);
                    if !value.is_nan() {
                        sum += value * weight;
                        valid += weight;
                    }
                }
            }
        }
        if valid >= T::from_f64(0.5) * total && valid > T::POINT_WEIGHT_EPS {
            sum / valid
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
                let (x, y) = (self.x + dx as i64 - 1, self.y + dy as i64 - 1);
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
    PointStencil::new(u, v, dims).map_or(f64::NAN, |p| p.bilinear(read))
}

/// Catmull–Rom interpolation with bilinear fallback when a contributing tap is missing.
#[inline]
pub fn checked_cubic(u: f64, v: f64, dims: (i64, i64), read: impl Fn(i64, i64) -> f64) -> f64 {
    PointStencil::new(u, v, dims).map_or(f64::NAN, |p| p.cubic(read))
}
