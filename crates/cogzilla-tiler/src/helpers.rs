//! Pure geometric and sample-type helpers shared across `cogzilla-tiler` and `cogzilla-server`.

use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiff::IfdMeta;

/// Default rescale range matching TiTiler's `dtype_ranges` when `?rescale=` is omitted.
pub fn default_rescale_for_dtype(st: SampleType, single: bool) -> (f32, f32) {
    st.reported_range()
        .unwrap_or(if single { (0.0, 1000.0) } else { (0.0, 1.0) })
}

/// The range of an integer sample type (`None` for floats), for the statistics read.
pub fn array_type_range(kind: SampleType) -> Option<(f64, f64)> {
    kind.storable_range()
}

/// Parse a NumPy dtype string for `?algorithm=cast&dtype=...`.
pub fn cast_type(dtype: Option<&str>) -> Option<SampleType> {
    let st = SampleType::from_numpy_name(dtype.unwrap_or("uint8"))?;
    match st {
        SampleType::Bool
        | SampleType::Uint1
        | SampleType::Uint4
        | SampleType::Uint12
        | SampleType::Uint64
        | SampleType::Int64
        | SampleType::Float16
        | SampleType::CInt16
        | SampleType::CInt32
        | SampleType::CFloat32
        | SampleType::CFloat64 => None,
        _ => Some(st),
    }
}

/// The type that holds the numbers of both, as numpy promotes them when it stacks bands.
pub fn wider_type(a: SampleType, b: SampleType) -> SampleType {
    use SampleType as T;
    if a == b {
        return a;
    }
    let float = |t| {
        matches!(
            t,
            T::Float16
                | T::Float32
                | T::Float64
                | T::CInt16
                | T::CInt32
                | T::CFloat32
                | T::CFloat64
        )
    };
    let signed = |t| matches!(t, T::Int8 | T::Int16 | T::Int32 | T::Int64);
    let bits = |t| match t {
        T::Bool | T::Uint1 | T::Uint4 | T::Uint8 | T::Int8 => 8u32,
        T::Uint12 | T::Uint16 | T::Int16 | T::Float16 => 16,
        T::Uint32 | T::Int32 | T::Float32 | T::CInt16 | T::CFloat32 => 32,
        T::Uint64 | T::Int64 | T::Float64 | T::CInt32 | T::CFloat64 => 64,
    };
    if float(a) || float(b) {
        let narrow = |t| if float(t) { bits(t) <= 32 } else { bits(t) <= 16 };
        return if narrow(a) && narrow(b) {
            T::Float32
        } else {
            T::Float64
        };
    }
    let sized = |kinds: [SampleType; 4], width: u32| {
        kinds[match width {
            8 => 0,
            16 => 1,
            32 => 2,
            _ => 3,
        }]
    };
    match (signed(a), signed(b)) {
        (false, false) => sized(
            [T::Uint8, T::Uint16, T::Uint32, T::Uint64],
            bits(a).max(bits(b)),
        ),
        (true, true) => sized(
            [T::Int8, T::Int16, T::Int32, T::Int64],
            bits(a).max(bits(b)),
        ),
        _ => {
            let (own, unsigned) = if signed(a) {
                (bits(a), bits(b))
            } else {
                (bits(b), bits(a))
            };
            if own == 64 && unsigned < 64 {
                T::Int64
            } else {
                match (unsigned * 2).max(own) {
                    16 => T::Int16,
                    32 => T::Int32,
                    64 => T::Int64,
                    _ => T::Float64,
                }
            }
        }
    }
}

/// Exact geometric test: returns `true` iff at least one point of the tile box `tb` in `dst_crs`
/// maps onto `[0..full.width, 0..full.height]` in `src_crs`, OR a corner/center of the dataset
/// maps inside `tb`. Failed / non-finite reprojections are treated as outside (never as inside).
pub fn tile_box_intersects_cog(
    src_crs: &CrsModel,
    full: &IfdMeta,
    dst_crs: &CrsModel,
    tb: [f64; 4],
) -> bool {
    let [tx0, ty0, tx1, ty1] = tb;
    let wf = full.width as f64;
    let hf = full.height as f64;
    let wrap_lo = src_crs.geographic_0_360_min_lon(&full.pixel_to_crs, full.width);
    let wrap_hi = src_crs.geographic_neg_180_max_lon(&full.pixel_to_crs, full.width);

    let dst_pt_in_src = |dx: f64, dy: f64| -> bool {
        let (mut sx, sy) = match dst_crs {
            CrsModel::Epsg3857 => src_crs.from_3857(dx, dy),
            CrsModel::Geographic => {
                let lon = if dx > 180.0 {
                    dx - 360.0
                } else if dx < -180.0 {
                    dx + 360.0
                } else {
                    dx
                };
                src_crs.from_lonlat_deg(lon, dy)
            }
            other => {
                let (lon, lat) = other.to_lonlat_deg(dx, dy);
                if lon.is_finite() && lat.is_finite() {
                    src_crs.from_lonlat_deg(lon, lat)
                } else {
                    return false;
                }
            }
        };
        if !sx.is_finite() || !sy.is_finite() {
            return false;
        }
        if let Some(lo) = wrap_lo
            && sx < lo
        {
            sx += 360.0;
        } else if let Some(hi) = wrap_hi
            && sx > hi
        {
            sx -= 360.0;
        }
        let (col, row) = full.crs_to_pixel_pt(sx, sy);
        col.is_finite()
            && row.is_finite()
            && col >= -0.5
            && col <= wf + 0.5
            && row >= -0.5
            && row <= hf + 0.5
    };

    // 1. O(1) fast-accept: tile center + 4 corners
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    for (dx, dy) in [(cx, cy), (tx0, ty0), (tx1, ty0), (tx0, ty1), (tx1, ty1)] {
        if dst_pt_in_src(dx, dy) {
            return true;
        }
    }

    // 2. Densified tile outline (16 steps per edge) + 3x3 interior grid
    const STEPS: usize = 16;
    for i in 1..STEPS {
        let t = (i as f64) / (STEPS as f64);
        let x = tx0 + t * (tx1 - tx0);
        let y = ty0 + t * (ty1 - ty0);
        if dst_pt_in_src(x, ty0)
            || dst_pt_in_src(x, ty1)
            || dst_pt_in_src(tx0, y)
            || dst_pt_in_src(tx1, y)
        {
            return true;
        }
    }
    for iy in 1..=3 {
        let y = ty0 + (iy as f64 / 4.0) * (ty1 - ty0);
        for ix in 1..=3 {
            let x = tx0 + (ix as f64 / 4.0) * (tx1 - tx0);
            if dst_pt_in_src(x, y) {
                return true;
            }
        }
    }

    // 3. Dataset anchor points projected into dst_crs
    let anchors = [
        (0.5 * wf, 0.5 * hf),
        (0.0, 0.0),
        (wf, 0.0),
        (0.0, hf),
        (wf, hf),
        (0.5 * wf, 0.0),
        (0.5 * wf, hf),
        (0.0, 0.5 * hf),
        (wf, 0.5 * hf),
    ];
    for (col, row) in anchors {
        let (sx, sy) = full.pixel_to_crs_pt(col, row);
        let (lon, lat) = src_crs.to_lonlat_deg(sx, sy);
        if !lon.is_finite() || !lat.is_finite() {
            continue;
        }
        let (dx, dy) = dst_crs.from_lonlat_deg(lon, lat);
        if dx.is_finite() && dy.is_finite() && dx >= tx0 && dx <= tx1 && dy >= ty0 && dy <= ty1 {
            return true;
        }
    }
    false
}

/// Compute the unrounded float native pixel dimensions `(w_f, h_f)` for a bounding box against
/// `ifd`, preserving exact aspect ratio before any integer rounding or `max_size` capping.
pub fn native_bbox_dims_in_crs_f64(
    ifd: &IfdMeta,
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
) -> (f64, f64) {
    let dx = if dst_bbox[2] < dst_bbox[0]
        && dst_bbox[0].abs() <= 180.0
        && dst_bbox[2].abs() <= 180.0
    {
        (dst_bbox[2] + 360.0) - dst_bbox[0]
    } else {
        (dst_bbox[2] - dst_bbox[0]).abs()
    };
    let dy = (dst_bbox[3] - dst_bbox[1]).abs();

    if dx > 1e-12 && dy > 1e-12 && ifd.width > 0 && ifd.height > 0 && ifd.gcp_poly.is_none() {
        let (sx0, sy0) = ifd.pixel_to_crs.forward(0.0, 0.0);
        let (sx1, sy1) = ifd.pixel_to_crs.forward(ifd.width as f64, ifd.height as f64);
        let both_geographic = src_crs.is_geographic() && dst_crs.is_geographic();
        if both_geographic {
            let w_res = ifd.pixel_to_crs.a.hypot(ifd.pixel_to_crs.d);
            let h_res = ifd.pixel_to_crs.b.hypot(ifd.pixel_to_crs.e);
            if w_res.is_finite() && h_res.is_finite() && w_res > 0.0 && h_res > 0.0 {
                return (dx / w_res, dy / h_res);
            }
        }
        let (lon0, mut lat0) = src_crs.to_lonlat_deg(sx0, sy0);
        let (lon1, mut lat1) = src_crs.to_lonlat_deg(sx1, sy1);
        let mut eff_h = ifd.height as f64;
        if src_crs.is_geographic()
            && dst_crs.is_web_mercator()
            && (lat0.abs() > 85.06 || lat1.abs() > 85.06)
        {
            let orig_span = (lat1 - lat0).abs().max(1e-9);
            lat0 = lat0.clamp(-85.06, 85.06);
            lat1 = lat1.clamp(-85.06, 85.06);
            eff_h = (eff_h * ((lat1 - lat0).abs() / orig_span)).max(1.0);
        }
        let (dx0, dy0) = dst_crs.from_lonlat_deg(lon0, lat0);
        let (dx1, dy1) = dst_crs.from_lonlat_deg(lon1, lat1);
        if dx0.is_finite() && dy0.is_finite() && dx1.is_finite() && dy1.is_finite() {
            let src_diag_crs = (sx1 - sx0).hypot(sy1 - sy0);
            let same_crs = src_diag_crs > 0.0
                && (dx0 - sx0).hypot(dy0 - sy0) <= 1e-4 * src_diag_crs
                && (dx1 - sx1).hypot(dy1 - sy1) <= 1e-4 * src_diag_crs;
            if same_crs {
                let w_res = ifd.pixel_to_crs.a.hypot(ifd.pixel_to_crs.d);
                let h_res = ifd.pixel_to_crs.b.hypot(ifd.pixel_to_crs.e);
                if w_res.is_finite() && h_res.is_finite() && w_res > 0.0 && h_res > 0.0 {
                    return (dx / w_res, dy / h_res);
                }
            }
            let mut ddx = if src_crs.is_geographic() && dst_crs.is_web_mercator() {
                (sx1 - sx0) * (20_037_508.342_789_244 / 180.0)
            } else {
                dx1 - dx0
            };
            if dst_crs.is_geographic() && ddx.abs() > 180.0 {
                let (lon_mid, _) = src_crs.to_lonlat_deg(0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1));
                if (lon_mid - 0.5 * (lon0 + lon1)).abs() > 90.0 {
                    ddx = if ddx > 0.0 { ddx - 360.0 } else { ddx + 360.0 };
                }
            }
            let ddy = dy1 - dy0;
            let px_diag = (ifd.width as f64).hypot(eff_h);
            let res = ddx.hypot(ddy) / px_diag;
            if res.is_finite() && res > 0.0 {
                return (dx / res, dy / res);
            }
        }
    }

    let [w, s, mut e, n] = wgs_bbox;
    if e < w {
        e += 360.0;
    }
    let mx = 0.5 * (w + e);
    let my = 0.5 * (s + n);
    let pts = [
        (w, s),
        (e, s),
        (w, n),
        (e, n),
        (mx, s),
        (mx, n),
        (w, my),
        (e, my),
    ];
    let mut cmin = f64::INFINITY;
    let mut cmax = f64::NEG_INFINITY;
    let mut rmin = f64::INFINITY;
    let mut rmax = f64::NEG_INFINITY;
    let Some(crs_to_px) = ifd.pixel_to_crs.invert() else {
        return (1.0, 1.0);
    };
    let wrap_lo = src_crs.geographic_0_360_min_lon(&ifd.pixel_to_crs, ifd.width);
    for (mut lon, lat) in pts {
        if let Some(lo) = wrap_lo
            && lon < lo
        {
            lon += 360.0;
        }
        let (sx, sy) = src_crs.from_lonlat_deg(lon, lat);
        if sx.is_finite() && sy.is_finite() {
            let (col, row) = crs_to_px.forward(sx, sy);
            if col.is_finite() && row.is_finite() {
                cmin = cmin.min(col);
                cmax = cmax.max(col);
                rmin = rmin.min(row);
                rmax = rmax.max(row);
            }
        }
    }
    if !cmin.is_finite() || !rmin.is_finite() {
        return (1.0, 1.0);
    }
    let nat_w = (cmax - cmin).abs();
    let nat_h = (rmax - rmin).abs();
    if dx <= 1e-12 || dy <= 1e-12 || nat_w <= 1e-6 || nat_h <= 1e-6 {
        return (nat_w.max(1.0), nat_h.max(1.0));
    }
    let area_px = (nat_w * nat_h).max(1.0);
    let res = ((dx * dy) / area_px).sqrt();
    if !res.is_finite() || res <= 0.0 {
        return (nat_w, nat_h);
    }
    (dx / res, dy / res)
}

/// Compute the native pixel dimensions `(w, h)` for a WGS84 bounding box against `ifd`.
pub fn native_bbox_dims_in_crs(
    ifd: &IfdMeta,
    src_crs: &CrsModel,
    dst_crs: &CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
) -> (u32, u32) {
    let (w_f, h_f) = native_bbox_dims_in_crs_f64(ifd, src_crs, dst_crs, wgs_bbox, dst_bbox);
    let max_d = w_f.max(h_f);
    if max_d > 4096.0 && max_d.is_finite() {
        let s = 4096.0 / max_d;
        (
            (w_f * s).round().clamp(1.0, 4096.0) as u32,
            (h_f * s).round().clamp(1.0, 4096.0) as u32,
        )
    } else {
        (
            w_f.round().clamp(1.0, 4096.0) as u32,
            h_f.round().clamp(1.0, 4096.0) as u32,
        )
    }
}
