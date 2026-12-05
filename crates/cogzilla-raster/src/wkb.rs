//! Pure-Rust, zero-`unsafe`, bounds-checked ISO WKB / EWKB streaming decoder and LE encoders.

use std::fmt;

/// Maximum nesting depth for recursive WKB collections (`Multi*` / `GeometryCollection`).
pub const MAX_WKB_DEPTH: u8 = 8;

/// Simple-feature ISO WKB geometry kinds (`1..=7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WkbKind {
    Point,
    LineString,
    Polygon,
    MultiPoint,
    MultiLineString,
    MultiPolygon,
    GeometryCollection,
}

impl WkbKind {
    fn from_code(code: u32) -> Option<Self> {
        match code {
            1 => Some(Self::Point),
            2 => Some(Self::LineString),
            3 => Some(Self::Polygon),
            4 => Some(Self::MultiPoint),
            5 => Some(Self::MultiLineString),
            6 => Some(Self::MultiPolygon),
            7 => Some(Self::GeometryCollection),
            _ => None,
        }
    }

    fn expected_child_code(self) -> Option<u32> {
        match self {
            Self::MultiPoint => Some(1),
            Self::MultiLineString => Some(2),
            Self::MultiPolygon => Some(3),
            _ => None,
        }
    }
}

/// Structured error returned when decoding an ISO WKB / EWKB geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WkbDecodeError {
    /// Valid ISO WKB geometry type outside the supported simple-feature subset (`kind > 7`).
    UnsupportedType(String),
    /// Geometry contains a non-finite coordinate (`NaN` or `±Inf` outside `POINT EMPTY`).
    NonFinite(String),
    /// Genuinely empty, truncated, corrupted, over-nested, or trailing-garbage WKB payload.
    Malformed(String),
}

impl fmt::Display for WkbDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedType(msg) | Self::NonFinite(msg) | Self::Malformed(msg) => {
                f.write_str(msg)
            }
        }
    }
}

impl std::error::Error for WkbDecodeError {}

/// Bounds-checked iterator over 2D `[x, y]` coordinates in a validated WKB vertex slice.
#[derive(Debug, Clone)]
pub struct WkbCoordIter<'a> {
    bytes: &'a [u8],
    stride: usize,
    little: bool,
}

impl Iterator for WkbCoordIter<'_> {
    type Item = [f64; 2];

    #[inline]
    fn next(&mut self) -> Option<[f64; 2]> {
        let (chunk, rest) = self.bytes.split_at_checked(self.stride)?;
        self.bytes = rest;
        let xb: [u8; 8] = chunk.get(0..8)?.try_into().ok()?;
        let yb: [u8; 8] = chunk.get(8..16)?.try_into().ok()?;
        Some(if self.little {
            [f64::from_le_bytes(xb), f64::from_le_bytes(yb)]
        } else {
            [f64::from_be_bytes(xb), f64::from_be_bytes(yb)]
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.bytes.len() / self.stride;
        (n, Some(n))
    }
}

impl ExactSizeIterator for WkbCoordIter<'_> {}

/// Streaming callback interface for [`walk_wkb`].
pub trait WkbVisitor {
    fn on_srid(&mut self, _srid: u32) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    fn on_point(&mut self, _xy: [f64; 2]) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    fn on_linestring(&mut self, _coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    fn begin_polygon(&mut self, _num_rings: usize) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    fn on_ring(&mut self, _coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    fn end_polygon(&mut self) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    fn begin_collection(
        &mut self,
        _kind: WkbKind,
        _num_children: usize,
    ) -> Result<(), WkbDecodeError> {
        Ok(())
    }
    fn end_collection(&mut self, _kind: WkbKind) -> Result<(), WkbDecodeError> {
        Ok(())
    }
}

/// Walk one ISO WKB / EWKB geometry from `wkb`, invoking `visitor` for each element.
///
/// When `enforce_child_kind` is `true`, children of `MultiPoint`, `MultiLineString`, and
/// `MultiPolygon` must carry the matching WKB type tag. Returns the number of bytes consumed.
pub fn walk_wkb(
    wkb: &[u8],
    enforce_child_kind: bool,
    visitor: &mut impl WkbVisitor,
) -> Result<usize, WkbDecodeError> {
    if wkb.is_empty() {
        return Err(WkbDecodeError::Malformed("empty WKB geometry buffer".into()));
    }
    let mut cursor = WkbCursor {
        bytes: wkb,
        at: 0,
        enforce_child_kind,
    };
    cursor.walk_geometry(visitor, None, 0)?;
    Ok(cursor.at)
}

struct WkbCursor<'a> {
    bytes: &'a [u8],
    at: usize,
    enforce_child_kind: bool,
}

impl<'a> WkbCursor<'a> {
    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.at)
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], WkbDecodeError> {
        let end = self
            .at
            .checked_add(n)
            .ok_or_else(|| WkbDecodeError::Malformed("WKB offset overflow".into()))?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| WkbDecodeError::Malformed("truncated WKB geometry payload".into()))?;
        self.at = end;
        Ok(slice)
    }

    #[inline]
    fn u32(&mut self, little: bool) -> Result<u32, WkbDecodeError> {
        let b: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| WkbDecodeError::Malformed("truncated WKB geometry payload".into()))?;
        Ok(if little { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
    }

    fn take_coords(
        &mut self,
        count: usize,
        point_bytes: usize,
        little: bool,
        overflow_msg: &'static str,
        trunc_msg: &'static str,
    ) -> Result<WkbCoordIter<'a>, WkbDecodeError> {
        let need = count
            .checked_mul(point_bytes)
            .ok_or_else(|| WkbDecodeError::Malformed(overflow_msg.into()))?;
        if need > self.remaining() {
            return Err(WkbDecodeError::Malformed(trunc_msg.into()));
        }
        let bytes = self.take(need)?;
        Ok(WkbCoordIter {
            bytes,
            stride: point_bytes,
            little,
        })
    }

    fn walk_geometry(
        &mut self,
        visitor: &mut impl WkbVisitor,
        expected_kind: Option<u32>,
        depth: u8,
    ) -> Result<(), WkbDecodeError> {
        if depth > MAX_WKB_DEPTH {
            return Err(WkbDecodeError::Malformed(
                "WKB geometry nesting depth exceeds limit".into(),
            ));
        }
        let little = match self.take(1)?[0] {
            0 => false,
            1 => true,
            order => {
                return Err(WkbDecodeError::Malformed(format!(
                    "invalid WKB byte order tag {order}"
                )));
            }
        };
        let code = self.u32(little)?;
        let (has_z, has_m, has_srid) = (
            code & 0x8000_0000 != 0,
            code & 0x4000_0000 != 0,
            code & 0x2000_0000 != 0,
        );
        let plain = code & 0x0FFF_FFFF;
        let (kind_code, iso_dims) = match plain / 1000 {
            0 => (plain, 0),
            1 | 2 => (plain % 1000, 1),
            3 => (plain % 1000, 2),
            _ => {
                return Err(WkbDecodeError::Malformed(format!(
                    "unsupported WKB geometry type code {code}"
                )));
            }
        };
        if let Some(expected) = expected_kind
            && kind_code != expected
        {
            return Err(WkbDecodeError::Malformed(format!(
                "unexpected child WKB geometry type {kind_code}, expected {expected}"
            )));
        }
        let point_bytes = (2 + iso_dims + usize::from(has_z) + usize::from(has_m)) * 8;
        if has_srid {
            let srid = self.u32(little)?;
            visitor.on_srid(srid)?;
        }
        let kind = match WkbKind::from_code(kind_code) {
            Some(k) => k,
            None if kind_code == 0 => {
                return Err(WkbDecodeError::Malformed("invalid WKB geometry type 0".into()));
            }
            None => {
                return Err(WkbDecodeError::UnsupportedType(format!(
                    "unsupported WKB geometry type {kind_code}"
                )));
            }
        };
        match kind {
            WkbKind::Point => {
                let mut iter = self.take_coords(
                    1,
                    point_bytes,
                    little,
                    "WKB Point offset overflow",
                    "truncated WKB geometry payload",
                )?;
                let xy = iter.next().ok_or_else(|| {
                    WkbDecodeError::Malformed("truncated WKB geometry payload".into())
                })?;
                visitor.on_point(xy)
            }
            WkbKind::LineString => {
                let n = self.u32(little)? as usize;
                let coords = self.take_coords(
                    n,
                    point_bytes,
                    little,
                    "WKB LineString vertex count overflow",
                    "truncated WKB LineString: vertex count exceeds payload",
                )?;
                visitor.on_linestring(coords)
            }
            WkbKind::Polygon => {
                let rings = self.u32(little)? as usize;
                let min_hdr = rings.checked_mul(4).ok_or_else(|| {
                    WkbDecodeError::Malformed("WKB Polygon ring count overflow".into())
                })?;
                if min_hdr > self.remaining() {
                    return Err(WkbDecodeError::Malformed(
                        "truncated WKB Polygon: ring count exceeds payload".into(),
                    ));
                }
                visitor.begin_polygon(rings)?;
                for _ in 0..rings {
                    let n = self.u32(little)? as usize;
                    let coords = self.take_coords(
                        n,
                        point_bytes,
                        little,
                        "WKB Polygon ring vertex count overflow",
                        "truncated WKB Polygon ring: vertex count exceeds payload",
                    )?;
                    visitor.on_ring(coords)?;
                }
                visitor.end_polygon()
            }
            WkbKind::MultiPoint
            | WkbKind::MultiLineString
            | WkbKind::MultiPolygon
            | WkbKind::GeometryCollection => {
                let n = self.u32(little)? as usize;
                if n > self.remaining() / 5 {
                    return Err(WkbDecodeError::Malformed(
                        "truncated WKB collection: child count exceeds payload".into(),
                    ));
                }
                let child_expected = self.enforce_child_kind.then(|| kind.expected_child_code()).flatten();
                visitor.begin_collection(kind, n)?;
                for _ in 0..n {
                    self.walk_geometry(visitor, child_expected, depth + 1)?;
                }
                visitor.end_collection(kind)
            }
        }
    }
}

/// Encode an ISO little-endian WKB `Point` (`wkbType = 1`).
pub fn encode_wkb_point(x: f64, y: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(21);
    out.push(1u8);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&x.to_le_bytes());
    out.extend_from_slice(&y.to_le_bytes());
    out
}

/// Encode an ISO little-endian WKB `Polygon` (`wkbType = 3`) from `[exterior, hole1, ...]`.
/// Rings with at least 2 points are automatically closed if `first != last`.
pub fn encode_wkb_polygon(rings: &[Vec<[f64; 2]>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(1u8);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(rings.len() as u32).to_le_bytes());
    for ring in rings {
        let needs_close = ring.len() >= 2 && ring.first() != ring.last();
        let n_pts = ring.len() + usize::from(needs_close);
        out.extend_from_slice(&(n_pts as u32).to_le_bytes());
        for pt in ring {
            out.extend_from_slice(&pt[0].to_le_bytes());
            out.extend_from_slice(&pt[1].to_le_bytes());
        }
        if needs_close {
            let first = ring[0];
            out.extend_from_slice(&first[0].to_le_bytes());
            out.extend_from_slice(&first[1].to_le_bytes());
        }
    }
    out
}

/// Encode an ISO little-endian WKB `MultiPolygon` (`wkbType = 6`).
pub fn encode_wkb_multipolygon(polygons: &[Vec<Vec<[f64; 2]>>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(1u8);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&(polygons.len() as u32).to_le_bytes());
    for poly in polygons {
        out.extend_from_slice(&encode_wkb_polygon(poly));
    }
    out
}

/// Encode an axis-aligned `[xmin, ymin, xmax, ymax]` bounding box as a CCW WKB `Polygon`.
pub fn encode_wkb_bbox_polygon(bbox: [f64; 4]) -> Vec<u8> {
    let [xmin, ymin, xmax, ymax] = bbox;
    encode_wkb_polygon(&[vec![
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
        [xmin, ymin],
    ]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Counter {
        points: usize,
        coords: usize,
        polygons: usize,
        rings: usize,
        srids: Vec<u32>,
    }

    impl WkbVisitor for Counter {
        fn on_srid(&mut self, srid: u32) -> Result<(), WkbDecodeError> {
            self.srids.push(srid);
            Ok(())
        }
        fn on_point(&mut self, _xy: [f64; 2]) -> Result<(), WkbDecodeError> {
            self.points += 1;
            Ok(())
        }
        fn on_linestring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
            self.coords += coords.len();
            Ok(())
        }
        fn begin_polygon(&mut self, _num_rings: usize) -> Result<(), WkbDecodeError> {
            self.polygons += 1;
            Ok(())
        }
        fn on_ring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
            self.rings += 1;
            self.coords += coords.len();
            Ok(())
        }
    }

    #[test]
    fn encoders_roundtrip_and_truncated_srid_on_unsupported_type_is_malformed() {
        let pt = encode_wkb_point(12.5, -34.25);
        let mut c = Counter::default();
        assert_eq!(walk_wkb(&pt, true, &mut c), Ok(pt.len()));
        assert_eq!(c.points, 1);

        let poly = encode_wkb_bbox_polygon([0.0, 1.0, 2.0, 3.0]);
        let mut c = Counter::default();
        assert_eq!(walk_wkb(&poly, true, &mut c), Ok(poly.len()));
        assert_eq!((c.polygons, c.rings, c.coords), (1, 1, 5));

        let mp = encode_wkb_multipolygon(&[
            vec![vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]],
            vec![vec![[2.0, 2.0], [3.0, 2.0], [2.0, 3.0], [2.0, 2.0]]],
        ]);
        let mut c = Counter::default();
        assert_eq!(walk_wkb(&mp, true, &mut c), Ok(mp.len()));
        assert_eq!((c.polygons, c.rings, c.coords), (2, 2, 8));

        // CircularString (type 8) with EWKB SRID flag: 0..=3 trailing SRID bytes must be
        // Malformed, while a complete 4-byte SRID returns UnsupportedType.
        let hdr = [1u8, 8, 0, 0, 0x20];
        for extra in 0..=3 {
            let mut buf = hdr.to_vec();
            buf.extend(std::iter::repeat_n(0u8, extra));
            assert!(matches!(
                walk_wkb(&buf, true, &mut Counter::default()),
                Err(WkbDecodeError::Malformed(_))
            ));
        }
        let mut full = hdr.to_vec();
        full.extend_from_slice(&4326u32.to_le_bytes());
        assert!(matches!(
            walk_wkb(&full, true, &mut Counter::default()),
            Err(WkbDecodeError::UnsupportedType(_))
        ));
    }

    #[test]
    fn big_endian_ewkb_srid_and_depth_bounds() {
        let mut be = vec![0u8];
        be.extend_from_slice(&(1u32 | 0x8000_0000 | 0x2000_0000).to_be_bytes());
        be.extend_from_slice(&4326u32.to_be_bytes());
        be.extend_from_slice(&1.0f64.to_be_bytes());
        be.extend_from_slice(&2.0f64.to_be_bytes());
        be.extend_from_slice(&3.0f64.to_be_bytes());
        be.push(0xFF);
        let mut c = Counter::default();
        assert_eq!(walk_wkb(&be, true, &mut c), Ok(be.len() - 1));
        assert_eq!((c.srids, c.points), (vec![4326], 1));

        let make_nested = |levels: usize| {
            let mut b = Vec::new();
            for _ in 0..levels {
                b.push(1u8);
                b.extend_from_slice(&7u32.to_le_bytes());
                b.extend_from_slice(&1u32.to_le_bytes());
            }
            b.extend_from_slice(&encode_wkb_point(0.0, 0.0));
            b
        };
        assert!(walk_wkb(&make_nested(8), true, &mut Counter::default()).is_ok());
        assert!(matches!(
            walk_wkb(&make_nested(9), true, &mut Counter::default()),
            Err(WkbDecodeError::Malformed(_))
        ));
    }
}
