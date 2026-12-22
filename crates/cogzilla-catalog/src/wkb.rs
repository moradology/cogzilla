//! Little-endian ISO WKB encoders for ML exports and Parquet fixtures.
// Adapted from parqour 0.2 test_support/encode.rs.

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
pub fn encode_wkb_polygon<R: AsRef<[[f64; 2]]>>(rings: &[R]) -> Vec<u8> {
    let mut out = Vec::with_capacity(polygon_size(rings));
    write_polygon(&mut out, rings);
    out
}

fn polygon_size<R: AsRef<[[f64; 2]]>>(rings: &[R]) -> usize {
    9 + rings
        .iter()
        .map(|r| {
            let ring = r.as_ref();
            4 + 16 * (ring.len() + usize::from(needs_close(ring)))
        })
        .sum::<usize>()
}

fn needs_close<T: PartialEq>(ring: &[T]) -> bool {
    ring.len() >= 2 && ring.first() != ring.last()
}

fn write_polygon<R: AsRef<[[f64; 2]]>>(out: &mut Vec<u8>, rings: &[R]) {
    out.push(1u8);
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(rings.len() as u32).to_le_bytes());
    for ring in rings {
        let ring = ring.as_ref();
        let needs_close = needs_close(ring);
        let n_pts = ring.len() + usize::from(needs_close);
        out.extend_from_slice(&(n_pts as u32).to_le_bytes());
        // Convert a block at a time so each append has one capacity check.
        // On little-endian machines these conversions are plain copies.
        let (blocks, tail) = ring.as_chunks::<16>();
        for block in blocks {
            let bytes = block.map(|point| point.map(f64::to_le_bytes));
            out.extend_from_slice(bytes.as_flattened().as_flattened());
        }
        for point in tail {
            out.extend_from_slice(point.map(f64::to_le_bytes).as_flattened());
        }
        if needs_close {
            let first = ring[0];
            out.extend_from_slice(&first[0].to_le_bytes());
            out.extend_from_slice(&first[1].to_le_bytes());
        }
    }
}

/// Encode an ISO little-endian WKB `MultiPolygon` (`wkbType = 6`).
pub fn encode_wkb_multipolygon<P, R>(polygons: &[P]) -> Vec<u8>
where
    P: AsRef<[R]>,
    R: AsRef<[[f64; 2]]>,
{
    let mut out = Vec::with_capacity(
        9 + polygons
            .iter()
            .map(|p| polygon_size(p.as_ref()))
            .sum::<usize>(),
    );
    out.push(1u8);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&(polygons.len() as u32).to_le_bytes());
    for poly in polygons {
        write_polygon(&mut out, poly.as_ref());
    }
    out
}

/// Encode an axis-aligned bounding box as a CCW WKB `Polygon`.
///
/// Accepts either a typed [`parqour::Bbox2D`] or `[xmin, ymin, xmax, ymax]`.
pub fn encode_wkb_bbox_polygon(bbox: impl Into<parqour::Bbox2D>) -> Vec<u8> {
    let [xmin, ymin, xmax, ymax] = bbox.into().to_xy_array();
    let ring = [
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
        [xmin, ymin],
    ];
    encode_wkb_polygon(&[ring])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u32_at(bytes: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
    }

    fn f64_at(bytes: &[u8], off: usize) -> f64 {
        f64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
    }

    #[test]
    fn encodes_point_polygon_with_hole_multipolygon_and_bbox() {
        let pt = encode_wkb_point(12.5, -3.25);
        assert_eq!(pt.len(), 21);
        assert_eq!(pt[0], 1);
        assert_eq!(u32_at(&pt, 1), 1);
        assert_eq!((f64_at(&pt, 5), f64_at(&pt, 13)), (12.5, -3.25));

        // Open exterior ring auto-closes; hole ring already closed.
        let exterior = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let hole = vec![[2.0, 2.0], [2.0, 8.0], [8.0, 8.0], [8.0, 2.0], [2.0, 2.0]];
        let poly = encode_wkb_polygon(&[exterior.clone(), hole.clone()]);
        assert_eq!(poly[0], 1);
        assert_eq!(u32_at(&poly, 1), 3);
        assert_eq!(u32_at(&poly, 5), 2);
        assert_eq!(u32_at(&poly, 9), 5);
        assert_eq!(
            (f64_at(&poly, 13 + 4 * 16), f64_at(&poly, 13 + 4 * 16 + 8)),
            (0.0, 0.0)
        );
        assert_eq!(u32_at(&poly, 13 + 5 * 16), 5);
        assert_eq!(poly.len(), 9 + (4 + 5 * 16) + (4 + 5 * 16));

        let mp = encode_wkb_multipolygon(&[vec![exterior], vec![hole]]);
        assert_eq!(mp[0], 1);
        assert_eq!(u32_at(&mp, 1), 6);
        assert_eq!(u32_at(&mp, 5), 2);
        assert_eq!(mp.len(), 9 + 2 * (9 + 4 + 5 * 16));

        let bb = encode_wkb_bbox_polygon([1.0, 2.0, 3.0, 4.0]);
        assert_eq!(bb.len(), 9 + 4 + 5 * 16);
        assert_eq!(u32_at(&bb, 1), 3);
        assert_eq!(u32_at(&bb, 5), 1);
        assert_eq!(u32_at(&bb, 9), 5);
        assert_eq!((f64_at(&bb, 13), f64_at(&bb, 21)), (1.0, 2.0));
        assert_eq!((f64_at(&bb, 45), f64_at(&bb, 53)), (3.0, 4.0));
    }
}
