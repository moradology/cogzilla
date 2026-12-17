//! Little-endian ISO WKB encoders for ML exports and Parquet fixtures.
// Adapted from parqour 0.2 test_support/encode.rs.

/// Append an ISO little-endian WKB `Point` (`wkbType = 1`) into `out`.
pub fn encode_wkb_point_into(x: f64, y: f64, out: &mut Vec<u8>) {
    out.reserve(21);
    out.push(1u8);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&x.to_le_bytes());
    out.extend_from_slice(&y.to_le_bytes());
}

/// Encode an ISO little-endian WKB `Point` (`wkbType = 1`).
pub fn encode_wkb_point(x: f64, y: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(21);
    encode_wkb_point_into(x, y, &mut out);
    out
}

/// Append an ISO little-endian WKB `Polygon` (`wkbType = 3`) from `[exterior, hole1, ...]` into `out`.
///
/// Rings with at least 2 points are automatically closed if `first != last`.
pub fn encode_wkb_polygon_into<R: AsRef<[[f64; 2]]>>(rings: &[R], out: &mut Vec<u8>) {
    out.reserve(polygon_size(rings));
    write_polygon(out, rings);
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

/// Append an ISO little-endian WKB `MultiPolygon` (`wkbType = 6`) into `out`.
pub fn encode_wkb_multipolygon_into<P, R>(polygons: &[P], out: &mut Vec<u8>)
where
    P: AsRef<[R]>,
    R: AsRef<[[f64; 2]]>,
{
    out.reserve(
        9 + polygons
            .iter()
            .map(|p| polygon_size(p.as_ref()))
            .sum::<usize>(),
    );
    out.push(1u8);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&(polygons.len() as u32).to_le_bytes());
    for poly in polygons {
        write_polygon(out, poly.as_ref());
    }
}

/// Encode an ISO little-endian WKB `MultiPolygon` (`wkbType = 6`).
pub fn encode_wkb_multipolygon<P, R>(polygons: &[P]) -> Vec<u8>
where
    P: AsRef<[R]>,
    R: AsRef<[[f64; 2]]>,
{
    let mut out = Vec::new();
    encode_wkb_multipolygon_into(polygons, &mut out);
    out
}

/// Append an axis-aligned bounding box as a CCW WKB `Polygon` into `out`.
///
/// Accepts either a typed [`parqour::Bbox2D`] or `[xmin, ymin, xmax, ymax]`.
pub fn encode_wkb_bbox_polygon_into(bbox: impl Into<parqour::Bbox2D>, out: &mut Vec<u8>) {
    let [xmin, ymin, xmax, ymax] = bbox.into().to_xy_array();
    let ring = [
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
        [xmin, ymin],
    ];
    encode_wkb_polygon_into(&[ring], out);
}

/// Encode an axis-aligned bounding box as a CCW WKB `Polygon`.
///
/// Accepts either a typed [`parqour::Bbox2D`] or `[xmin, ymin, xmax, ymax]`.
pub fn encode_wkb_bbox_polygon(bbox: impl Into<parqour::Bbox2D>) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + 4 + 5 * 16);
    encode_wkb_bbox_polygon_into(bbox, &mut out);
    out
}
