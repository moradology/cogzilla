use super::*;

fn raw_point_le(x: f64, y: f64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(21);
    buf.push(1u8); // NDR (little-endian)
    buf.extend_from_slice(&1u32.to_le_bytes()); // Point
    buf.extend_from_slice(&x.to_le_bytes());
    buf.extend_from_slice(&y.to_le_bytes());
    buf
}

fn raw_linestring_le(pts: &[[f64; 2]]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(9 + pts.len() * 16);
    buf.push(1u8);
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&(pts.len() as u32).to_le_bytes());
    for [x, y] in pts {
        buf.extend_from_slice(&x.to_le_bytes());
        buf.extend_from_slice(&y.to_le_bytes());
    }
    buf
}

fn raw_polygon_le(rings: &[&[[f64; 2]]]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.push(1u8);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(rings.len() as u32).to_le_bytes());
    for ring in rings {
        buf.extend_from_slice(&(ring.len() as u32).to_le_bytes());
        for [x, y] in *ring {
            buf.extend_from_slice(&x.to_le_bytes());
            buf.extend_from_slice(&y.to_le_bytes());
        }
    }
    buf
}

#[test]
fn wkb_decodes_little_endian_point() {
    let wkb = raw_point_le(-122.4194, 37.7749);
    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::Point([-122.4194, 37.7749]));
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_big_endian_point() {
    let mut wkb = Vec::with_capacity(21);
    wkb.push(0u8); // XDR (big-endian)
    wkb.extend_from_slice(&1u32.to_be_bytes());
    wkb.extend_from_slice(&13.4050f64.to_be_bytes());
    wkb.extend_from_slice(&52.5200f64.to_be_bytes());

    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::Point([13.4050, 52.5200]));
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_nan_point_as_null() {
    let wkb = raw_point_le(f64::NAN, f64::NAN);
    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::Null);
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_linestring() {
    let coords = [[0.0, 0.0], [1.5, 2.5], [3.0, -1.0]];
    let wkb = raw_linestring_le(&coords);
    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::LineString(coords.to_vec()));
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_empty_linestring_as_null() {
    let wkb = raw_linestring_le(&[]);
    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::Null);
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_polygon_with_hole() {
    let outer = [
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 10.0],
        [0.0, 10.0],
        [0.0, 0.0],
    ];
    let hole = [[2.0, 2.0], [2.0, 4.0], [4.0, 4.0], [4.0, 2.0], [2.0, 2.0]];
    let wkb = raw_polygon_le(&[&outer, &hole]);

    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(
        geom,
        ZoneGeometry::Polygon(vec![outer.to_vec(), hole.to_vec()])
    );
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_empty_polygon_as_null() {
    let wkb = raw_polygon_le(&[]);
    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::Null);
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_multipoint() {
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&4u32.to_le_bytes()); // MultiPoint
    wkb.extend_from_slice(&2u32.to_le_bytes());
    wkb.extend_from_slice(&raw_point_le(1.0, 2.0));
    wkb.extend_from_slice(&raw_point_le(3.0, 4.0));

    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::MultiPoint(vec![[1.0, 2.0], [3.0, 4.0]]));
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_multilinestring() {
    let l1 = [[0.0, 0.0], [1.0, 1.0]];
    let l2 = [[2.0, 2.0], [3.0, 4.0]];
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&5u32.to_le_bytes()); // MultiLineString
    wkb.extend_from_slice(&2u32.to_le_bytes());
    wkb.extend_from_slice(&raw_linestring_le(&l1));
    wkb.extend_from_slice(&raw_linestring_le(&l2));

    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(
        geom,
        ZoneGeometry::MultiLineString(vec![l1.to_vec(), l2.to_vec()])
    );
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_multipolygon() {
    let p1 = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]];
    let p2_outer = [
        [10.0, 10.0],
        [20.0, 10.0],
        [20.0, 20.0],
        [10.0, 20.0],
        [10.0, 10.0],
    ];
    let p2_hole = [
        [12.0, 12.0],
        [12.0, 14.0],
        [14.0, 14.0],
        [14.0, 12.0],
        [12.0, 12.0],
    ];
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&6u32.to_le_bytes()); // MultiPolygon
    wkb.extend_from_slice(&2u32.to_le_bytes());
    wkb.extend_from_slice(&raw_polygon_le(&[&p1]));
    wkb.extend_from_slice(&raw_polygon_le(&[&p2_outer, &p2_hole]));

    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(
        geom,
        ZoneGeometry::MultiPolygon(vec![
            vec![p1.to_vec()],
            vec![p2_outer.to_vec(), p2_hole.to_vec()],
        ])
    );
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_geometry_collection() {
    let line = [[1.0, 2.0], [3.0, 4.0]];
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&7u32.to_le_bytes()); // GeometryCollection
    wkb.extend_from_slice(&2u32.to_le_bytes());
    wkb.extend_from_slice(&raw_point_le(5.0, 6.0));
    wkb.extend_from_slice(&raw_linestring_le(&line));

    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(
        geom,
        ZoneGeometry::GeometryCollection(vec![
            ZoneGeometry::Point([5.0, 6.0]),
            ZoneGeometry::LineString(line.to_vec()),
        ])
    );
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_ewkb_srid() {
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&(1u32 | 0x2000_0000).to_le_bytes()); // Point + SRID flag
    wkb.extend_from_slice(&4326u32.to_le_bytes());
    wkb.extend_from_slice(&10.25f64.to_le_bytes());
    wkb.extend_from_slice(&(-20.5f64).to_le_bytes());

    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::Point([10.25, -20.5]));
    assert_eq!(srid, Some(4326));
}

#[test]
fn wkb_treats_ewkb_zero_srid_as_none() {
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&(1u32 | 0x2000_0000).to_le_bytes());
    wkb.extend_from_slice(&0u32.to_le_bytes());
    wkb.extend_from_slice(&1.0f64.to_le_bytes());
    wkb.extend_from_slice(&2.0f64.to_le_bytes());

    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::Point([1.0, 2.0]));
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_ewkb_xyz_drops_z() {
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&(1u32 | 0x8000_0000).to_le_bytes()); // PointZ (EWKB)
    wkb.extend_from_slice(&4.5f64.to_le_bytes());
    wkb.extend_from_slice(&8.25f64.to_le_bytes());
    wkb.extend_from_slice(&123.0f64.to_le_bytes()); // Z coordinate

    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::Point([4.5, 8.25]));
    assert_eq!(srid, None);
}

#[test]
fn wkb_decodes_iso_zm_point_drops_zm() {
    let mut wkb = Vec::new();
    wkb.push(0u8); // big-endian
    wkb.extend_from_slice(&3001u32.to_be_bytes()); // ISO PointZM
    wkb.extend_from_slice(&(-7.0f64).to_be_bytes());
    wkb.extend_from_slice(&14.0f64.to_be_bytes());
    wkb.extend_from_slice(&50.0f64.to_be_bytes()); // Z
    wkb.extend_from_slice(&99.0f64.to_be_bytes()); // M

    let (geom, srid) = wkb_to_zone_geometry(&wkb).unwrap();
    assert_eq!(geom, ZoneGeometry::Point([-7.0, 14.0]));
    assert_eq!(srid, None);
}

#[test]
fn wkb_rejects_empty_buffer() {
    let err = wkb_to_zone_geometry(&[]).unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[test]
fn wkb_rejects_invalid_byte_order_tag() {
    let wkb = [2u8, 1, 0, 0, 0];
    let err = wkb_to_zone_geometry(&wkb).unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(ref m) if m.contains("byte order")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn wkb_rejects_truncated_point_payload() {
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&1u32.to_le_bytes());
    wkb.extend_from_slice(&1.0f64.to_le_bytes()); // missing Y coordinate

    let err = wkb_to_zone_geometry(&wkb).unwrap_err();
    assert!(matches!(err, IoError::InvalidZone(_)));
}

#[test]
fn wkb_rejects_unknown_geometry_type() {
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&99u32.to_le_bytes());

    let err = wkb_to_zone_geometry(&wkb).unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(ref m) if m.contains("unsupported WKB geometry type")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn wkb_rejects_linestring_vertex_count_exceeding_payload() {
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&2u32.to_le_bytes()); // LineString
    wkb.extend_from_slice(&50u32.to_le_bytes()); // claims 50 points, 0 bytes follow

    let err = wkb_to_zone_geometry(&wkb).unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(ref m) if m.contains("exceeds payload")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn wkb_rejects_nesting_depth_exceeding_limit() {
    // MAX_WKB_DEPTH is 8; nest 10 GeometryCollections around a Point.
    let mut wkb = raw_point_le(0.0, 0.0);
    for _ in 0..10 {
        let mut outer = Vec::with_capacity(9 + wkb.len());
        outer.push(1u8);
        outer.extend_from_slice(&7u32.to_le_bytes());
        outer.extend_from_slice(&1u32.to_le_bytes());
        outer.extend_from_slice(&wkb);
        wkb = outer;
    }
    let err = wkb_to_zone_geometry(&wkb).unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(ref m) if m.contains("nesting depth")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn wkb_rejects_wrong_child_type_in_multipolygon() {
    let mut wkb = Vec::new();
    wkb.push(1u8);
    wkb.extend_from_slice(&6u32.to_le_bytes()); // MultiPolygon
    wkb.extend_from_slice(&1u32.to_le_bytes());
    wkb.extend_from_slice(&raw_point_le(1.0, 2.0)); // Point instead of Polygon

    let err = wkb_to_zone_geometry(&wkb).unwrap_err();
    assert!(
        matches!(err, IoError::InvalidZone(ref m) if m.contains("MultiPolygon")),
        "unexpected error: {err:?}"
    );
}
