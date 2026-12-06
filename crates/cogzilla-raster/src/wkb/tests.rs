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
