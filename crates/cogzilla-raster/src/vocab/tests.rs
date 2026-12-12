use super::*;

#[test]
fn bounds_constructors_conversions_and_geometry() {
    let b = Bounds::new(-122.5, 37.5, -122.0, 38.0);
    assert!(b.is_finite());
    assert_eq!(b.to_array(), [-122.5, 37.5, -122.0, 38.0]);
    assert_eq!(Bounds::from_array([-122.5, 37.5, -122.0, 38.0]), b);
    let arr: [f64; 4] = b.into();
    assert_eq!(Bounds::from(arr), b);

    assert!((b.width() - 0.5).abs() < 1e-12);
    assert!((b.height() - 0.5).abs() < 1e-12);
    assert_eq!(b.center(), (-122.25, 37.75));

    assert!(b.contains(-122.25, 37.75));
    assert!(b.contains(-122.5, 37.5));
    assert!(b.contains(-122.0, 38.0));
    assert!(!b.contains(-122.6, 37.75));
    assert!(!b.contains(-122.25, 38.1));

    // try_new validates finiteness and ordering
    assert_eq!(Bounds::try_new(0.0, 0.0, 10.0, 20.0), Some(Bounds::new(0.0, 0.0, 10.0, 20.0)));
    assert_eq!(Bounds::try_new(5.0, 5.0, 5.0, 5.0), Some(Bounds::new(5.0, 5.0, 5.0, 5.0)));
    assert_eq!(Bounds::try_new(10.0, 0.0, 0.0, 20.0), None);
    assert_eq!(Bounds::try_new(0.0, 20.0, 10.0, 0.0), None);
    assert_eq!(Bounds::try_new(f64::NAN, 0.0, 10.0, 20.0), None);
    assert_eq!(Bounds::try_new(0.0, 0.0, f64::INFINITY, 20.0), None);
    assert!(!Bounds::new(0.0, f64::NEG_INFINITY, 1.0, 1.0).is_finite());

    // union & expand
    let other = Bounds::new(-123.0, 37.0, -122.2, 37.8);
    assert_eq!(b.union(other), Bounds::new(-123.0, 37.0, -122.0, 38.0));
    assert_eq!(b.expand(0.5, 1.0), Bounds::new(-123.0, 36.5, -121.5, 39.0));

    // planar intersects
    assert!(b.intersects(other));
    assert!(b.intersects(Bounds::new(-122.0, 38.0, -121.0, 39.0))); // touching corner
    assert!(!b.intersects(Bounds::new(-121.9, 37.5, -121.0, 38.0)));
}

#[test]
fn directed_lon_spans_and_largest_gap() {
    let arc = |w, e| LonSpan::from_west_east(w, e).unwrap();
    let globe = arc(-180.0, 180.0);
    assert_eq!(globe.width(), 360.0);
    assert_eq!(arc(180.0, -180.0).width(), 0.0);
    assert_eq!(arc(530.0, -170.0), arc(170.0, 190.0));
    for west in [-76.001, -76.013] {
        let edge = arc(west, 180.0);
        assert!(edge.parts().eq([(west, 180.0)]));
        assert!(edge.intersects(arc(-180.0, -180.0)));
    }
    assert!(LonSpan::from_west_east(f64::INFINITY, 0.0).is_none());
    assert_eq!(LonSpan::enclosing([]), None);
    assert_eq!(LonSpan::enclosing([arc(-180.0, 0.0), arc(0.0, 180.0)]), Some(globe));
    // Equal gaps around antipodal points select the lower west.
    assert_eq!(LonSpan::enclosing([arc(90.0, 90.0), arc(-90.0, -90.0)]), Some(arc(-90.0, 90.0)));
}

#[test]
fn bounds_intersects_wgs84_antimeridian() {
    // Standard non-crossing boxes
    let sf = Bounds::new(-123.0, 37.0, -122.0, 38.0);
    let bay = Bounds::new(-122.5, 37.5, -121.5, 38.5);
    let nyc = Bounds::new(-74.5, 40.5, -73.5, 41.0);
    assert!(sf.intersects_wgs84(bay));
    assert!(!sf.intersects_wgs84(nyc));

    // RFC 7946 antimeridian crossing: [170, -10, -170, 10]
    let fiji_rfc = Bounds::new(170.0, -10.0, -170.0, 10.0);
    // Overlaps eastern side (170..180)
    assert!(fiji_rfc.intersects_wgs84(Bounds::new(165.0, -5.0, 172.0, 5.0)));
    // Overlaps western side (-180..-170)
    assert!(fiji_rfc.intersects_wgs84(Bounds::new(-175.0, -5.0, -165.0, 5.0)));
    // Does not overlap Pacific interior (-160..160)
    assert!(!fiji_rfc.intersects_wgs84(Bounds::new(-160.0, -5.0, 160.0, 5.0)));
    // Disjoint latitude
    assert!(!fiji_rfc.intersects_wgs84(Bounds::new(175.0, 20.0, 180.0, 30.0)));

    // Unwrapped 0..360° representation [170, -10, 190, 10] matches west-antimeridian [-190, -10, -170, 10]
    let fiji_unwrapped = Bounds::new(170.0, -10.0, 190.0, 10.0);
    let fiji_neg = Bounds::new(-190.0, -10.0, -170.0, 10.0);
    assert!(fiji_unwrapped.intersects_wgs84(fiji_neg));
    assert!(fiji_unwrapped.intersects_wgs84(Bounds::new(-175.0, 0.0, -165.0, 5.0)));
    assert!(!fiji_unwrapped.intersects_wgs84(Bounds::new(-160.0, -5.0, 160.0, 5.0)));

    // 0..360° box [200, 10, 220, 20] == [-160, 10, -140, 20]
    let box_360 = Bounds::new(200.0, 10.0, 220.0, 20.0);
    assert!(box_360.intersects_wgs84(Bounds::new(-155.0, 15.0, -145.0, 25.0)));
    assert!(!box_360.intersects_wgs84(Bounds::new(-130.0, 15.0, -120.0, 25.0)));

    // Seam touching at ±180°
    let east_edge = Bounds::new(170.0, -10.0, 180.0, 10.0);
    let west_edge = Bounds::new(-180.0, -10.0, -170.0, 10.0);
    assert!(east_edge.intersects_wgs84(west_edge));

    // Global bounds intersect anything with overlapping latitude
    let global_180 = Bounds::new(-180.0, -90.0, 180.0, 90.0);
    let global_360 = Bounds::new(0.0, -90.0, 360.0, 90.0);
    assert!(global_180.intersects_wgs84(fiji_rfc));
    assert!(global_360.intersects_wgs84(sf));

    // Non-finite returns false
    assert!(!Bounds::new(f64::NAN, 0.0, 10.0, 10.0).intersects_wgs84(global_180));
}

#[test]
fn size_operations_and_conversions() {
    let s = Size::new(512, 256);
    assert_eq!(s.pixel_count(), 131_072);
    assert!(!s.is_empty());

    let sq = Size::square(256);
    assert_eq!(sq, Size::new(256, 256));
    assert_eq!(sq.pixel_count(), 65_536);

    assert!(Size::new(0, 256).is_empty());
    assert!(Size::new(256, 0).is_empty());
    assert_eq!(Size::new(u32::MAX, u32::MAX).pixel_count(), (u32::MAX as u64) * (u32::MAX as u64));

    let tuple: (u32, u32) = s.into();
    assert_eq!(tuple, (512, 256));
    assert_eq!(Size::from(tuple), s);
}

#[test]
fn value_range_operations_and_conversions() {
    let r = ValueRange::new(0.0, 10_000.0);
    assert!(r.is_valid());
    assert!(ValueRange::new(5.0, 5.0).is_valid());
    assert!(!ValueRange::new(10.0, 0.0).is_valid());
    assert!(!ValueRange::new(f32::NAN, 1.0).is_valid());
    assert!(!ValueRange::new(0.0, f32::INFINITY).is_valid());

    let tuple: (f32, f32) = r.into();
    assert_eq!(tuple, (0.0, 10_000.0));
    assert_eq!(ValueRange::from(tuple), r);
}

#[test]
fn crs_display_and_from_str_roundtrip() {
    // Constants & EPSG
    assert_eq!(Crs::WGS84, Crs::Epsg(4326));
    assert_eq!(Crs::WEB_MERCATOR, Crs::Epsg(3857));
    assert_eq!(Crs::WGS84.epsg(), Some(4326));
    assert_eq!(Crs::WGS84.to_string(), "EPSG:4326");
    assert_eq!(Crs::from_str("EPSG:4326").unwrap(), Crs::WGS84);
    assert_eq!(Crs::from_str("epsg:32610").unwrap(), Crs::Epsg(32610));
    assert_eq!(Crs::from_str(&Crs::Epsg(32610).to_string()).unwrap(), Crs::Epsg(32610));

    // OGC:CRS84 and OGC URIs / URNs
    assert_eq!(Crs::from_str("OGC:CRS84").unwrap(), Crs::WGS84);
    assert_eq!(Crs::from_str("CRS:84").unwrap(), Crs::WGS84);
    assert_eq!(Crs::from_str("CRS84").unwrap(), Crs::WGS84);
    assert_eq!(
        Crs::from_str("http://www.opengis.net/def/crs/OGC/1.3/CRS84").unwrap(),
        Crs::WGS84
    );
    assert_eq!(
        Crs::from_str("urn:ogc:def:crs:OGC:1.3:CRS84").unwrap(),
        Crs::WGS84
    );
    assert_eq!(
        Crs::from_str("http://www.opengis.net/def/crs/EPSG/0/32610").unwrap(),
        Crs::Epsg(32610)
    );
    assert_eq!(
        Crs::from_str("urn:ogc:def:crs:EPSG::3857").unwrap(),
        Crs::WEB_MERCATOR
    );
    assert_eq!(Crs::from_str("ESRI:102100").unwrap(), Crs::WEB_MERCATOR);

    // WKT round-trip
    let wkt = r#"PROJCS["WGS 84 / Pseudo-Mercator",AUTHORITY["EPSG","3857"]]"#;
    let parsed_wkt = Crs::from_str(wkt).unwrap();
    assert_eq!(parsed_wkt, Crs::Wkt(wkt.to_string()));
    assert_eq!(parsed_wkt.epsg(), None);
    assert_eq!(parsed_wkt.to_string(), wkt);
    assert_eq!(Crs::from_str(&parsed_wkt.to_string()).unwrap(), parsed_wkt);

    // PROJ4 round-trip
    let proj = "+proj=utm +zone=10 +datum=WGS84 +units=m +no_defs";
    let parsed_proj = Crs::from_str(proj).unwrap();
    assert_eq!(parsed_proj, Crs::Proj4(proj.to_string()));
    assert_eq!(parsed_proj.epsg(), None);
    assert_eq!(parsed_proj.to_string(), proj);
    assert_eq!(Crs::from_str(&parsed_proj.to_string()).unwrap(), parsed_proj);

    // Invalid inputs
    assert!(Crs::from_str("").is_err());
    assert!(Crs::from_str("   ").is_err());
    assert!(Crs::from_str("EPSG:0").is_err());
    assert!(Crs::from_str("EPSG:abc").is_err());
    assert!(Crs::from_str("not-a-crs").is_err());
}

#[test]
fn byte_range_constructors_methods_and_edge_cases() {
    let r = ByteRange::from_start_end(100, 356).unwrap();
    assert_eq!(r.start, 100);
    assert_eq!(r.end, 356);
    assert_eq!(r.len(), 256);
    assert!(!r.is_empty());
    assert_eq!(r.to_offset_len(), (100, 256));
    assert_eq!(r.to_string(), "bytes 100..356");

    // Equivalent construction via offset + len
    let r2 = ByteRange::from_offset_len(100, 256).unwrap();
    assert_eq!(r, r2);

    // Empty range (start == end)
    let empty = ByteRange::from_start_end(42, 42).unwrap();
    assert_eq!(empty.len(), 0);
    assert!(empty.is_empty());
    assert_eq!(empty.to_offset_len(), (42, 0));
    assert_eq!(empty.to_string(), "bytes 42..42");
    assert_eq!(ByteRange::from_offset_len(42, 0), Some(empty));

    // Boundary values at 0 and u64::MAX
    let full = ByteRange::from_start_end(0, u64::MAX).unwrap();
    assert_eq!(full.len(), u64::MAX);
    assert!(!full.is_empty());
    assert_eq!(ByteRange::from_offset_len(0, u64::MAX), Some(full));

    let at_max = ByteRange::from_offset_len(u64::MAX, 0).unwrap();
    assert_eq!(at_max.start, u64::MAX);
    assert_eq!(at_max.end, u64::MAX);
    assert!(at_max.is_empty());

    // Underflow / inverted bounds and overflow return None
    assert_eq!(ByteRange::from_start_end(10, 9), None);
    assert_eq!(ByteRange::from_start_end(u64::MAX, 0), None);
    assert_eq!(ByteRange::from_offset_len(u64::MAX, 1), None);
    assert_eq!(ByteRange::from_offset_len(1, u64::MAX), None);
    assert_eq!(ByteRange::from_offset_len(u64::MAX / 2 + 1, u64::MAX / 2 + 1), None);

    // Direct struct construction with inverted bounds saturates len to 0 and fails slice
    let inverted = ByteRange { start: 50, end: 10 };
    assert_eq!(inverted.len(), 0);
    assert!(inverted.is_empty());
    assert_eq!(inverted.to_offset_len(), (50, 0));
    assert_eq!(inverted.slice(&[0u8; 64]), None);

    // Checked in-memory slicing
    assert_eq!(
        ByteRange::from_start_end(1, 3).unwrap().slice(b"abcd"),
        Some(&b"bc"[..])
    );
    assert_eq!(
        ByteRange::from_start_end(0, 4).unwrap().slice(b"abcd"),
        Some(&b"abcd"[..])
    );
    assert_eq!(
        ByteRange::from_start_end(4, 4).unwrap().slice(b"abcd"),
        Some(&b""[..])
    );
    assert_eq!(ByteRange::from_start_end(1, 5).unwrap().slice(b"abcd"), None);
    assert_eq!(ByteRange::from_start_end(5, 5).unwrap().slice(b"abcd"), None);
    assert_eq!(full.slice(b"abcd"), None);
    assert_eq!(at_max.slice(b"abcd"), None);

    // Hash / Eq
    let mut set = std::collections::HashSet::new();
    set.insert(r);
    assert!(set.contains(&r2));
}

#[test]
fn band_index_constructors_ordering_and_edge_cases() {
    // Niche optimization: Option<BandIndex> has the same size as u16
    assert_eq!(std::mem::size_of::<BandIndex>(), 2);
    assert_eq!(std::mem::size_of::<Option<BandIndex>>(), 2);

    // Zero is rejected for 1-based construction
    assert_eq!(BandIndex::new(0), None);

    // Standard 1-based / 0-based round trips
    let b1 = BandIndex::new(1).unwrap();
    assert_eq!(b1.one_based(), 1);
    assert_eq!(b1.zero_based(), 0);
    assert_eq!(b1.to_string(), "1");
    assert_eq!(BandIndex::from_zero_based(0), Some(b1));

    let b4 = BandIndex::from_zero_based(3).unwrap();
    assert_eq!(b4.one_based(), 4);
    assert_eq!(b4.zero_based(), 3);
    assert_eq!(b4.to_string(), "4");
    assert_eq!(BandIndex::new(4), Some(b4));

    // Upper boundary and overflow
    let max_band = BandIndex::new(u16::MAX).unwrap();
    assert_eq!(max_band.one_based(), u16::MAX);
    assert_eq!(max_band.zero_based(), u16::MAX - 1);
    assert_eq!(max_band.to_string(), u16::MAX.to_string());
    assert_eq!(BandIndex::from_zero_based(u16::MAX - 1), Some(max_band));
    assert_eq!(BandIndex::from_zero_based(u16::MAX), None);

    // Ordering and hashing
    assert!(b1 < b4);
    assert!(b4 < max_band);
    let mut bands = vec![max_band, b4, b1];
    bands.sort();
    assert_eq!(bands, vec![b1, b4, max_band]);

    let mut set = std::collections::HashSet::new();
    set.insert(b4);
    assert!(set.contains(&BandIndex::new(4).unwrap()));
}

#[test]
fn pixel_window_validates_half_open_bounds() {
    let w = PixelWindow::new(3..8, 2..6).unwrap();
    assert_eq!(w.cols(), 3..8);
    assert_eq!(w.rows(), 2..6);
    assert_eq!((w.col_start(), w.col_end()), (3, 8));
    assert_eq!((w.row_start(), w.row_end()), (2, 6));
    assert_eq!((w.width(), w.height()), (5, 4));
    assert_eq!(w.size(), Size::new(5, 4));
    assert_eq!(w.to_xy_bounds(), [3, 2, 8, 6]);
    assert_eq!(PixelWindow::from_xy_bounds([3, 2, 8, 6]), Some(w));
    assert_eq!(PixelWindow::from_xy_bounds([3, 2, 3, 6]), None);
    assert_eq!(PixelWindow::from_xy_bounds([8, 2, 3, 6]), None);

    let last = PixelWindow::from_xy_bounds([u32::MAX - 1, 0, u32::MAX, 1]).unwrap();
    assert_eq!(last.size(), Size::new(1, 1));
    assert_eq!(last.col_end(), u32::MAX);

    // quantile_linear_type7_percent (0..=100) agrees with quantile_linear_type7 (0..=1)
    let sorted = [10.0_f64, 20.0, 30.0, 40.0, 50.0];
    assert_eq!(crate::quantile_linear_type7_percent(&sorted, 0.0), 10.0);
    assert_eq!(crate::quantile_linear_type7_percent(&sorted, 50.0), 30.0);
    assert_eq!(crate::quantile_linear_type7_percent(&sorted, 100.0), 50.0);
    assert!(
        (crate::quantile_linear_type7_percent(&sorted, 25.0)
            - crate::quantile_linear_type7(&sorted, 0.25))
        .abs()
            < 1e-12
    );

    // Empty and reversed ranges are rejected
    assert!(PixelWindow::new(4..4, 0..1).is_none());
    assert!(PixelWindow::new(0..1, 5..5).is_none());
    #[allow(clippy::reversed_empty_ranges)]
    {
        assert!(PixelWindow::new(8..3, 0..2).is_none());
        assert!(PixelWindow::new(0..2, 6..2).is_none());
    }
}

#[test]
fn crs_from_str_extended_formats_and_error_cases() {
    // WKT2 and parenthesized WKT1, case-insensitive keywords
    let wkt2 = r#"GEOGCRS["WGS 84",DATUM["World Geodetic System 1984"]]"#;
    assert_eq!(Crs::from_str(wkt2).unwrap(), Crs::Wkt(wkt2.to_string()));
    let wkt_paren = r#"projcs("Custom")"#;
    assert_eq!(Crs::from_str(wkt_paren).unwrap(), Crs::Wkt(wkt_paren.to_string()));

    // PROJ4 variants (including +init=epsg:4326 staying Proj4 and bare proj=/init=)
    assert_eq!(
        Crs::from_str("+init=epsg:4326").unwrap(),
        Crs::Proj4("+init=epsg:4326".to_string())
    );
    assert_eq!(
        Crs::from_str("proj=longlat +datum=WGS84").unwrap(),
        Crs::Proj4("proj=longlat +datum=WGS84".to_string())
    );
    assert_eq!(
        Crs::from_str("init=epsg:3857").unwrap(),
        Crs::Proj4("init=epsg:3857".to_string())
    );

    // Legacy Esri alias, HTTPS URI, and whitespace around EPSG code
    assert_eq!(Crs::from_str("ESRI:102113").unwrap(), Crs::WEB_MERCATOR);
    assert_eq!(
        Crs::from_str("https://www.opengis.net/def/crs/EPSG/0/4326").unwrap(),
        Crs::WGS84
    );
    assert_eq!(Crs::from_str("  EPSG: 4326  ").unwrap(), Crs::WGS84);

    // Malformed WKT / PROJ4 / EPSG rejected
    assert!(Crs::from_str("PROJCS[\"unclosed\"").is_err());
    assert!(Crs::from_str("UNKNOWN[1]").is_err());
    assert!(Crs::from_str("+datum=WGS84").is_err());
    assert!(Crs::from_str("EPSG:").is_err());
    assert!(Crs::from_str("EPSG:-4326").is_err());
    assert!(Crs::from_str("EPSG:99999999999999999").is_err());
}

#[test]
fn bounds_wgs84_inverted_lat_multi_turn_and_negative_expand() {
    // Inverted latitude in either box still checks overlapping vertical span
    let inv_lat = Bounds::new(10.0, 20.0, 30.0, 10.0);
    assert!(inv_lat.intersects_wgs84(Bounds::new(15.0, 12.0, 25.0, 18.0)));
    assert!(!inv_lat.intersects_wgs84(Bounds::new(15.0, 25.0, 25.0, 30.0)));

    // Non-finite `other` returns false
    assert!(!Bounds::new(-10.0, -10.0, 10.0, 10.0).intersects_wgs84(Bounds::new(0.0, 0.0, f64::INFINITY, 10.0)));

    // Multi-turn antimeridian crossing (530° -> -170° wraps to [170°, 190°])
    let multi = Bounds::new(530.0, -5.0, -170.0, 5.0);
    assert!(multi.intersects_wgs84(Bounds::new(175.0, 0.0, 180.0, 2.0)));
    assert!(!multi.intersects_wgs84(Bounds::new(0.0, 0.0, 10.0, 2.0)));

    // Negative expand shrinks the box
    let b = Bounds::new(0.0, 0.0, 10.0, 20.0);
    assert_eq!(b.expand(-1.0, -2.0), Bounds::new(1.0, 2.0, 9.0, 18.0));
}
