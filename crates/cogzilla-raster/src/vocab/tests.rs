use super::*;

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
