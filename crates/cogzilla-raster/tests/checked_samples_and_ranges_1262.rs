#[test]
fn sample_and_bulk_validity_agree_on_native_u16_values() {
    use cogzilla_raster::{BandData, BandIndex, Sample, SampleValue};

    let band = BandData::U16 {
        data: Box::new([0, u16::MAX]),
        nodata: Some(u16::MAX),
    };
    assert_eq!(BandIndex::new(1).unwrap().zero_based(), 0);
    assert_eq!(
        band.sample(0),
        Some(Sample {
            value: SampleValue::U16(0),
            valid: true
        })
    );
    assert_eq!(
        band.sample(1),
        Some(Sample {
            value: SampleValue::U16(u16::MAX),
            valid: false
        })
    );
    assert_eq!(band.sample(2), None);
    assert_eq!(band.as_u16_slice().unwrap(), &[0, u16::MAX]);
    assert_eq!(band.validity().is_valid(0), Some(true));
    assert_eq!(band.validity().is_valid(1), Some(false));
    assert_eq!(band.validity().is_valid(2), None);

    let other = BandData::U16 {
        data: Box::new([u16::MAX, 0]),
        nodata: Some(u16::MAX),
    };
    assert_eq!(other.validity().is_valid(0), Some(false));
    assert_eq!(other.validity().is_valid(1), Some(true));
}

#[test]
fn checked_byte_and_pixel_ranges_have_half_open_bounds() {
    use cogzilla_raster::{ByteRange, PixelWindow};

    assert_eq!(
        ByteRange::from_start_end(1, 3).unwrap().slice(b"abcd"),
        Some(&b"bc"[..])
    );
    assert_eq!(
        ByteRange::from_start_end(1, 5).unwrap().slice(b"abcd"),
        None
    );
    assert!(ByteRange::from_offset_len(u64::MAX, 1).is_none());
    assert!(PixelWindow::new(3..8, 2..6).is_some());
    assert!(PixelWindow::new(4..4, 0..1).is_none());
}
