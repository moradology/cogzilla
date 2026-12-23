use super::*;

fn br(start: u64, end: u64) -> ByteRange {
    ByteRange::from_start_end(start, end).unwrap()
}

#[test]
fn header_bytes_coalesces_overlapping_and_touching_inserts() {
    let mut h = HeaderBytes::new();
    fn slice(h: &HeaderBytes, s: u64, e: u64) -> Option<&[u8]> {
        h.buf.get(ch::ByteRange::from_start_end(s, e).unwrap())
    }
    h.insert(10, &[1, 2, 3]).unwrap();
    h.insert(20, &[9, 9]).unwrap();
    assert_eq!(h.missing(br(10, 22)), vec![br(13, 20)]);
    // Touching append.
    h.insert(13, &[4, 5]).unwrap();
    assert_eq!(h.missing(br(10, 22)), vec![br(15, 20)]);
    assert_eq!(slice(&h, 10, 15), Some(&[1, 2, 3, 4, 5][..]));
    // Bridge both chunks; resident bytes win where they overlap.
    h.insert(12, &[0; 9]).unwrap();
    assert!(h.missing(br(10, 22)).is_empty());
    assert_eq!(
        slice(&h, 10, 22),
        Some(&[1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 9, 9][..])
    );
    assert_eq!(h.resident_len(), 12);
    // Prepend overlapping the start.
    h.insert(8, &[7, 7, 7]).unwrap();
    assert_eq!(slice(&h, 8, 11), Some(&[7, 7, 1][..]));
    assert_eq!(h.resident_end_from(9), 22);
    assert_eq!(h.resident_end_from(30), 30);
}

#[test]
fn header_bytes_missing_and_contains() {
    let mut h = HeaderBytes::with_chunk(0, vec![0; 10]).unwrap();
    h.insert(20, &[0; 5]).unwrap();
    assert!(h.contains(br(2, 10)));
    assert!(!h.contains(br(2, 11)));
    assert!(h.contains(br(40, 40)));
    assert_eq!(h.missing(br(5, 30)), vec![br(10, 20), br(25, 30)]);
    assert!(h.missing(br(0, 10)).is_empty());
}

#[cfg(feature = "writer")]
#[test]
fn gdal_nodata_tag_matches_gdal_atof() {
    for (text, want) in [
        ("-9999", Some(-9999.0)),
        ("  1.5e3xyz", Some(1500.0)),
        ("1e", Some(1.0)),
        ("nan", Some(f64::NAN)),
        ("-inf", Some(f64::NEG_INFINITY)),
        ("info", None),
        ("none", None),
        ("", None),
        ("12\0junk", Some(12.0)),
    ] {
        let tif = crate::fixture::GeoTiffBuilder::new(1, 1)
            .nodata_str(text)
            .build_raw_ifd(1, 64, 3, &[0; 8]);
        let got = parse_cog(&tif).unwrap().nodata_f64;
        assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "{text:?}");
    }
}

#[cfg(feature = "writer")]
#[test]
fn gcp_tiepoints_are_refit_identically_from_contiguous_and_sparse_bytes() {
    use crate::types::Georef;
    // Quadratic warp in x: needs a polynomial GCP fit, not just the best-fit affine.
    let gcps: Vec<[f64; 6]> = [0., 2., 4.]
        .into_iter()
        .flat_map(|row: f64| {
            [0., 4., 8.]
                .map(move |col| [col, row, 0., col + 0.75 * (row - 2.).powi(2) - 2., row, 0.])
        })
        .collect();
    let samples: Vec<f32> = (0..45).map(|i| i as f32).collect();
    let tif = crate::fixture::RawTiffBuilder::new(9, 5)
        .gcps_4326(&gcps)
        .pixels_f32(&samples)
        .build();

    let index = parse_cog(&tif).unwrap();
    assert!(matches!(index.georef(), Georef::Gcp { .. }));
    let full = index.full_res();
    assert!(
        full.gcp_poly.is_some(),
        "nonlinear GCPs must keep the polynomial warp"
    );
    // The warp reproduces the GCPs that the affine alone cannot.
    let (x, y) = full.pixel_to_crs_pt(0.0, 0.0);
    assert!((x - 1.0).abs() < 1e-6 && y.abs() < 1e-6, "({x}, {y})");
    let (col, row) = full.crs_to_pixel_pt(2.6875, 2.5);
    assert_eq!(col.floor(), 4.0, "({col}, {row})");

    // Sparse path: two disjoint fetches must reach the same index.
    let mut sparse = HeaderBytes::with_chunk(0, tif[..16].to_vec()).unwrap();
    loop {
        match sparse.parse().unwrap() {
            HeaderParse::Complete(sparse_index) => {
                assert_eq!(sparse_index.ifds[0].gcp_poly, full.gcp_poly);
                assert_eq!(sparse_index.ifds[0].pixel_to_crs, full.pixel_to_crs);
                break;
            }
            HeaderParse::Incomplete(ranges) => {
                assert!(!ranges.is_empty());
                for r in ranges {
                    let (s, e) = (r.start as usize, (r.end as usize).min(tif.len()));
                    assert!(s < e, "range past EOF: {r}");
                    sparse.insert(r.start, &tif[s..e]).unwrap();
                }
            }
        }
    }
}
