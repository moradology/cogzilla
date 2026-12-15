use super::*;

#[test]
fn cubic_falls_back_only_for_missing_contributing_taps() {
    let sample = |first| {
        eval_stencil_f64(2.0, 0.5, 4, 1, PointResample::Cubic, |x, _| {
            [first, 0.0, 16.0, 0.0][x as usize]
        })
    };
    assert_eq!(sample(0.0), 9.0);
    assert_eq!(sample(f64::NAN), 8.0);
}

#[test]
fn normalize_batch_coords_rejects_out_of_range_wgs84_with_explicit_epsg4326() {
    let wgs84 = CrsModel::WGS84;
    // Out-of-range latitude (lat=200) must be rejected with 400 BadRequest even when
    // coord_crs=EPSG:4326 is explicitly passed.
    for bad in [[0.0, 200.0], [0.0, -91.0], [400.0, 10.0], [-400.0, 10.0]] {
        assert!(
            matches!(
                normalize_batch_coords(&[bad], Some(&wgs84), 100),
                Err(TilerError::BadRequest(_))
            ),
            "expected BadRequest for {bad:?} with explicit EPSG:4326"
        );
        assert!(
            matches!(
                normalize_batch_coords(&[bad], None, 100),
                Err(TilerError::BadRequest(_))
            ),
            "expected BadRequest for {bad:?} with omitted coord_crs"
        );
    }

    // Valid geographic coordinates (including antimeridian wrap within [-360, 360]) succeed.
    let ok = normalize_batch_coords(&[[-122.4, 37.8], [181.5, -17.0]], Some(&wgs84), 100).unwrap();
    assert_eq!(ok.len(), 2);
    assert!((ok[0].0 - (-122.4)).abs() < 1e-12);
    assert!((ok[0].1 - 37.8).abs() < 1e-12);
    assert!((ok[1].0 - (-178.5)).abs() < 1e-12);
    assert!((ok[1].1 - (-17.0)).abs() < 1e-12);

    // Single-point coord_to_lonlat also rejects out-of-range latitudes.
    assert!(matches!(
        crate::geo::coord_to_lonlat(0.0, 200.0, Some(&wgs84)),
        Err(TilerError::NotFound(_))
    ));
}

#[test]
fn touched_tiles_deduplicates_inline_and_promotes_past_eight_956() {
    let mut small = TouchedTiles::new();
    assert!(small.is_empty());
    for _ in 0..3 {
        small.insert((1, 2));
        small.insert((3, 4));
    }
    assert!(matches!(small, TouchedTiles::Small { len: 2, .. }));
    let mut v = small.into_vec();
    v.sort_unstable();
    assert_eq!(v, vec![(1, 2), (3, 4)]);

    let mut promoted = TouchedTiles::new();
    for i in 0..12u32 {
        promoted.insert((i, i + 1));
        promoted.insert((i, i + 1));
    }
    assert!(matches!(promoted, TouchedTiles::Large(_)));
    let mut v = promoted.into_vec();
    v.sort_unstable();
    assert_eq!(v.len(), 12);
    assert_eq!(v[0], (0, 1));
    assert_eq!(v[11], (11, 12));
}

#[cfg(feature = "zarr")]
#[test]
fn zarr_point_projection_rejects_out_of_bounds_axes() {
    use cogzilla_raster::{Affine2D, SampleType};
    use cogzilla_zarr::{ArrayMeta, ChunkKeyEncoding, Endianness, ZarrCrs, ZarrGrid, ZarrVersion};

    let mut meta = ArrayMeta {
        version: ZarrVersion::V3,
        shape: vec![64, 128],
        chunk_shape: vec![16, 32],
        dtype: SampleType::Float32,
        string_dtype: None,
        endianness: Endianness::Little,
        fill_value: Some(f64::NAN),
        fill_value_typed: None,
        codecs: vec![],
        chunk_key: ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: Some(vec![Some("y".into()), Some("x".into())]),
        attributes: Default::default(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    };
    let geo = ZarrGeo {
        crs: ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".into(),
        },
        grid: ZarrGrid::Regular(Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, -1.0])),
        width: 128,
        height: 64,
        bounds: [0.0, -64.0, 128.0, 0.0],
        x_dim: "x".into(),
        y_dim: "y".into(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    };

    // In-bounds axes succeed.
    let proj = ZarrPointProjection::new(&meta, 1, 0, &geo).unwrap();
    assert_eq!(
        (proj.ifd_w, proj.ifd_h, proj.tile_w, proj.tile_h),
        (128, 64, 32, 16)
    );

    // Out-of-bounds x_axis or y_axis against shape returns InvalidSelection.
    assert!(matches!(
        ZarrPointProjection::new(&meta, 2, 0, &geo),
        Err(ZarrError::InvalidSelection { .. })
    ));
    assert!(matches!(
        ZarrPointProjection::new(&meta, 1, 2, &geo),
        Err(ZarrError::InvalidSelection { .. })
    ));

    // Out-of-bounds axis against effective chunk_shape returns InvalidSelection.
    meta.chunk_shape = vec![16];
    assert!(matches!(
        ZarrPointProjection::new(&meta, 1, 0, &geo),
        Err(ZarrError::InvalidSelection { .. })
    ));
}
