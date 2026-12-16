use super::*;

fn sample_ifd(
    planar_config: PlanarConfig,
    samples_per_pixel: u16,
    tile_offsets: Vec<u64>,
    tile_byte_counts: Vec<u32>,
) -> IfdMeta {
    crate::fixture::IfdMetaBuilder::new(512, 512)
        .tile_size(256, 256)
        .sample_type(SampleType::Float32)
        .bands(samples_per_pixel)
        .planar(planar_config)
        .compression(Compression::Deflate)
        .photometric(1)
        .offsets_and_counts(tile_offsets, tile_byte_counts)
        .build()
}

/// GeoKeys with the given model / projected / geographic codes (`GeoKeys` is `#[non_exhaustive]`).
fn gk(model: Option<u16>, pcs: Option<u16>, gcs: Option<u16>) -> GeoKeys {
    let mut keys = GeoKeys::default();
    keys.model_type = model;
    keys.projected_cs_type = pcs;
    keys.geographic_type = gcs;
    keys
}

fn index_with_geo_keys(geo_keys: GeoKeys) -> CogIndex {
    crate::fixture::CogIndexBuilder::from_ifds(Vec::new())
        .geo_keys(geo_keys)
        .build()
}

#[test]
fn cog_index_epsg_standard_and_user_defined() {
    let utm = index_with_geo_keys(gk(Some(1), Some(32610), None));
    assert_eq!(utm.epsg(), Some(32610));

    let wgs84 = index_with_geo_keys(gk(Some(2), None, Some(4326)));
    assert_eq!(wgs84.epsg(), Some(4326));

    // User-defined projected CRS (32767) with base geographic datum (4326) must return None,
    // NOT Some(32767) and NOT Some(4326).
    let custom_proj = index_with_geo_keys(gk(Some(1), Some(32767), Some(4326)));
    assert_eq!(custom_proj.epsg(), None);

    // User-defined geographic CRS (32767) must return None.
    let custom_geog = index_with_geo_keys(gk(Some(2), None, Some(32767)));
    assert_eq!(custom_geog.epsg(), None);

    // Projected model with omitted projected_cs_type must not fall back to base geographic_type.
    let omitted_pcs = index_with_geo_keys(gk(Some(1), None, Some(4326)));
    assert_eq!(omitted_pcs.epsg(), None);

    // Zero / empty GeoKeys return None.
    let zero_pcs = index_with_geo_keys(gk(None, Some(0), None));
    assert_eq!(zero_pcs.epsg(), None);
    assert_eq!(index_with_geo_keys(GeoKeys::default()).epsg(), None);
}

#[test]
fn ifd_tile_distinguishes_data_sparse_and_out_of_range() {
    // 2x2 tile grid, Chunky 3-band: tile (1, 0) is sparse (byte_count == 0).
    let chunky = sample_ifd(
        PlanarConfig::Chunky,
        3,
        vec![100, 0, 300, 500],
        vec![128, 0, 200, 256],
    );
    assert_eq!(
        chunky.tile(0, 0, 0).unwrap(),
        TileLocation::Data {
            offset: 100,
            len: 128
        }
    );
    assert_eq!(
        chunky.tile(0, 0, 2).unwrap(),
        TileLocation::Data {
            offset: 100,
            len: 128
        }
    );
    assert_eq!(chunky.tile(1, 0, 0).unwrap(), TileLocation::Sparse);
    assert!(matches!(
        chunky.tile(2, 0, 0),
        Err(TiffError::TileOutOfRange {
            tx: 2,
            ty: 0,
            band: 0,
            ..
        })
    ));
    assert!(matches!(
        chunky.tile(0, 2, 0),
        Err(TiffError::TileOutOfRange {
            tx: 0,
            ty: 2,
            band: 0,
            ..
        })
    ));
    assert!(matches!(
        chunky.tile(0, 0, 3),
        Err(TiffError::TileOutOfRange {
            tx: 0,
            ty: 0,
            band: 3,
            ..
        })
    ));

    // 2x2 tile grid, Planar 2-band: band 1 tile (0, 0) is sparse, band 1 tile (1, 1) has data.
    let planar = sample_ifd(
        PlanarConfig::Planar,
        2,
        vec![10, 20, 30, 40, 0, 60, 70, 80],
        vec![11, 22, 33, 44, 0, 66, 77, 88],
    );
    assert_eq!(
        planar.tile(1, 0, 0).unwrap(),
        TileLocation::Data {
            offset: 20,
            len: 22
        }
    );
    assert_eq!(planar.tile(0, 0, 1).unwrap(), TileLocation::Sparse);
    assert_eq!(
        planar.tile(1, 1, 1).unwrap(),
        TileLocation::Data {
            offset: 80,
            len: 88
        }
    );
    assert!(matches!(
        planar.tile(0, 0, 2),
        Err(TiffError::TileOutOfRange {
            band: 2,
            bands: 2,
            ..
        })
    ));
}

#[test]
fn tiff_error_kind_classifies_every_variant() {
    let cases: &[(TiffError, ErrorKind)] = &[
        (
            TiffError::NeedMoreBytes {
                required: 128,
                available: 64,
            },
            ErrorKind::Corrupt,
        ),
        (
            TiffError::NeedRange {
                offset: 1024,
                end: 2048,
            },
            ErrorKind::Corrupt,
        ),
        (TiffError::InvalidHeader, ErrorKind::Corrupt),
        (
            TiffError::UnsupportedSampleFormat {
                format: 9,
                bits: 32,
            },
            ErrorKind::Unsupported,
        ),
        (
            TiffError::UnsupportedCompression(999),
            ErrorKind::Unsupported,
        ),
        (TiffError::UnsupportedPredictor(99), ErrorKind::Unsupported),
        (
            TiffError::UnsupportedPredictorForSampleType {
                predictor: 3,
                predictor_name: "FloatingPoint",
                sample_type: "uint8",
            },
            ErrorKind::Unsupported,
        ),
        (
            TiffError::UnsupportedPhotometric {
                code: 8,
                name: "CIELab",
            },
            ErrorKind::Unsupported,
        ),
        (TiffError::NotTiled, ErrorKind::Unsupported),
        (TiffError::MissingGeoTransform, ErrorKind::Unsupported),
        (
            TiffError::UnsupportedGcpGeoreferencing(4),
            ErrorKind::Unsupported,
        ),
        (TiffError::Corrupt("IFD cycle"), ErrorKind::Corrupt),
        (
            TiffError::TileOutOfRange {
                tx: 4,
                ty: 0,
                band: 0,
                tiles_across: 4,
                tiles_down: 4,
                bands: 1,
            },
            ErrorKind::OutOfBounds,
        ),
        (
            TiffError::Codec(cogzilla_codec::CodecError::Unsupported(
                "jxl disabled".into(),
            )),
            ErrorKind::Unsupported,
        ),
        (
            TiffError::Codec(cogzilla_codec::CodecError::OutputLimitExceeded { limit: 4096 }),
            ErrorKind::LimitExceeded,
        ),
        (
            TiffError::Codec(cogzilla_codec::CodecError::Lzw("bad table")),
            ErrorKind::Corrupt,
        ),
    ];

    for (err, expected) in cases {
        assert_eq!(err.kind(), *expected, "unexpected kind for {err:?}");
    }
    // Crate-root re-export matches types::ErrorKind.
    let root_kind: crate::ErrorKind = ErrorKind::OutOfBounds;
    assert_eq!(root_kind, ErrorKind::OutOfBounds);
}

#[test]
fn tile_byte_range_checked_handles_valid_sparse_and_overflow() {
    use cogzilla_raster::ByteRange;

    let ifd = sample_ifd(
        PlanarConfig::Chunky,
        1,
        vec![100, 0, u64::MAX - 4, 500],
        vec![64, 0, 16, 128],
    );
    assert_eq!(
        ifd.tile_byte_range_checked(0, 0, 0),
        ByteRange::from_offset_len(100, 64)
    );
    assert_eq!(ifd.tile_byte_range_checked(1, 0, 0), None); // sparse
    assert_eq!(ifd.tile_byte_range_checked(0, 1, 0), None); // offset + len u64 overflow
    assert_eq!(
        ifd.tile(0, 0, 0).unwrap().byte_range(),
        ByteRange::from_offset_len(100, 64)
    );
    assert_eq!(ifd.tile(1, 0, 0).unwrap().byte_range(), None);

    // Planar grid whose `band * (tiles_across * tiles_down)` overflows `usize` on both
    // 32-bit (wasm32) and 64-bit targets must return `None` instead of panicking or wrapping.
    let mut huge_planar = sample_ifd(PlanarConfig::Planar, u16::MAX, vec![10], vec![20]);
    huge_planar.tiles_across = u32::MAX;
    huge_planar.tiles_down = u32::MAX;
    assert_eq!(huge_planar.tile_byte_range_checked(0, 0, 2), None);

    // Also verify 65_536 x 65_536 planar grid (wasm32 usize overflow) never panics.
    let mut wasm_overflow_grid = sample_ifd(PlanarConfig::Planar, 2, vec![10], vec![20]);
    wasm_overflow_grid.tiles_across = 65_536;
    wasm_overflow_grid.tiles_down = 65_536;
    assert_eq!(wasm_overflow_grid.tile_byte_range_checked(0, 0, 1), None);
}

#[test]
fn planar_tile_index_overflow_is_out_of_range() {
    let mut ifd = sample_ifd(PlanarConfig::Planar, 3, vec![100], vec![20]);
    ifd.tiles_across = u32::MAX;
    ifd.tiles_down = u32::MAX;
    assert_eq!(ifd.tile_byte_range(0, 0, 2), None);
    assert!(matches!(
        ifd.tile(0, 0, 2),
        Err(TiffError::TileOutOfRange { .. })
    ));
}

fn preview_pyramid(width: u32, height: u32, factors: &[u32]) -> CogIndex {
    use crate::fixture::{CogIndexBuilder, IfdMetaBuilder};
    CogIndexBuilder::from_ifds(
        factors
            .iter()
            .map(|d| IfdMetaBuilder::new(width / d, height / d).build())
            .collect(),
    )
    .geo_keys(GeoKeys::default())
    .georeferenced(false)
    .build()
}

#[test]
fn preview_identity_transforms_use_dimensions() {
    let index = preview_pyramid(1024, 1024, &[1, 2, 4]);
    assert!(!index.is_georeferenced());
    assert_eq!(index.select_preview_ifd(1024, 1024, true).0, 0);
    assert_eq!(index.select_preview_ifd(512, 512, true).0, 1);
}

#[test]
fn preview_ramp256_oversampling_depends_on_resampling() {
    let index = preview_pyramid(256, 16, &[1, 2, 4, 8]);
    assert_eq!(index.select_preview_ifd(36, 2, true).0, 3);
    assert_eq!(index.select_preview_ifd(36, 2, false).0, 2);
}

#[test]
fn preview_overview_epsilon_uses_least_reduced_axis() {
    let index = preview_pyramid(1536, 1024, &[1, 2, 4, 8]);
    for (w, h, expected) in [
        (231, 154, 3),
        (232, 155, 3),
        (233, 155, 3),
        (233, 156, 2),
        (235, 157, 2),
    ] {
        assert_eq!(index.select_preview_ifd(w, h, true).0, expected, "{w}x{h}");
    }
}

#[test]
fn select_ifd_handles_anisotropic_and_single_pixel_axes_3285() {
    use crate::fixture::{CogIndexBuilder, IfdMetaBuilder};
    use cogzilla_raster::Affine2D;

    // Copernicus GLO-30 60°N layout: dx=0.0002°, dy=0.0001° (2x anisotropic), overviews 2x and 4x.
    let aniso = CogIndexBuilder::from_ifds(vec![
        IfdMetaBuilder::new(1024, 1024)
            .pixel_to_crs(Affine2D::from_gdal([0.0, 0.0002, 0.0, 60.0, 0.0, -0.0001]))
            .build(),
        IfdMetaBuilder::new(512, 512)
            .pixel_to_crs(Affine2D::from_gdal([0.0, 0.0004, 0.0, 60.0, 0.0, -0.0002]))
            .build(),
        IfdMetaBuilder::new(256, 256)
            .pixel_to_crs(Affine2D::from_gdal([0.0, 0.0008, 0.0, 60.0, 0.0, -0.0004]))
            .build(),
    ])
    .build();
    // Exact 2x target must select overview 1 (previously skipped because max(0.0004,0.0002) > min(0.0004,0.0002)*1.05).
    assert_eq!(aniso.select_ifd(0.0004, 0.0002), 1);
    assert_eq!(aniso.select_ifd(0.0008, 0.0004), 2);
    assert_eq!(
        aniso.select_ifd_for_base_resolution(0.0002, 0.0001, 0.0004, 0.0002),
        1
    );

    // 1x1024 raster with overviews 1x512, 1x256: degenerate width=1 axis must not block overview selection.
    let strip = CogIndexBuilder::from_ifds(vec![
        IfdMetaBuilder::new(1, 1024)
            .pixel_to_crs(Affine2D::from_gdal([0.0, 10.0, 0.0, 10240.0, 0.0, -10.0]))
            .build(),
        IfdMetaBuilder::new(1, 512)
            .pixel_to_crs(Affine2D::from_gdal([0.0, 10.0, 0.0, 10240.0, 0.0, -20.0]))
            .build(),
        IfdMetaBuilder::new(1, 256)
            .pixel_to_crs(Affine2D::from_gdal([0.0, 10.0, 0.0, 10240.0, 0.0, -40.0]))
            .build(),
    ])
    .build();
    assert_eq!(strip.select_ifd(10.0, 40.0), 2);
    assert_eq!(strip.select_preview_ifd(1, 256, false).0, 2);
    assert_eq!(strip.select_preview_ifd(1, 1, false).0, 2);
}
