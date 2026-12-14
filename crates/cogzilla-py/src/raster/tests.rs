use cogzilla_tiler::{CrsModel, GeoBox};

use super::*;

fn sample_u8_raster() -> PyRasterArray {
    let gbox = GeoBox::from_bbox([0.0, 0.0, 16.0, 16.0], CrsModel::WGS84, 16, 16).unwrap();
    PyRasterArray::from_buffer(
        RasterBuffer::try_new(
            gbox,
            RasterStorage::ContiguousChw {
                bands: 2,
                data: RasterPlanes::U8(vec![42u8; 2 * 16 * 16]),
            },
            RasterMask::AllValid,
            vec![
                BandMeta {
                    name: "red".to_string(),
                    nodata: Some(0.0),
                    ..BandMeta::default()
                },
                BandMeta::default(),
            ],
        )
        .unwrap(),
    )
}

#[test]
fn to_cog_bytes_validates_compression_predictor_and_tile_size() {
    Python::initialize();
    Python::attach(|py| {
        let arr = sample_u8_raster();
        assert_eq!(arr.shape(), (2, 16, 16));
        assert_eq!(arr.dtype(), "uint8");
        assert_eq!(arr.band_names(), vec!["red", "b2"]);
        assert_eq!(arr.nodata(), Some(0.0));

        // Valid compression / predictor / tile_size combinations succeed and produce TIFF magic
        for (comp, pred, ts) in [
            ("none", 1u16, None),
            ("deflate", 2, Some(16)),
            ("zstd", 0, Some(0)),
        ] {
            let bytes = arr
                .to_cog_bytes(py, comp, pred, ts, false)
                .unwrap_or_else(|e| panic!("to_cog_bytes({comp}, {pred}, {ts:?}) failed: {e}"));
            let raw = bytes.as_bytes();
            assert!(
                raw.starts_with(b"II*\0") || raw.starts_with(b"MM\0*"),
                "expected TIFF header for ({comp}, {pred}, {ts:?})"
            );
        }

        // Invalid compression -> ValueError
        let bad_comp = arr
            .to_cog_bytes(py, "lzma_unsupported", 2, Some(16), false)
            .expect_err("unsupported compression must fail");
        assert!(bad_comp.is_instance_of::<PyValueError>(py));

        // Invalid predictor -> ValueError
        let bad_pred = arr
            .to_cog_bytes(py, "deflate", 9, Some(16), false)
            .expect_err("unsupported predictor must fail");
        assert!(bad_pred.is_instance_of::<PyValueError>(py));

        // Non-multiple-of-16 tile_size -> ValueError
        let bad_ts = arr
            .to_cog_bytes(py, "deflate", 2, Some(20), false)
            .expect_err("non-multiple-of-16 tile_size must fail");
        assert!(bad_ts.is_instance_of::<PyValueError>(py));
    });
}

#[test]
fn raster_array_crs_matches_geobox_crs_for_utm() {
    let gbox = GeoBox::from_bbox_epsg(
        [500_000.0, 4_500_000.0, 500_160.0, 4_500_160.0],
        32615,
        16,
        16,
    )
    .expect("utm geobox");
    let arr = PyRasterArray::from_buffer(
        RasterBuffer::try_new(
            gbox,
            RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::U8(vec![1u8; 16 * 16]),
            },
            RasterMask::AllValid,
            vec![BandMeta::default()],
        )
        .unwrap(),
    );
    assert_eq!(arr.crs(), "EPSG:32615");
    assert_eq!(arr.crs(), arr.geobox().crs_string());
}

#[test]
fn cog_band_indices_match_one_based_range() {
    for n in [0, 1, 2, 3, 255, 65535, 65536, 65537, usize::MAX] {
        let result = cog_band_indices(n);
        if (1..=65535).contains(&n) {
            assert!(
                result.unwrap().into_iter().map(usize::from).eq(1..=n),
                "n={n}"
            );
        } else {
            assert!(result.unwrap_err().contains(&n.to_string()));
        }
    }
}
