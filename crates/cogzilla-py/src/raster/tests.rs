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
fn cog_band_count_fits_nonzero_u16() {
    for n in [0, 1, 2, 3, 255, 65535, 65536, 65537, usize::MAX] {
        let result = validate_cog_band_count(n);
        if (1..=65535).contains(&n) {
            result.unwrap();
        } else {
            assert!(result.unwrap_err().contains(&n.to_string()));
        }
    }
}

fn meta_with_nodata(nodata: &[Option<f64>]) -> Vec<BandMeta> {
    nodata
        .iter()
        .map(|&nodata| BandMeta {
            nodata,
            ..BandMeta::default()
        })
        .collect()
}

#[test]
fn shared_nodata_requires_every_band_to_agree() {
    // (per-band nodata, expected shared scalar)
    let cases: [(&[Option<f64>], Option<f64>); 9] = [
        (&[], None),
        (&[None], None),
        (&[Some(-9999.0)], Some(-9999.0)),
        (&[Some(0.0), Some(0.0), Some(0.0)], Some(0.0)),
        (&[Some(0.0), Some(-9999.0)], None),
        (&[Some(0.0), None], None),
        (&[None, Some(0.0)], None),
        (&[Some(0.0), Some(0.0), Some(1.0)], None),
        (&[Some(f64::NAN), Some(0.0)], None),
    ];
    for (nodata, expected) in cases {
        assert_eq!(
            RasterBuffer::shared_nodata_for_meta(&meta_with_nodata(nodata)),
            expected,
            "{nodata:?}"
        );
    }
    let nan =
        RasterBuffer::shared_nodata_for_meta(&meta_with_nodata(&[Some(f64::NAN), Some(f64::NAN)]));
    assert!(
        nan.is_some_and(f64::is_nan),
        "identical NaN sentinels agree"
    );
}

#[test]
fn nontrivial_valid_mask_matches_per_pixel_alpha() {
    assert_eq!(nontrivial_valid_mask(&RasterMask::AllValid, 4), None);
    // An alpha plane with no invalid pixel is trivial: no coordinate, zero-copy export kept.
    assert_eq!(
        nontrivial_valid_mask(&RasterMask::AlphaU8(vec![255, 255, 1, 255]), 4),
        None
    );
    let alpha = vec![255u8, 0, 0, 255, 128, 0];
    let oracle: Vec<bool> = alpha.iter().map(|&a| a > 0).collect();
    assert_eq!(
        nontrivial_valid_mask(&RasterMask::AlphaU8(alpha), 6),
        Some(oracle)
    );
}

fn u8_raster(values: Vec<u8>, mask: RasterMask, nodata: &[Option<f64>]) -> PyRasterArray {
    let gbox = GeoBox::from_bbox([0.0, 0.0, 3.0, 2.0], CrsModel::WGS84, 3, 2).unwrap();
    PyRasterArray::from_buffer(
        RasterBuffer::try_new(
            gbox,
            RasterStorage::ContiguousChw {
                bands: nodata.len(),
                data: RasterPlanes::U8(values),
            },
            mask,
            meta_with_nodata(nodata),
        )
        .unwrap(),
    )
}

#[test]
fn to_cog_bytes_preserves_dataset_mask_across_bands() {
    Python::initialize();
    Python::attach(|py| {
        // Valid zeros and invalid nonzeros rule out inferring the mask from samples.
        let arr = u8_raster(
            [0, 1, 2, 3, 0, 5].repeat(2),
            RasterMask::AlphaU8(vec![255, 0, 255, 0, 255, 0]),
            &[Some(0.0), Some(0.0)],
        );
        let bytes = arr.to_cog_bytes(py, "none", 1, None, false).unwrap();
        let raw = bytes.as_bytes();
        let index = cogzilla_tiff::parse_cog(raw).unwrap();
        assert_eq!(index.nodata_f64, None);
        assert_eq!(index.full_res().samples_per_pixel, 2);
        let mask = index.full_res().mask_ifd.as_ref().unwrap();
        assert_eq!(mask.bits_per_sample, 1);
        let (offset, len) = mask.tile_byte_range(0).unwrap();
        let start = offset as usize;
        assert_eq!(
            &raw[start..start + len as usize],
            &[0b1010_0000, 0b0100_0000]
        );
    });
}

#[test]
fn to_cog_bytes_preserves_internal_mask_in_overview() {
    Python::initialize();
    Python::attach(|py| {
        let grid = GeoBox::from_bbox([0., 0., 32., 32.], CrsModel::WGS84, 32, 32).unwrap();
        let arr = PyRasterArray::from_buffer(
            RasterBuffer::try_new(
                grid,
                RasterStorage::ContiguousChw {
                    bands: 1,
                    data: RasterPlanes::U8([0, 1, 2, 3].repeat(256)),
                },
                RasterMask::AlphaU8([255, 0, 0, 0].repeat(256)),
                meta_with_nodata(&[Some(0.)]),
            )
            .unwrap(),
        );
        let bytes = arr.to_cog_bytes(py, "none", 1, Some(16), true).unwrap();
        let raw = bytes.as_bytes();
        let index = cogzilla_tiff::parse_cog(raw).unwrap();
        assert_eq!(index.nodata_f64, None);
        assert_eq!(index.ifds.len(), 2);
        // Each 2x2 footprint with at least one valid pixel stays valid.
        for (image, packed) in index.ifds.iter().zip([0b1000_1000, 0b1010_1010]) {
            assert_eq!(image.samples_per_pixel, 1);
            assert!(image.extra_samples.is_empty());
            let mask = image.mask_ifd.as_ref().unwrap();
            assert_eq!(mask.bits_per_sample, 1);
            let (offset, len) = mask.tile_byte_range(0).unwrap();
            assert_eq!(&raw[offset as usize..][..len as usize], &[packed; 32]);
        }
    });
}

/// Regression test for #2763. Mask-backed rasters with zero-filled invalid pixels and
/// per-band nodata cannot be built through the Python API, so the Rust-built rasters are
/// checked against NumPy oracles in the embedded interpreter (needs `numpy` and `xarray`
/// importable, e.g. via `PYTHONPATH`; skipped otherwise).
#[test]
fn to_xarray_exposes_validity_and_only_shared_nodata() {
    Python::initialize();
    Python::attach(|py| {
        if py.import("numpy").is_err() || py.import("xarray").is_err() {
            eprintln!(
                "skipping to_xarray_exposes_validity_and_only_shared_nodata: numpy/xarray not importable"
            );
            return;
        }
        // Two bands over 2x3 pixels; zeros sit under both valid and invalid mask cells.
        let values = vec![0u8, 5, 0, 7, 0, 9, 3, 0, 0, 4, 0, 6];
        let alpha = vec![255u8, 255, 0, 0, 255, 128];
        let locals = PyDict::new(py);
        let put = |name: &str, arr: PyRasterArray| {
            locals.set_item(name, Py::new(py, arr).unwrap()).unwrap();
        };
        put(
            "masked",
            u8_raster(
                values.clone(),
                RasterMask::AlphaU8(alpha.clone()),
                &[None, None],
            ),
        );
        put(
            "all_valid",
            u8_raster(values.clone(), RasterMask::AllValid, &[None, None]),
        );
        let nodata_cases: [(&str, &[Option<f64>]); 6] = [
            ("nd_same", &[Some(-9999.0), Some(-9999.0)]),
            ("nd_nan", &[Some(f64::NAN), Some(f64::NAN)]),
            ("nd_differ", &[Some(0.0), Some(-9999.0)]),
            ("nd_first_only", &[Some(0.0), None]),
            ("nd_second_only", &[None, Some(0.0)]),
            ("nd_none", &[None, None]),
        ];
        for (name, nodata) in nodata_cases {
            put(
                name,
                u8_raster(values.clone(), RasterMask::AllValid, nodata),
            );
        }
        locals.set_item("values", values).unwrap();
        locals.set_item("alpha", alpha).unwrap();
        let code = cr#"
import numpy as np

raw = np.frombuffer(values, dtype=np.uint8).reshape(2, 2, 3)
valid = np.frombuffer(alpha, dtype=np.uint8).reshape(2, 3) != 0
oracle = np.ma.masked_array(raw.astype(np.float64), mask=np.broadcast_to(~valid, raw.shape))
assert (raw[:, valid] == 0).any() and (raw[:, ~valid] == 0).any()

# Default export: raw samples untouched and zero-copy, validity alongside as a coordinate.
da = masked.to_xarray()
assert da.dtype == np.uint8 and np.array_equal(da.values, raw)
assert np.shares_memory(da.values, masked.data)
assert da.coords["valid_mask"].dims == ("y", "x")
assert da.coords["valid_mask"].dtype == np.bool_
assert np.array_equal(da.coords["valid_mask"].values, valid)
assert "nodata" not in da.attrs and "band_nodata" not in da.coords

# mask=True: invalid pixels are NaN, valid zeros stay 0, reductions match masked NumPy.
m = masked.to_xarray(mask=True)
assert np.array_equal(np.isnan(m.values), np.broadcast_to(~valid, raw.shape))
assert np.array_equal(m.values[:, valid], raw[:, valid])
assert np.array_equal(m.coords["valid_mask"].values, valid)
assert int(m.count()) == oracle.count() == 8
assert float(m.sum()) == oracle.sum() == 23.0
assert float(m.mean()) == oracle.mean() == 2.875
assert np.array_equal(m.count("band").values, oracle.count(axis=0))
assert np.array_equal(m.sum(("y", "x")).values, oracle.sum(axis=(1, 2)))
assert np.array_equal(m.mean(("y", "x")).values, oracle.mean(axis=(1, 2)))
assert m.attrs["crs"] == da.attrs["crs"]
# The unmasked export cannot tell the zeros apart.
assert float(da.mean()) != oracle.mean()

# All-valid rasters: no coordinate, and mask=True stays zero-copy.
for flag in (False, True):
    av = all_valid.to_xarray(mask=flag)
    assert "valid_mask" not in av.coords
    assert av.dtype == np.uint8 and np.shares_memory(av.values, all_valid.data)

# Scalar nodata only when every band agrees.
assert nd_same.to_xarray().attrs["nodata"] == -9999.0
assert np.isnan(nd_nan.to_xarray().attrs["nodata"])
for arr in (nd_same, nd_nan, nd_none):
    assert "band_nodata" not in arr.to_xarray().coords
assert "nodata" not in nd_none.to_xarray().attrs
for arr, expected in (
    (nd_differ, [0.0, -9999.0]),
    (nd_first_only, [0.0, np.nan]),
    (nd_second_only, [np.nan, 0.0]),
):
    het = arr.to_xarray()
    assert "nodata" not in het.attrs and "_FillValue" not in het.attrs
    assert het.coords["band_nodata"].dims == ("band",)
    assert np.array_equal(het.coords["band_nodata"].values, expected, equal_nan=True)
    assert np.shares_memory(het.values, arr.data)
"#;
        py.run(code, Some(&locals), None).unwrap_or_else(|e| {
            e.print(py);
            panic!("to_xarray oracle check failed: {e}")
        });
    });
}

#[test]
fn array_copy_false_rejects_heterogeneous_bands_before_packing() {
    use cogzilla_tiler::BandBuffer;

    let grid = GeoBox::from_bbox([0., 0., 1., 1.], CrsModel::WGS84, 1, 1).unwrap();
    let raster = PyRasterArray::from_buffer(
        RasterBuffer::try_new(
            grid,
            RasterStorage::Heterogeneous(vec![
                BandBuffer::Scalar(RasterPlanes::U8(vec![7])),
                BandBuffer::Scalar(RasterPlanes::I16(vec![-3])),
            ]),
            RasterMask::AllValid,
            vec![BandMeta::default(); 2],
        )
        .unwrap(),
    );
    Python::initialize();
    Python::attach(|py| {
        let err = raster.__array__(py, None, Some(false)).unwrap_err();
        assert!(err.is_instance_of::<PyValueError>(py));
        assert!(err.to_string().contains("copy=False"));
        if py.import("numpy").is_ok() {
            let data = raster.__array__(py, None, None).unwrap();
            let values: Vec<f32> = data
                .bind(py)
                .call_method0("ravel")
                .unwrap()
                .call_method0("tolist")
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(values, [7.0, -3.0]);
        }
    });
}
