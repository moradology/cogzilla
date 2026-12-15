use pyo3::types::PyDict;

use super::*;

#[test]
fn geobox_and_tms_equality_and_hashing() {
    Python::initialize();
    Python::attach(|py| {
        let g1 = Py::new(
            py,
            PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "EPSG:4326", 10, 10).unwrap(),
        )
        .unwrap();
        let g2 = Py::new(
            py,
            PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "epsg:4326", 10, 10).unwrap(),
        )
        .unwrap();
        let g3 = Py::new(
            py,
            PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "EPSG:4326", 20, 10).unwrap(),
        )
        .unwrap();

        assert!(g1.bind(py).eq(g2.bind(py)).unwrap());
        assert!(!g1.bind(py).eq(g3.bind(py)).unwrap());
        assert!(!g1.bind(py).eq("not a geobox").unwrap());
        assert_eq!(g1.bind(py).hash().unwrap(), g2.bind(py).hash().unwrap());

        // Usable as Python dict keys
        let d = PyDict::new(py);
        d.set_item(g1.bind(py), "tile-a").unwrap();
        let got: String = d.get_item(g2.bind(py)).unwrap().unwrap().extract().unwrap();
        assert_eq!(got, "tile-a");

        let t1 = Py::new(py, PyTms::new("WebMercatorQuad").unwrap()).unwrap();
        let t2 = Py::new(py, PyTms::new("WebMercatorQuad").unwrap()).unwrap();
        let t3 = Py::new(py, PyTms::new("WorldCRS84Quad").unwrap()).unwrap();

        assert!(t1.bind(py).eq(t2.bind(py)).unwrap());
        assert!(!t1.bind(py).eq(t3.bind(py)).unwrap());
        assert!(!t1.bind(py).eq(42).unwrap());
        assert_eq!(t1.bind(py).hash().unwrap(), t2.bind(py).hash().unwrap());

        d.set_item(t1.bind(py), "web-mercator").unwrap();
        let got_tms: String = d.get_item(t2.bind(py)).unwrap().unwrap().extract().unwrap();
        assert_eq!(got_tms, "web-mercator");
    });
}

#[test]
fn parse_crs_valid_forms_and_rejects_invalid() {
    Python::initialize();
    Python::attach(|py| {
        let (m4326, e4326) = parse_crs_with_epsg("EPSG:4326").unwrap();
        assert_eq!(m4326, CrsModel::WGS84);
        assert_eq!(e4326, Some(4326));

        let (m3857, e3857) = parse_crs_with_epsg("  epsg:3857 ").unwrap();
        assert_eq!(m3857, CrsModel::WEB_MERCATOR);
        assert_eq!(e3857, Some(3857));

        let (m_num, e_num) = parse_crs_with_epsg("4326").unwrap();
        assert_eq!(m_num, CrsModel::WGS84);
        assert_eq!(e_num, Some(4326));

        let (m_utm, e_utm) = parse_crs_with_epsg("32632").unwrap();
        assert_eq!(e_utm, Some(32632));
        assert_ne!(m_utm, CrsModel::WGS84);

        assert_eq!(parse_crs("OGC:CRS84").unwrap(), CrsModel::WGS84);

        for bad in ["", "   ", "EPSG:notanumber", "UNKNOWN:4326", "9999"] {
            let err = parse_crs_with_epsg(bad).expect_err("invalid CRS must fail");
            assert!(
                err.is_instance(py, BadRequestError::class(py).unwrap()),
                "expected BadRequestError for '{bad}', got {err}"
            );
        }
    });
}

#[test]
fn geobox_from_bbox_validates_bounds_dimensions_and_crs() {
    Python::initialize();
    Python::attach(|py| {
        let gb = PyGeoBox::from_bbox([-10.0, 20.0, 30.0, 40.0], "EPSG:4326", 40, 20).unwrap();
        assert_eq!(gb.width(), 40);
        assert_eq!(gb.height(), 20);
        assert_eq!(gb.shape(), (20, 40));
        assert_eq!(gb.crs(), "EPSG:4326");
        assert_eq!(gb.bounds(), (-10.0, 20.0, 30.0, 40.0));
        assert_eq!(gb.transform(), (1.0, 0.0, -10.0, 0.0, -1.0, 40.0));
        assert_eq!(gb.gdal_geotransform(), (-10.0, 1.0, 0.0, 40.0, 0.0, -1.0));

        // In EPSG:4326, min_lon > max_lon is interpreted as an antimeridian-crossing bbox
        let antimeridian =
            PyGeoBox::from_bbox([170.0, -10.0, -170.0, 10.0], "EPSG:4326", 20, 20).unwrap();
        assert!((antimeridian.transform().0 - 1.0).abs() < 1e-9);

        // In projected CRS (EPSG:3857), inverted x is invalid -> BadRequestError
        let err_proj_inv_x = PyGeoBox::from_bbox([10.0, 0.0, 0.0, 10.0], "EPSG:3857", 16, 16)
            .expect_err("inverted x in projected CRS must fail");
        assert!(err_proj_inv_x.is_instance(py, BadRequestError::class(py).unwrap()));

        // Invalid bboxes: inverted y, zero width, zero height, NaN, Inf
        for bad_bbox in [
            [0.0, 10.0, 10.0, 0.0],
            [5.0, 0.0, 5.0, 10.0],
            [0.0, 5.0, 10.0, 5.0],
            [f64::NAN, 0.0, 10.0, 10.0],
            [0.0, 0.0, f64::INFINITY, 10.0],
        ] {
            let err = PyGeoBox::from_bbox(bad_bbox, "EPSG:4326", 16, 16)
                .expect_err("invalid bbox must fail");
            assert!(
                err.is_instance(py, BadRequestError::class(py).unwrap()),
                "expected BadRequestError for {bad_bbox:?}, got {err}"
            );
        }

        // Zero width or height -> BadRequestError
        let err_w = PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "EPSG:4326", 0, 16)
            .expect_err("zero width must fail");
        assert!(err_w.is_instance(py, BadRequestError::class(py).unwrap()));

        let err_h = PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "EPSG:4326", 16, 0)
            .expect_err("zero height must fail");
        assert!(err_h.is_instance(py, BadRequestError::class(py).unwrap()));

        // Unknown CRS -> BadRequestError
        let err_crs = PyGeoBox::from_bbox([0.0, 0.0, 10.0, 10.0], "BAD:CRS", 16, 16)
            .expect_err("invalid CRS must fail");
        assert!(err_crs.is_instance(py, BadRequestError::class(py).unwrap()));
    });
}

#[test]
fn geobox_from_bbox_resolution_pad_crop_and_centered_utm_validation() {
    Python::initialize();
    Python::attach(|py| {
        // Scalar float resolution
        let scalar = 0.5f64.into_pyobject(py).unwrap().into_any();
        let gb = PyGeoBox::from_bbox_resolution(
            [0.0, 0.0, 10.0, 5.0],
            "EPSG:4326",
            Some(&scalar),
            false,
        )
        .unwrap();
        assert_eq!(gb.shape(), (10, 20));

        // Tuple (res_x, res_y) resolution with snap_origin=true
        let pair = (0.5f64, 0.25f64).into_pyobject(py).unwrap().into_any();
        let gb_pair =
            PyGeoBox::from_bbox_resolution([0.0, 0.0, 10.0, 5.0], "EPSG:4326", Some(&pair), true)
                .unwrap();
        assert_eq!(gb_pair.shape(), (20, 20));

        // Missing resolution -> BadRequestError
        let err_none =
            PyGeoBox::from_bbox_resolution([0.0, 0.0, 10.0, 10.0], "EPSG:4326", None, false)
                .expect_err("None resolution must fail");
        assert!(err_none.is_instance(py, BadRequestError::class(py).unwrap()));

        // Wrong type resolution -> BadRequestError
        let bad_type = "ten".into_pyobject(py).unwrap().into_any();
        let err_type = PyGeoBox::from_bbox_resolution(
            [0.0, 0.0, 10.0, 10.0],
            "EPSG:4326",
            Some(&bad_type),
            false,
        )
        .expect_err("string resolution must fail");
        assert!(err_type.is_instance(py, BadRequestError::class(py).unwrap()));

        // Non-positive resolution -> BadRequestError
        for bad_res in [0.0f64, -1.0f64] {
            let obj = bad_res.into_pyobject(py).unwrap().into_any();
            let err = PyGeoBox::from_bbox_resolution(
                [0.0, 0.0, 10.0, 10.0],
                "EPSG:4326",
                Some(&obj),
                false,
            )
            .expect_err("non-positive resolution must fail");
            assert!(err.is_instance(py, BadRequestError::class(py).unwrap()));
        }

        // Pad and crop roundtrip + over-crop rejection
        let padded = gb.pad(3).unwrap();
        assert_eq!(padded.shape(), (16, 26));
        let cropped = padded.crop(3).unwrap();
        assert_eq!(cropped.shape(), (10, 20));
        let over_crop = gb
            .crop(5)
            .expect_err("cropping away entire height must fail");
        assert!(over_crop.is_instance(py, BadRequestError::class(py).unwrap()));

        // centered_utm valid + invalid lat/resolution
        let utm = PyGeoBox::centered_utm(10.0, 45.0, 64, 64, 10.0).unwrap();
        assert_eq!(utm.crs(), "EPSG:32632");
        assert_eq!(utm.shape(), (64, 64));

        let bad_lat =
            PyGeoBox::centered_utm(10.0, 95.0, 64, 64, 10.0).expect_err("lat > 90 must fail");
        assert!(bad_lat.is_instance(py, BadRequestError::class(py).unwrap()));

        let bad_utm_res = PyGeoBox::centered_utm(10.0, 45.0, 64, 64, 0.0)
            .expect_err("zero resolution_m must fail");
        assert!(bad_utm_res.is_instance(py, BadRequestError::class(py).unwrap()));

        // TMS discovery & validation
        let all_tms = PyTms::list_all();
        assert!(all_tms.contains(&"WebMercatorQuad"));
        assert!(all_tms.contains(&"WorldCRS84Quad"));

        let bad_tms = PyTms::new("DoesNotExist")
            .err()
            .expect("unknown TMS must fail");
        assert!(bad_tms.is_instance(py, BadRequestError::class(py).unwrap()));

        let tms = PyTms::new("WebMercatorQuad").unwrap();
        assert_eq!(tms.id(), "WebMercatorQuad");
        assert_eq!(tms.crs(), "EPSG:3857");
        let tile_gb = tms.tile_geobox(1, 0, 1, Some(256)).unwrap();
        assert_eq!(tile_gb.shape(), (256, 256));
        let bad_tile = tms
            .tile_geobox(0, 2, 0, Some(256))
            .expect_err("out-of-range tile coord must fail");
        assert!(bad_tile.is_instance(py, BadRequestError::class(py).unwrap()));
    });
}

#[test]
fn geobox_formats_authority_codes_consistently_after_grid_operations() {
    for (raw, expected) in [
        ("4326", "EPSG:4326"),
        (" epsg:3857 ", "EPSG:3857"),
        ("OGC:CRS84", "EPSG:4326"),
        ("ESRI:54009", "ESRI:54009"),
    ] {
        let grid = PyGeoBox::new(raw, (1., 0., 0., 0., -1., 2.), 2, 2).unwrap();
        assert_eq!(grid.crs(), expected);
        assert_eq!(grid.pad(2).unwrap().crop(2).unwrap().crs(), expected);
        assert_eq!(PyGeoBox::from_geobox(grid.inner).crs(), expected);
    }
}

#[test]
fn custom_crs_preserves_central_meridian() {
    let grids = [15, 30].map(|lon| {
        let raw = format!("+proj=moll +lon_0={lon} +datum=WGS84");
        let grid = PyGeoBox::from_bbox([0., 0., 2., 2.], &raw, 2, 2).unwrap();
        assert_eq!(grid.crs(), raw);
        let rebuilt = PyGeoBox::new(&grid.crs(), grid.transform(), 2, 2).unwrap();
        assert_eq!(grid.inner, rebuilt.inner);
        grid
    });
    assert_ne!(grids[0].crs(), grids[1].crs());
}
