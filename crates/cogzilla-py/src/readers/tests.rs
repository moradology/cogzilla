use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use super::*;

fn unique_temp_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_py_readers_{label}_{}_{id}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Build a valid uncompressed single-band uint8 EPSG:4326 GeoTIFF covering `[0, 0, w, h]`.
fn make_minimal_geotiff(width: u32, height: u32, fill: u8) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(width, height).build_raw_ifd(
        1,
        8,
        1,
        &vec![fill; (width * height) as usize],
    )
}

/// Write a 3D `(time=4, y=4, x=4)` Zarr v2 consolidated store on disk where slice `t` has
/// constant value `10.0 + 10.0 * t`.
fn write_temporal_zarr_v2(root: &Path) {
    let f32_bytes = |vals: &[f32]| {
        vals.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let c0: Vec<f32> = (0..2)
        .flat_map(|t| vec![10.0 + 10.0 * (t as f32); 16])
        .collect();
    let c1: Vec<f32> = (2..4)
        .flat_map(|t| vec![10.0 + 10.0 * (t as f32); 16])
        .collect();
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64("time", &[0.0, 1.0, 2.0, 3.0], serde_json::json!({}))
        .coord_f64(
            "x",
            &[0.5, 1.5, 2.5, 3.5],
            serde_json::json!({ "standard_name": "longitude" }),
        )
        .coord_f64(
            "y",
            &[3.5, 2.5, 1.5, 0.5],
            serde_json::json!({ "standard_name": "latitude" }),
        )
        .array_meta(
            "temp",
            &[4, 4, 4],
            &[2, 4, 4],
            "<f4",
            &["time", "y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({}),
        )
        .chunk("temp", &[0, 0, 0], f32_bytes(&c0))
        .chunk("temp", &[1, 0, 0], f32_bytes(&c1))
        .write_to_dir(root);
}

#[test]
fn uniform_reader_api_point_statistics_render_and_zarr_sel() {
    Python::initialize();
    let tmp = unique_temp_dir("uniform_api");
    let tif_path = tmp.join("sample.tif");
    let raw_tif = make_minimal_geotiff(16, 16, 77);
    std::fs::write(&tif_path, &raw_tif).unwrap();

    let zarr_dir = tmp.join("temporal.zarr");
    std::fs::create_dir_all(&zarr_dir).unwrap();
    write_temporal_zarr_v2(&zarr_dir);

    let catalog_path = tmp.join("catalog.json");
    let catalog_json = serde_json::json!([
        {
            "id": "scene-1",
            "href": tif_path.to_string_lossy(),
            "bbox": [0.0, 0.0, 16.0, 16.0],
            "assets": {
                "data": { "href": tif_path.to_string_lossy() }
            }
        }
    ]);
    std::fs::write(&catalog_path, catalog_json.to_string()).unwrap();

    Python::attach(|py| {
        // 1. Buffer open_cog honours custom ctx cache_mb.
        let custom_ctx = PyContext {
            inner: ContextInner::new(16, None, 0, false).unwrap(),
        };
        let buf_bytes = PyBytes::new(py, &raw_tif);
        let cog_buf = open_cog(py, buf_bytes.as_any(), Some(&custom_ctx)).unwrap();
        assert_eq!(
            cog_buf.bind(py).borrow().as_super().ctx.cache_bytes,
            16 * 1024 * 1024
        );
        assert!(cog_buf.bind(py).is_instance_of::<PyDatasetReader>());
        assert!(cog_buf.bind(py).is_instance_of::<PyCogReader>());

        // 2. ZarrReader with `sel=["time=2"]` -> slice 2 has constant value 30.0.
        let zarr = open_zarr(
            py,
            zarr_dir.to_string_lossy().into_owned(),
            Some("temp".to_string()),
            None,
            Some(vec!["time=2".to_string()]),
            None,
        )
        .unwrap();
        assert!(zarr.bind(py).is_instance_of::<PyDatasetReader>());
        assert!(zarr.bind(py).is_instance_of::<PyZarrReader>());

        let zarr_pt = zarr
            .bind(py)
            .call_method1("point", (2.0f64, 2.0f64))
            .unwrap();
        let zarr_vals: Vec<Option<f64>> = zarr_pt.get_item("values").unwrap().extract().unwrap();
        assert_eq!(zarr_vals.len(), 1);
        assert!((zarr_vals[0].unwrap() - 30.0).abs() < 1e-4);

        let zarr_stats = zarr.bind(py).call_method0("statistics").unwrap();
        let zarr_b1 = zarr_stats.get_item("b1").unwrap();
        let zarr_mean: f64 = zarr_b1.get_item("mean").unwrap().extract().unwrap();
        assert!((zarr_mean - 30.0).abs() < 1e-4);

        let zarr_gbox = Py::new(
            py,
            PyGeoBox::from_geobox(
                GeoBox::from_bbox(
                    [0.0, 0.0, 4.0, 4.0],
                    crate::geobox::parse_crs("EPSG:4326").unwrap(),
                    4,
                    4,
                )
                .unwrap(),
            ),
        )
        .unwrap();
        let zarr_png: Vec<u8> = zarr
            .bind(py)
            .call_method1("render", (zarr_gbox.bind(py),))
            .unwrap()
            .extract()
            .unwrap();
        assert!(zarr_png.starts_with(b"\x89PNG"));

        // 3. StacReader from Python dict pointing to the local GeoTIFF.
        let stac_item = PyDict::new(py);
        stac_item.set_item("type", "Feature").unwrap();
        stac_item.set_item("id", "item-1").unwrap();
        stac_item
            .set_item("bbox", vec![0.0, 0.0, 16.0, 16.0])
            .unwrap();
        let assets_dict = PyDict::new(py);
        let data_asset = PyDict::new(py);
        data_asset
            .set_item("href", tif_path.to_string_lossy().as_ref())
            .unwrap();
        assets_dict.set_item("data", data_asset).unwrap();
        stac_item.set_item("assets", assets_dict).unwrap();

        let stac = open_stac(
            py,
            stac_item.as_any(),
            Some(vec!["data".to_string()]),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(stac.bind(py).is_instance_of::<PyDatasetReader>());
        assert!(stac.bind(py).is_instance_of::<PyStacReader>());

        // 4. MosaicReader from Catalog.
        let catalog = open_catalog(py, catalog_path.to_string_lossy().into_owned(), None).unwrap();
        let mosaic_init = PyMosaicReader::new(
            py,
            &catalog,
            Some(vec!["data".to_string()]),
            "first",
            None,
            None,
            None,
            Some(16),
            None,
        )
        .unwrap();
        let mosaic = Py::new(py, mosaic_init).unwrap();
        assert!(mosaic.bind(py).is_instance_of::<PyDatasetReader>());
        assert!(mosaic.bind(py).is_instance_of::<PyMosaicReader>());

        // Verify point, statistics, and geobox render uniformly on CogReader, StacReader, MosaicReader.
        let gbox = Py::new(
            py,
            PyGeoBox::from_geobox(
                GeoBox::from_bbox(
                    [0.0, 0.0, 16.0, 16.0],
                    crate::geobox::parse_crs("EPSG:4326").unwrap(),
                    8,
                    8,
                )
                .unwrap(),
            ),
        )
        .unwrap();

        let readers: [Bound<'_, PyAny>; 3] = [
            cog_buf.bind(py).clone().into_any(),
            stac.bind(py).clone().into_any(),
            mosaic.bind(py).clone().into_any(),
        ];
        for r in &readers {
            let pt = r.call_method1("point", (8.0f64, 8.0f64)).unwrap();
            let vals: Vec<Option<f64>> = pt.get_item("values").unwrap().extract().unwrap();
            assert!((vals[0].unwrap() - 77.0).abs() < 1e-4);

            let stats = r.call_method0("statistics").unwrap();
            let stats_dict = stats.cast::<PyDict>().unwrap();
            assert!(!stats_dict.is_empty());
            let first_band = stats_dict.values().get_item(0).unwrap();
            let mean: f64 = first_band.get_item("mean").unwrap().extract().unwrap();
            assert!((mean - 77.0).abs() < 1e-4);

            let png: Vec<u8> = r
                .call_method1("render", (gbox.bind(py),))
                .unwrap()
                .extract()
                .unwrap();
            assert!(png.starts_with(b"\x89PNG"));
        }

        // 5. Module-level read_batch supports both (reader, geoboxes) and [(reader, geobox), ...].
        let pair1 = PyTuple::new(py, [cog_buf.bind(py).as_any(), gbox.bind(py).as_any()]).unwrap();
        let pair2 = PyTuple::new(py, [stac.bind(py).as_any(), gbox.bind(py).as_any()]).unwrap();
        let pairs = PyList::new(py, [pair1, pair2]).unwrap();
        let batch_pairs = read_batch(
            py,
            pairs.as_any(),
            None,
            4,
            None,
            None,
            Some("nearest"),
            false,
            None,
            None,
        )
        .unwrap();
        assert_eq!(batch_pairs.len(), 2);
        assert_eq!(batch_pairs[0].buf.width(), 8);
        assert_eq!(batch_pairs[1].buf.height(), 8);

        // 6. open_stac(..., nodata=77.0) applies as default nodata on point() / read().
        let stac_nd = open_stac(
            py,
            stac_item.as_any(),
            Some(vec!["data".to_string()]),
            None,
            Some(77.0),
            None,
        )
        .unwrap();
        let nd_pt = stac_nd
            .bind(py)
            .call_method1("point", (8.0f64, 8.0f64))
            .unwrap();
        let nd_vals: Vec<Option<f64>> = nd_pt.get_item("values").unwrap().extract().unwrap();
        assert_eq!(nd_vals, vec![None]);

        // 7. Catalog.search(max_scenes=...) truncates results even on JSON scene catalogs.
        let multi_cat_path = tmp.join("multi_catalog.json");
        let multi_cat_json = serde_json::json!([
            { "id": "s1", "href": tif_path.to_string_lossy(), "bbox": [0.0, 0.0, 16.0, 16.0] },
            { "id": "s2", "href": tif_path.to_string_lossy(), "bbox": [0.0, 0.0, 16.0, 16.0] },
            { "id": "s3", "href": tif_path.to_string_lossy(), "bbox": [0.0, 0.0, 16.0, 16.0] }
        ]);
        std::fs::write(&multi_cat_path, multi_cat_json.to_string()).unwrap();
        let multi_cat =
            open_catalog(py, multi_cat_path.to_string_lossy().into_owned(), None).unwrap();
        let full_tbl = multi_cat
            .search(py, None, None, None, None, None, None)
            .unwrap();
        assert_eq!(full_tbl.rows.len(), 3);
        let lim_tbl = multi_cat
            .search(py, None, None, None, None, None, Some(1))
            .unwrap();
        assert_eq!(lim_tbl.rows.len(), 1);

        // 8. Context manager protocol on all 4 DatasetReader subclasses & OutOfBoundsError on point().
        let all_readers: [Bound<'_, PyAny>; 4] = [
            cog_buf.bind(py).clone().into_any(),
            zarr.bind(py).clone().into_any(),
            stac.bind(py).clone().into_any(),
            mosaic.bind(py).clone().into_any(),
        ];
        for r in &all_readers {
            let entered = r.call_method0("__enter__").unwrap();
            assert!(entered.is(r));
            let suppressed: bool = r
                .call_method1("__exit__", (py.None(), py.None(), py.None()))
                .unwrap()
                .extract()
                .unwrap();
            assert!(!suppressed);
            r.call_method0("close").unwrap();
        }

        // Querying a point outside the [0, 0, 16, 16] dataset raises OutOfBoundsError (not FileNotFoundError).
        let oob_err = cog_buf
            .bind(py)
            .call_method1("point", (120.0f64, 60.0f64))
            .expect_err("out-of-bounds point must fail");
        assert!(oob_err.is_instance_of::<crate::error::OutOfBoundsError>(py));
        assert!(oob_err.is_instance_of::<crate::error::CogzillaError>(py));
        assert!(!oob_err.is_instance_of::<pyo3::exceptions::PyFileNotFoundError>(py));
    });

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn readers_reopen_against_fresh_tiler_context_on_simulated_fork() {
    Python::initialize();
    let tmp = unique_temp_dir("fork_reopen");
    let tif_path = tmp.join("sample.tif");
    let raw_tif = make_minimal_geotiff(16, 16, 88);
    std::fs::write(&tif_path, &raw_tif).unwrap();

    let zarr_dir = tmp.join("temporal.zarr");
    std::fs::create_dir_all(&zarr_dir).unwrap();
    write_temporal_zarr_v2(&zarr_dir);

    let catalog_path = tmp.join("catalog.json");
    let catalog_json = serde_json::json!([
        {
            "id": "scene-1",
            "href": tif_path.to_string_lossy(),
            "bbox": [0.0, 0.0, 16.0, 16.0],
            "assets": {
                "data": { "href": tif_path.to_string_lossy() }
            }
        }
    ]);
    std::fs::write(&catalog_path, catalog_json.to_string()).unwrap();

    let disk_cache_dir = tmp.join("disk_cache");
    std::fs::create_dir_all(&disk_cache_dir).unwrap();

    Python::attach(|py| {
        let ctx = PyContext {
            inner: ContextInner::new(16, Some(disk_cache_dir.clone()), 4, false).unwrap(),
        };
        let tiler_before = ctx.inner.tiler().unwrap();
        let store_before = match &tiler_before.store {
            crate::store::PyByteStore::Native(s) => Arc::clone(s),
            crate::store::PyByteStore::Memory(_) => panic!("expected native store"),
        };
        assert!(store_before.disk_cache.is_some());

        // Open file-backed CogReader, ZarrReader, StacReader, and MosaicReader before fork.
        let tif_uri = pyo3::types::PyString::new(py, tif_path.to_string_lossy().as_ref());
        let cog = open_cog(py, tif_uri.as_any(), Some(&ctx)).unwrap();
        let zarr = open_zarr(
            py,
            zarr_dir.to_string_lossy().into_owned(),
            Some("temp".to_string()),
            None,
            Some(vec!["time=2".to_string()]),
            Some(&ctx),
        )
        .unwrap();

        let stac_item = PyDict::new(py);
        stac_item.set_item("type", "Feature").unwrap();
        stac_item.set_item("id", "item-1").unwrap();
        stac_item
            .set_item("bbox", vec![0.0, 0.0, 16.0, 16.0])
            .unwrap();
        let assets_dict = PyDict::new(py);
        let data_asset = PyDict::new(py);
        data_asset
            .set_item("href", tif_path.to_string_lossy().as_ref())
            .unwrap();
        assets_dict.set_item("data", data_asset).unwrap();
        stac_item.set_item("assets", assets_dict).unwrap();
        let stac = open_stac(
            py,
            stac_item.as_any(),
            Some(vec!["data".to_string()]),
            None,
            None,
            Some(&ctx),
        )
        .unwrap();

        let catalog =
            open_catalog(py, catalog_path.to_string_lossy().into_owned(), Some(&ctx)).unwrap();
        let mosaic_init = PyMosaicReader::new(
            py,
            &catalog,
            Some(vec!["data".to_string()]),
            "first",
            None,
            None,
            None,
            Some(16),
            Some(&ctx),
        )
        .unwrap();
        let mosaic = Py::new(py, mosaic_init).unwrap();

        // Record pre-fork handles.
        let zarr_asset_before = match zarr.bind(py).borrow().as_super().snapshot_reader() {
            Some(AnyReader::Zarr(r)) => Arc::as_ptr(&r.asset) as usize,
            _ => panic!("expected ZarrReader"),
        };
        match cog.bind(py).borrow().as_super().snapshot_reader() {
            Some(AnyReader::Cog(r)) => assert!(Arc::ptr_eq(&r.ctx, &tiler_before)),
            _ => panic!("expected CogReader"),
        }

        // Simulate os.fork() in child process across context and all readers.
        ctx.inner.simulate_fork_pid();
        cog.bind(py).borrow().as_super().simulate_fork_pid();
        zarr.bind(py).borrow().as_super().simulate_fork_pid();
        stac.bind(py).borrow().as_super().simulate_fork_pid();
        mosaic.bind(py).borrow().as_super().simulate_fork_pid();

        let gbox = Py::new(
            py,
            PyGeoBox::from_geobox(
                GeoBox::from_bbox(
                    [0.0, 0.0, 16.0, 16.0],
                    crate::geobox::parse_crs("EPSG:4326").unwrap(),
                    8,
                    8,
                )
                .unwrap(),
            ),
        )
        .unwrap();
        let zarr_gbox = Py::new(
            py,
            PyGeoBox::from_geobox(
                GeoBox::from_bbox(
                    [0.0, 0.0, 4.0, 4.0],
                    crate::geobox::parse_crs("EPSG:4326").unwrap(),
                    4,
                    4,
                )
                .unwrap(),
            ),
        )
        .unwrap();

        // Invoke operations on each reader after simulated fork.
        let cog_png: Vec<u8> = cog
            .bind(py)
            .call_method1("render", (gbox.bind(py),))
            .unwrap()
            .extract()
            .unwrap();
        assert!(cog_png.starts_with(b"\x89PNG"));
        let cog_pt = cog
            .bind(py)
            .call_method1("point", (8.0f64, 8.0f64))
            .unwrap();
        let cog_vals: Vec<Option<f64>> = cog_pt.get_item("values").unwrap().extract().unwrap();
        assert!((cog_vals[0].unwrap() - 88.0).abs() < 1e-4);

        let zarr_pt = zarr
            .bind(py)
            .call_method1("point", (2.0f64, 2.0f64))
            .unwrap();
        let zarr_vals: Vec<Option<f64>> = zarr_pt.get_item("values").unwrap().extract().unwrap();
        assert!((zarr_vals[0].unwrap() - 30.0).abs() < 1e-4);
        let zarr_png: Vec<u8> = zarr
            .bind(py)
            .call_method1("render", (zarr_gbox.bind(py),))
            .unwrap()
            .extract()
            .unwrap();
        assert!(zarr_png.starts_with(b"\x89PNG"));

        let stac_stats = stac.bind(py).call_method0("statistics").unwrap();
        let stac_dict = stac_stats.cast::<PyDict>().unwrap();
        let stac_mean: f64 = stac_dict
            .values()
            .get_item(0)
            .unwrap()
            .get_item("mean")
            .unwrap()
            .extract()
            .unwrap();
        assert!((stac_mean - 88.0).abs() < 1e-4);

        let mosaic_info = mosaic.bind(py).call_method0("info").unwrap();
        let mosaic_pt = mosaic
            .bind(py)
            .call_method1("point", (8.0f64, 8.0f64))
            .unwrap();
        let mosaic_vals: Vec<Option<f64>> =
            mosaic_pt.get_item("values").unwrap().extract().unwrap();
        assert!((mosaic_vals[0].unwrap() - 88.0).abs() < 1e-4);
        assert!(mosaic_info.is_instance_of::<PyDict>());

        // Verify every reader now uses the child's fresh TilerContext (with DiskBlockCache disabled).
        let tiler_after = ctx.inner.tiler().unwrap();
        let store_after = match &tiler_after.store {
            crate::store::PyByteStore::Native(s) => Arc::clone(s),
            crate::store::PyByteStore::Memory(_) => panic!("expected native store"),
        };
        assert!(!Arc::ptr_eq(&store_before, &store_after));
        assert!(!Arc::ptr_eq(&tiler_before, &tiler_after));
        assert!(
            store_after.disk_cache.is_none(),
            "DiskBlockCache must be disabled in forked child"
        );

        let cur_pid = std::process::id();
        assert_eq!(cog.bind(py).borrow().as_super().owner_pid(), cur_pid);
        assert_eq!(zarr.bind(py).borrow().as_super().owner_pid(), cur_pid);
        assert_eq!(stac.bind(py).borrow().as_super().owner_pid(), cur_pid);
        assert_eq!(mosaic.bind(py).borrow().as_super().owner_pid(), cur_pid);

        match cog.bind(py).borrow().as_super().snapshot_reader() {
            Some(AnyReader::Cog(r)) => assert!(Arc::ptr_eq(&r.ctx, &tiler_after)),
            _ => panic!("expected CogReader"),
        }
        match zarr.bind(py).borrow().as_super().snapshot_reader() {
            Some(AnyReader::Zarr(r)) => {
                assert_ne!(Arc::as_ptr(&r.asset) as usize, zarr_asset_before);
            }
            _ => panic!("expected ZarrReader"),
        }
        match stac.bind(py).borrow().as_super().snapshot_reader() {
            Some(AnyReader::Stac(reader)) => assert!(Arc::ptr_eq(&reader.ctx, &tiler_after)),
            _ => panic!("expected StacReader"),
        }
        match mosaic.bind(py).borrow().as_super().snapshot_reader() {
            Some(AnyReader::Mosaic(r)) => assert!(Arc::ptr_eq(&r.ctx, &tiler_after)),
            _ => panic!("expected MosaicReader"),
        }
    });

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn parse_resample_accepts_all_modes_and_rejects_unknown() {
    Python::initialize();
    Python::attach(|py| {
        // All 15 canonical ResampleMode names
        let canonical = [
            ("nearest", ResampleMode::Nearest),
            ("bilinear", ResampleMode::Bilinear),
            ("cubic", ResampleMode::Cubic),
            ("cubic_spline", ResampleMode::CubicSpline),
            ("lanczos", ResampleMode::Lanczos),
            ("average", ResampleMode::Average),
            ("mode", ResampleMode::Mode),
            ("gauss", ResampleMode::Gauss),
            ("rms", ResampleMode::Rms),
            ("min", ResampleMode::Min),
            ("max", ResampleMode::Max),
            ("med", ResampleMode::Med),
            ("q1", ResampleMode::Q1),
            ("q3", ResampleMode::Q3),
            ("sum", ResampleMode::Sum),
        ];
        for (name, expected) in canonical {
            let parsed =
                parse_resample(name).unwrap_or_else(|e| panic!("canonical '{name}' failed: {e}"));
            assert_eq!(parsed, expected);
            assert_eq!(parsed.as_str(), name);
        }

        // Canonical aliases, mixed case, and surrounding whitespace
        let aliases_and_case = [
            ("near", ResampleMode::Nearest),
            ("linear", ResampleMode::Bilinear),
            ("cubicspline", ResampleMode::CubicSpline),
            ("avg", ResampleMode::Average),
            ("median", ResampleMode::Med),
            ("BILINEAR", ResampleMode::Bilinear),
            (" Cubic_Spline ", ResampleMode::CubicSpline),
            ("  RMS\t", ResampleMode::Rms),
            ("MeDiAn", ResampleMode::Med),
            ("  Q1 ", ResampleMode::Q1),
            ("Q3", ResampleMode::Q3),
            ("SUM", ResampleMode::Sum),
        ];
        for (name, expected) in aliases_and_case {
            assert_eq!(
                parse_resample(name).unwrap_or_else(|e| panic!("'{name}' failed: {e}")),
                expected
            );
        }

        for bad in ["", "   ", "bicubic_invalid", "spline99", "not_a_mode"] {
            let err = parse_resample(bad).expect_err("invalid resample must fail");
            assert!(
                err.is_instance_of::<PyValueError>(py),
                "expected ValueError for '{bad}', got {err}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("unknown resample mode")
                    && msg.contains("nearest")
                    && msg.contains("sum"),
                "expected clear ValueError listing valid modes for '{bad}', got: {msg}"
            );
        }
    });
}

#[test]
fn parse_output_format_accepts_canonical_aliases_and_rejects_unknown() {
    use cogzilla_tiler::OutputFormat;

    Python::initialize();
    Python::attach(|py| {
        type FormatCheck = fn(&TilerOutputFormat) -> bool;
        let valid: [(&str, FormatCheck); 16] = [
            ("auto", |f| matches!(f, TilerOutputFormat::Auto)),
            ("png", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Png))
            }),
            (
                "webp",
                |f| matches!(f, TilerOutputFormat::Raster(OutputFormat::Webp { quality: Some(q) }) if (*q - 85.0).abs() < 1e-6),
            ),
            ("jpeg", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Jpeg { .. }))
            }),
            ("jpg", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Jpeg { .. }))
            }),
            ("npy", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Npy))
            }),
            ("geotiff", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
            ("tif", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
            ("tiff", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
            ("geojson", |f| matches!(f, TilerOutputFormat::GeoJson)),
            ("mvt", |f| matches!(f, TilerOutputFormat::Mvt)),
            // Case-insensitivity & whitespace trimming
            ("PNG", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Png))
            }),
            ("  JPG ", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Jpeg { .. }))
            }),
            ("GeoTiff", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
            (" TiFf\t", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
            (
                " WebP ",
                |f| matches!(f, TilerOutputFormat::Raster(OutputFormat::Webp { quality: Some(q) }) if (*q - 85.0).abs() < 1e-6),
            ),
        ];
        for (raw, check) in valid {
            let parsed =
                parse_output_format(raw).unwrap_or_else(|e| panic!("format '{raw}' failed: {e}"));
            assert!(
                check(&parsed),
                "unexpected parsed format for '{raw}': {parsed:?}"
            );
        }

        for bad in ["", "   ", "bmp", "gif", "bmp_unsupported"] {
            let err = parse_output_format(bad).expect_err("invalid format must fail");
            assert!(
                err.is_instance_of::<BadRequestError>(py),
                "expected BadRequestError for '{bad}', got {err}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("unknown tiler output format")
                    && msg.contains("png")
                    && msg.contains("geotiff"),
                "expected clear error listing valid formats for '{bad}', got: {msg}"
            );
        }
    });
}

#[test]
fn parse_pixel_selection_accepts_canonical_aliases_and_rejects_unknown() {
    Python::initialize();
    Python::attach(|py| {
        let valid = [
            ("first", Selection::First),
            ("highest", Selection::Highest),
            ("lowest", Selection::Lowest),
            ("mean", Selection::Mean),
            ("median", Selection::Median),
            ("stdev", Selection::Stdev),
            ("count", Selection::Count),
            ("lastbandlow", Selection::LastBandLow),
            ("lastbandhigh", Selection::LastBandHigh),
            ("iqr", Selection::Iqr),
            ("medoid", Selection::Medoid),
            ("quality_high", Selection::QualityHigh),
            ("quality_low", Selection::QualityLow),
            ("p1", Selection::Percentile(1)),
            ("p25", Selection::Percentile(25)),
            ("p99", Selection::Percentile(99)),
            // Canonical aliases & case/whitespace normalization
            ("std", Selection::Stdev),
            ("p50", Selection::Median),
            ("percentile_50", Selection::Median),
            ("percentile_10", Selection::Percentile(10)),
            ("qualityhigh", Selection::QualityHigh),
            ("qualitylow", Selection::QualityLow),
            ("  FIRST ", Selection::First),
            ("Std", Selection::Stdev),
            (" Percentile_75 ", Selection::Percentile(75)),
        ];
        for (raw, expected) in valid {
            assert_eq!(
                parse_pixel_selection(raw)
                    .unwrap_or_else(|e| panic!("pixel_selection '{raw}' failed: {e}")),
                expected
            );
        }

        for bad in ["", "   ", "p0", "p100", "not_a_selection"] {
            let err = parse_pixel_selection(bad).expect_err("invalid pixel_selection must fail");
            assert!(
                err.is_instance_of::<BadRequestError>(py),
                "expected BadRequestError for '{bad}', got {err}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("unknown pixel selection method") && msg.contains("first"),
                "expected clear error listing valid methods for '{bad}', got: {msg}"
            );
        }
    });
}

#[test]
fn parse_colormap_name_accepts_canonical_and_rejects_unknown() {
    Python::initialize();
    Python::attach(|py| {
        for raw in [
            "viridis",
            "MAGMA",
            "  terrain ",
            "rdylgn",
            "grayscale",
            "gray",
        ] {
            parse_colormap_name(raw).unwrap_or_else(|e| panic!("colormap '{raw}' failed: {e}"));
        }

        for bad in ["", "   ", "nonexistent_colormap_xyz"] {
            let err = parse_colormap_name(bad).expect_err("invalid colormap must fail");
            assert!(
                err.is_instance_of::<BadRequestError>(py),
                "expected BadRequestError for '{bad}', got {err}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("unknown colormap") && msg.contains("viridis"),
                "expected clear error for '{bad}', got: {msg}"
            );
        }
    });
}

#[test]
fn build_read_opts_validates_bands_expression_nodata_resample_and_ortho() {
    use cogzilla_tiler::BandSelection;

    Python::initialize();
    Python::attach(|py| {
        // Default all-bands read
        let def = build_read_opts(None, None, "bilinear", false, None, None).unwrap();
        assert!(matches!(def.bands, BandSelection::All));
        assert_eq!(def.resample, ResampleMode::Bilinear);
        assert!(!def.unscale);
        assert_eq!(def.nodata_override, None);
        assert_eq!(def.ortho.dem_url, None);

        // Explicit 1-based band selection + nodata + unscale + ortho_dem
        let with_bands = build_read_opts(
            Some(vec![3, 2, 1]),
            None,
            "nearest",
            true,
            Some(-9999.0),
            Some("https://example.com/dem.tif".to_string()),
        )
        .unwrap();
        assert!(matches!(with_bands.bands, BandSelection::Indices(ref v) if v == &[3, 2, 1]));
        assert_eq!(with_bands.resample, ResampleMode::Nearest);
        assert!(with_bands.unscale);
        assert_eq!(with_bands.nodata_override, Some(-9999.0));
        assert_eq!(
            with_bands.ortho.dem_url.as_deref(),
            Some("https://example.com/dem.tif")
        );

        // Empty band list falls back to BandSelection::All
        let empty_bands = build_read_opts(Some(vec![]), None, "cubic", false, None, None).unwrap();
        assert!(matches!(empty_bands.bands, BandSelection::All));

        // Single and multi-band expressions
        let single_expr = build_read_opts(
            None,
            Some("(b2 - b1) / (b2 + b1)"),
            "bilinear",
            false,
            None,
            None,
        )
        .unwrap();
        assert!(matches!(single_expr.bands, BandSelection::Expr(_)));

        let multi_expr =
            build_read_opts(None, Some("b1 * 2; b2 + 1"), "bilinear", false, None, None).unwrap();
        assert!(matches!(multi_expr.bands, BandSelection::ExprMulti(ref p) if p.len() == 2));

        // Empty / whitespace-only expression -> ValueError
        let err_empty = build_read_opts(None, Some("   ;  "), "bilinear", false, None, None)
            .expect_err("empty expression must fail");
        assert!(err_empty.is_instance_of::<PyValueError>(py));

        // Syntax-invalid expression -> ValueError
        let err_syntax = build_read_opts(None, Some("b1 + * )("), "bilinear", false, None, None)
            .expect_err("malformed expression must fail");
        assert!(err_syntax.is_instance_of::<PyValueError>(py));

        // Invalid or empty resample -> ValueError
        for bad in ["bogus", "", "   "] {
            let err_resample = build_read_opts(None, None, bad, false, None, None)
                .expect_err("invalid resample must fail");
            assert!(
                err_resample.is_instance_of::<PyValueError>(py),
                "expected ValueError for resample='{bad}', got {err_resample}"
            );
        }
    });
}

#[test]
fn build_render_plan_validates_format_rescale_colormap_bands_and_nodata() {
    use cogzilla_tiler::{OutputFormat, RenderStyle, TilerOutputFormat};

    Python::initialize();
    Python::attach(|py| {
        // Supported output formats
        type FormatCheck = fn(&TilerOutputFormat) -> bool;
        let formats: [(&str, FormatCheck); 6] = [
            ("png", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Png))
            }),
            ("jpeg", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Jpeg { .. }))
            }),
            ("jpg", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Jpeg { .. }))
            }),
            ("webp", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Webp { .. }))
            }),
            ("tif", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
            ("npy", |f| {
                matches!(f, TilerOutputFormat::Raster(OutputFormat::Npy))
            }),
        ];
        for (fmt, check) in formats {
            let plan = build_render_plan(
                || 3.into(),
                RenderGeoboxParams {
                    format: fmt,
                    bands: None,
                    expression: None,
                    resample: "bilinear",
                    rescale: None,
                    colormap: None,
                    return_mask: None,
                    unscale: false,
                    nodata: None,
                    ortho_dem: None,
                },
            )
            .unwrap_or_else(|e| panic!("format '{fmt}' failed: {e}"));
            assert!(check(&plan.format), "unexpected parsed format for '{fmt}'");
        }

        // Invalid output format -> BadRequestError
        let bad_fmt = build_render_plan(
            || 3.into(),
            RenderGeoboxParams {
                format: "bmp_unsupported",
                bands: None,
                expression: None,
                resample: "bilinear",
                rescale: None,
                colormap: None,
                return_mask: None,
                unscale: false,
                nodata: None,
                ortho_dem: None,
            },
        )
        .expect_err("unsupported format must fail");
        assert!(bad_fmt.is_instance_of::<BadRequestError>(py));

        // Single-band rescale + colormap + nodata propagation
        let single = build_render_plan(
            || 1.into(),
            RenderGeoboxParams {
                format: "png",
                bands: Some(vec![1]),
                expression: None,
                resample: "lanczos",
                rescale: Some((-10.0, 50.0)),
                colormap: Some("viridis"),
                return_mask: None,
                unscale: true,
                nodata: Some(-999.0),
                ortho_dem: None,
            },
        )
        .unwrap();
        assert_eq!(single.resample, ResampleMode::Lanczos);
        assert!(single.unscale);
        assert_eq!(single.nodata_override, Some(-999.0));
        assert!(matches!(
            single.style,
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (lo, hi),
                ..
            } if (lo + 10.0).abs() < 1e-6 && (hi - 50.0).abs() < 1e-6
        ));

        // 3-band RGB with rescale
        let rgb = build_render_plan(
            || 4.into(),
            RenderGeoboxParams {
                format: "png",
                bands: Some(vec![4, 3, 2]),
                expression: None,
                resample: "nearest",
                rescale: Some((0.0, 3000.0)),
                colormap: None,
                return_mask: None,
                unscale: false,
                nodata: None,
                ortho_dem: None,
            },
        )
        .unwrap();
        assert!(matches!(
            rgb.style,
            RenderStyle::Rgb {
                require_all_valid: false,
                bands_1based: [4, 3, 2],
                rescale_min: [0.0, 0.0, 0.0],
                rescale_max: [3000.0, 3000.0, 3000.0],
            }
        ));

        // Invalid colormap -> BadRequestError
        let bad_cmap = build_render_plan(
            || 1.into(),
            RenderGeoboxParams {
                format: "png",
                bands: Some(vec![1]),
                expression: None,
                resample: "bilinear",
                rescale: Some((0.0, 1.0)),
                colormap: Some("nonexistent_colormap_xyz"),
                return_mask: None,
                unscale: false,
                nodata: None,
                ortho_dem: None,
            },
        )
        .expect_err("unknown colormap must fail");
        assert!(bad_cmap.is_instance_of::<BadRequestError>(py));

        // Invalid or empty resample -> ValueError
        for bad in ["invalid_mode", "", "   "] {
            let bad_res = build_render_plan(
                || 3.into(),
                RenderGeoboxParams {
                    format: "png",
                    bands: None,
                    expression: None,
                    resample: bad,
                    rescale: None,
                    colormap: None,
                    return_mask: None,
                    unscale: false,
                    nodata: None,
                    ortho_dem: None,
                },
            )
            .expect_err("invalid resample in render plan must fail");
            assert!(bad_res.is_instance_of::<PyValueError>(py));
        }

        // Empty/whitespace format -> BadRequestError
        let empty_fmt = build_render_plan(
            || 3.into(),
            RenderGeoboxParams {
                format: "   ",
                bands: None,
                expression: None,
                resample: "bilinear",
                rescale: None,
                colormap: None,
                return_mask: None,
                unscale: false,
                nodata: None,
                ortho_dem: None,
            },
        )
        .expect_err("empty format must fail");
        assert!(empty_fmt.is_instance_of::<BadRequestError>(py));

        // Empty/whitespace colormap -> BadRequestError
        let empty_cmap = build_render_plan(
            || 1.into(),
            RenderGeoboxParams {
                format: "png",
                bands: Some(vec![1]),
                expression: None,
                resample: "bilinear",
                rescale: Some((0.0, 1.0)),
                colormap: Some("   "),
                return_mask: None,
                unscale: false,
                nodata: None,
                ortho_dem: None,
            },
        )
        .expect_err("empty colormap must fail");
        assert!(empty_cmap.is_instance_of::<BadRequestError>(py));

        // WebP preserves DEFAULT_WEBP_QUALITY (85.0) and unsupported raw/pbf formats fail.
        assert!(matches!(
            parse_output_format("webp").unwrap(),
            TilerOutputFormat::Raster(OutputFormat::Webp { quality: Some(q) }) if (q - 85.0).abs() < 1e-6
        ));
        for rejected in ["pbf", "raw_f32", "raw_f64", "npy_f64", "raw_rgba"] {
            let err = parse_output_format(rejected).expect_err("must reject unsupported format");
            assert!(
                err.is_instance_of::<BadRequestError>(py),
                "format={rejected}"
            );
        }
    });
}

#[test]
fn tile_geobox_for_validates_tms_coords_and_tile_size() {
    Python::initialize();
    Python::attach(|py| {
        let wm = tile_geobox_for("WebMercatorQuad", 2, 1, 2, Some(256)).unwrap();
        assert_eq!(wm.width, 256);
        assert_eq!(wm.height, 256);

        let crs84 = tile_geobox_for("WorldCRS84Quad", 0, 0, 0, Some(512)).unwrap();
        assert_eq!(crs84.width, 512);
        assert_eq!(crs84.height, 512);

        // Unknown TMS -> BadRequestError
        let bad_tms =
            tile_geobox_for("NoSuchTileMatrixSet", 0, 0, 0, Some(256)).expect_err("unknown TMS");
        assert!(bad_tms.is_instance_of::<BadRequestError>(py));

        // Out-of-range tile coord at z=0 -> BadRequestError
        let bad_coord =
            tile_geobox_for("WebMercatorQuad", 0, 1, 0, Some(256)).expect_err("bad tile coord");
        assert!(bad_coord.is_instance_of::<BadRequestError>(py));

        // Zero tile_size -> BadRequestError
        let bad_size =
            tile_geobox_for("WebMercatorQuad", 0, 0, 0, Some(0)).expect_err("zero tile_size");
        assert!(bad_size.is_instance_of::<BadRequestError>(py));
    });
}

#[test]
fn mosaic_reader_rejects_unknown_pixel_selection() {
    Python::initialize();
    let tmp = unique_temp_dir("bad_pixel_sel");
    let empty_cat_path = tmp.join("empty.json");
    std::fs::write(&empty_cat_path, "[]").unwrap();
    let cat_path = tmp.join("cat.json");
    let cat_json = serde_json::json!([
        { "id": "s1", "href": "memory://scene.tif", "bbox": [0.0, 0.0, 1.0, 1.0] }
    ]);
    std::fs::write(&cat_path, cat_json.to_string()).unwrap();

    Python::attach(|py| {
        // Empty scene catalog is rejected with ValueError
        let empty_err = open_catalog(py, empty_cat_path.to_string_lossy().into_owned(), None)
            .err()
            .expect("empty catalog must fail");
        assert!(empty_err.is_instance_of::<PyValueError>(py));

        let catalog = open_catalog(py, cat_path.to_string_lossy().into_owned(), None).unwrap();
        let err = PyMosaicReader::new(
            py,
            &catalog,
            None,
            "not_a_real_selection_mode",
            None,
            None,
            None,
            Some(16),
            None,
        )
        .err()
        .expect("unknown pixel_selection must fail");
        assert!(err.is_instance_of::<BadRequestError>(py));
    });

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn any_reader_forwards_working_mem_and_try_info() {
    let raw_tif = make_minimal_geotiff(8, 8, 42);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let store =
            PyByteStore::from_memory_bytes("mem://any_reader_fwd.tif", Bytes::from(raw_tif));
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let cog = Arc::new(
            CogReader::open(Arc::clone(&ctx), "mem://any_reader_fwd.tif")
                .await
                .unwrap(),
        );

        let wrapped = AnyReader::Cog(Arc::clone(&cog));

        // 1. working_mem() must forward the inner reader's WorkingMemoryBudget Arc.
        let inner_wm = cog.working_mem().expect("CogReader has working_mem");
        let wrapped_wm = wrapped
            .working_mem()
            .expect("AnyReader must forward working_mem");
        assert!(Arc::ptr_eq(inner_wm, wrapped_wm));

        // 2. try_info() must forward the inner reader's fallible metadata result.
        let inner_info = cog.try_info().unwrap();
        let wrapped_info = wrapped.try_info().unwrap();
        assert_eq!(wrapped_info.band_count, inner_info.band_count);
        assert_eq!(wrapped_info.bounds_wgs84, inner_info.bounds_wgs84);

        // 3. A failing inner try_info() (unsupported EPSG) must surface as Err through AnyReader.
        let bad_tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(8, 8)
            .epsg(2)
            .build_raw_ifd(1, 8, 1, &[0u8; 64]);
        let bad_store =
            PyByteStore::from_memory_bytes("mem://any_reader_bad_crs.tif", Bytes::from(bad_tif));
        let bad_ctx = Arc::new(TilerContext::new(bad_store, 4 * 1024 * 1024));
        let bad_cog = Arc::new(
            CogReader::open(Arc::clone(&bad_ctx), "mem://any_reader_bad_crs.tif")
                .await
                .unwrap(),
        );
        assert!(
            bad_cog.try_info().is_err(),
            "unsupported EPSG must fail try_info"
        );
        let bad_wrapped = AnyReader::Cog(Arc::clone(&bad_cog));
        assert!(
            bad_wrapped.try_info().is_err(),
            "AnyReader must forward try_info errors"
        );
    });
}

#[test]
fn python_canonical_option_names_973() {
    Python::initialize();
    Python::attach(|py| {
        let m = PyModule::new(py, "_cogzilla_parity_973").unwrap();
        crate::_cogzilla(&m).unwrap();

        // Build a tiny in-memory 2-band GeoTIFF so we exercise real PyO3 kwarg parsing.
        let raw_tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(8, 8)
            .epsg(4326)
            .bounds([-10.0, 40.0, -9.0, 41.0])
            .build_raw_ifd(2, 8, 1, &[42u8; 8 * 8 * 2]);
        let locals = PyDict::new(py);
        locals.set_item("cz", &m).unwrap();
        locals
            .set_item("tif_bytes", PyBytes::new(py, &raw_tif))
            .unwrap();

        let catalog_json = serde_json::json!([
            {
                "id": "s1",
                "href": "mem://unused.tif",
                "bbox": [-10.0, 40.0, -9.0, 41.0]
            }
        ])
        .to_string();
        let cat_path = std::env::temp_dir().join(format!(
            "cogzilla_py_parity_973_{}.json",
            std::process::id()
        ));
        std::fs::write(&cat_path, catalog_json).unwrap();
        locals
            .set_item("cat_path", cat_path.to_string_lossy().as_ref())
            .unwrap();

        let script = r#"
r = cz.open_cog(tif_bytes)
gb = cz.GeoBox.from_bbox([-10.0, 40.0, -9.0, 41.0], crs="EPSG:4326", width=8, height=8)
assert r.read(gb, bands=[1]).shape == r.read(gb, bands=1).shape == (1, 8, 8)
assert r.read(gb, nodata=0.0, resampling="cubic").shape == (2, 8, 8)
r.statistics(resampling="nearest")
assert len(r.render(gb, bands=1, colormap="viridis", rescale=(0.0, 255.0), return_mask=False)) > 8
cat = cz.open_catalog(cat_path)
assert len(cat.search(max_scenes=1)) == 1
assert cz.MosaicReader(cat, max_scenes=8) is not None
for method, kwargs in [
    (r.read, {"bidx": 1}), (r.read, {"resample": "nearest"}),
    (r.render, {"colormap_name": "viridis"}), (cat.search, {"limit": 1}),
    (cat.mosaic, {"scan_limit": 1}),
]:
    try:
        method(**kwargs)
    except TypeError:
        continue
    raise AssertionError(f"unexpectedly accepted {kwargs}")
"#;
        let code = std::ffi::CString::new(script).unwrap();
        py.run(&code, None, Some(&locals)).unwrap();

        let _ = std::fs::remove_file(&cat_path);
    });
}

#[test]
fn catalog_search_ranks_antimeridian_hits_before_limiting() {
    Python::initialize();
    let tmp = unique_temp_dir("crossing");
    let path = tmp.join("catalog.json");
    let scenes = serde_json::json!([
        {"href": "/east.tif", "bbox": [174,-1,176,1], "priority": 1},
        {"href": "/west.tif", "bbox": [-176,-1,-174,1], "priority": 3},
        {"href": "/both.tif", "bbox": [179,-1,-179,1], "priority": 2},
        {"href": "/center.tif", "bbox": [-1,-1,1,1], "priority": 4}
    ]);
    std::fs::write(&path, scenes.to_string()).unwrap();
    Python::attach(|py| {
        let cat = open_catalog(py, path.to_string_lossy().into_owned(), None).unwrap();
        for east in [-170.0, 190.0] {
            let search = |limit| {
                cat.search(
                    py,
                    Some([170.0, -10.0, east, 10.0]),
                    None,
                    None,
                    None,
                    None,
                    limit,
                )
                .unwrap()
                .rows
                .iter()
                .map(|r| r["primary_href"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>()
            };
            assert_eq!(search(None), ["/west.tif", "/both.tif", "/east.tif"]);
            assert_eq!(search(Some(1)), ["/west.tif"]);
        }
    });
    std::fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn mosaic_query_wraps_longitudes_before_splitting() {
    let canonical = [-170., -5., -160., 5.];
    assert_eq!(mosaic_query_boxes(canonical), vec![canonical]);
    assert_eq!(
        mosaic_query_boxes([190., -5., 200., 5.]),
        mosaic_query_boxes(canonical)
    );
    assert_eq!(
        mosaic_query_boxes([170., -5., 200., 5.]),
        vec![[170., -5., 180., 5.], [-180., -5., -160., 5.]]
    );
}

#[test]
fn stac_native_grid_default_read() {
    Python::initialize();
    let tmp = unique_temp_dir("adjacent");
    Python::attach(|py| {
        let item = PyDict::new(py);
        item.set_item("type", "Feature").unwrap();
        item.set_item("id", "adjacent").unwrap();
        item.set_item("bbox", [0., 0., 8., 4.]).unwrap();
        let assets = PyDict::new(py);
        for (name, x, value) in [("left", 0., 10.), ("right", 4., 20.)] {
            let path = tmp.join(format!("{name}.tif"));
            std::fs::write(
                &path,
                cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 4)
                    .bounds([x, 0., x + 4., 4.])
                    .build_f32_const(&[value]),
            )
            .unwrap();
            let asset = PyDict::new(py);
            asset.set_item("href", path.to_str().unwrap()).unwrap();
            assets.set_item(name, asset).unwrap();
        }
        item.set_item("assets", assets).unwrap();
        let ds = open_stac(
            py,
            item.as_any(),
            Some(vec!["left".into(), "right".into()]),
            None,
            None,
            None,
        )
        .unwrap();
        let ds = ds.bind(py);
        assert_eq!(
            ds.getattr("bounds").unwrap().extract::<[f64; 4]>().unwrap(),
            [0., 0., 8., 4.]
        );
        let kwargs = PyDict::new(py);
        kwargs.set_item("bands", 2).unwrap();
        kwargs.set_item("resampling", "nearest").unwrap();
        let result = ds.call_method("read", (), Some(&kwargs)).unwrap();
        let array = result.cast::<PyRasterArray>().unwrap().borrow();
        let pixels = array.buf.band_f32_slice(0).unwrap();
        assert_eq!(pixels.len(), 32);
        for row in pixels.as_chunks::<8>().0 {
            assert_eq!(&row[4..], &[20.; 4]);
        }
    });
    std::fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn projected_zarr_native_grid() {
    Python::initialize();
    let tmp = unique_temp_dir("projected.zarr");
    use serde_json::json;
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64("x", &[500., 1500.], json!({}))
        .coord_f64("y", &[1500., 500.], json!({}))
        .array_meta(
            "temp",
            &[2, 2],
            &[2, 2],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({"epsg":3857}),
        )
        .write_to_dir(&tmp);
    Python::attach(|py| {
        let ds = open_zarr(
            py,
            tmp.to_string_lossy().into_owned(),
            Some("temp".into()),
            None,
            None,
            None,
        )
        .unwrap();
        let ds = ds.bind(py);
        assert_eq!(
            ds.getattr("bounds").unwrap().extract::<[f64; 4]>().unwrap(),
            [0., 0., 2000., 2000.]
        );
        assert_eq!(
            ds.getattr("geobox")
                .unwrap()
                .getattr("crs")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            "EPSG:3857"
        );
    });
    std::fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn read_and_zonal_presets_skip_alpha_band() {
    Python::initialize();
    // Gray + unassociated alpha + extra data band: bands [10, 255, 30] -> data bands are [1, 3].
    let gray_alpha_extra = cogzilla_tiff::fixture::RawTiffBuilder::new(8, 8)
        .bands(3)
        .photometric(1)
        .extra_tag(
            338,
            3,
            2,
            [2u16, 0].into_iter().flat_map(u16::to_le_bytes).collect(),
        )
        .geo_4326_bbox([-10.0, -10.0, 10.0, 10.0])
        .pixels_u8(&[10, 255, 30].repeat(64))
        .build();
    // 4-band RGBA: only 3 data bands, so a 4-band preset like `bsi` must fail.
    let rgba = cogzilla_tiff::fixture::RawTiffBuilder::new(8, 8)
        .bands(4)
        .photometric(2)
        .extra_samples(2)
        .geo_4326_bbox([-10.0, -10.0, 10.0, 10.0])
        .pixels_u8(&[10, 20, 30, 255].repeat(64))
        .build();

    let expected_ndwi = (10.0_f32 - 30.0) / (10.0 + 30.0);
    Python::attach(|py| {
        let raw_bytes = PyBytes::new(py, &gray_alpha_extra);
        let ds = open_cog(py, raw_bytes.as_any(), None).unwrap();
        let ds = ds.bind(py);
        let gbox = ds.getattr("geobox").unwrap();

        let kwargs = PyDict::new(py);
        kwargs.set_item("expression", "ndwi").unwrap();
        kwargs.set_item("resampling", "nearest").unwrap();

        // ds.read(expression="ndwi")
        let arr = ds.call_method("read", (), Some(&kwargs)).unwrap();
        let px = arr
            .cast::<PyRasterArray>()
            .unwrap()
            .borrow()
            .buf
            .band_f32_slice(0)
            .unwrap()[0];
        assert!(
            (px - expected_ndwi).abs() < 1e-5,
            "read(ndwi) expected {expected_ndwi}, got {px}"
        );

        // ds.read_tile(6, 31, 31, expression="ndwi")
        let tile = ds
            .call_method("read_tile", (6u32, 31u32, 31u32), Some(&kwargs))
            .unwrap();
        let px = tile
            .cast::<PyRasterArray>()
            .unwrap()
            .borrow()
            .buf
            .band_f32_slice(0)
            .unwrap()[0];
        assert!(
            (px - expected_ndwi).abs() < 1e-5,
            "read_tile(ndwi) expected {expected_ndwi}, got {px}"
        );

        // ds.read_batch([gbox], expression="ndwi")
        let batch = ds
            .call_method("read_batch", (vec![gbox.clone()],), Some(&kwargs))
            .unwrap();
        let batch_items = batch.cast::<PyList>().unwrap();
        let px = batch_items
            .get_item(0)
            .unwrap()
            .cast::<PyRasterArray>()
            .unwrap()
            .borrow()
            .buf
            .band_f32_slice(0)
            .unwrap()[0];
        assert!(
            (px - expected_ndwi).abs() < 1e-5,
            "ds.read_batch(ndwi) expected {expected_ndwi}, got {px}"
        );

        // top-level read_batch([(ds, gbox)], expression="ndwi")
        let pair = PyTuple::new(py, [ds.as_any(), &gbox]).unwrap();
        let pairs = PyList::new(py, [pair]).unwrap();
        let pair_arrays = read_batch(
            py,
            pairs.as_any(),
            None,
            4,
            None,
            Some("ndwi"),
            Some("nearest"),
            false,
            None,
            None,
        )
        .unwrap();
        let px = pair_arrays[0].buf.band_f32_slice(0).unwrap()[0];
        assert!(
            (px - expected_ndwi).abs() < 1e-5,
            "read_batch(pairs, ndwi) expected {expected_ndwi}, got {px}"
        );

        // ds.zonal_stats(..., expression="ndwi")
        let zone = serde_json::json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"id": 1},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0], [-5.0, -5.0]]]
                }
            }]
        })
        .to_string();
        let zonal_kwargs = PyDict::new(py);
        zonal_kwargs.set_item("expression", "ndwi").unwrap();
        zonal_kwargs.set_item("resampling", "nearest").unwrap();
        let tbl = ds
            .call_method("zonal_stats", (zone,), Some(&zonal_kwargs))
            .unwrap();
        let mean = tbl.cast::<PyTable>().unwrap().borrow().rows[0]["mean"]
            .as_f64()
            .unwrap();
        assert!(
            (mean - f64::from(expected_ndwi)).abs() < 1e-5,
            "zonal_stats(ndwi) expected {expected_ndwi}, got {mean}"
        );

        // 4-band RGBA has only 3 data bands, so `bsi` (4 bands) must fail rather than binding alpha.
        let rgba_bytes = PyBytes::new(py, &rgba);
        let ds_rgba = open_cog(py, rgba_bytes.as_any(), None).unwrap();
        let ds_rgba = ds_rgba.bind(py);
        let bsi_kwargs = PyDict::new(py);
        bsi_kwargs.set_item("expression", "bsi").unwrap();
        bsi_kwargs.set_item("resampling", "nearest").unwrap();
        let err = ds_rgba
            .call_method("read", (), Some(&bsi_kwargs))
            .unwrap_err();
        assert!(
            err.to_string().contains("requires 4 bands, got 3"),
            "unexpected error for bsi on RGBA: {err}"
        );

        // Mosaic readers report placeholder band_count=1 before opening scenes, so multiband
        // presets like `ndwi` on an RGB mosaic must still succeed rather than failing with got 1.
        let tmp = unique_temp_dir("mosaic_ndwi");
        let rgb_path = tmp.join("rgb.tif");
        std::fs::write(
            &rgb_path,
            cogzilla_tiff::fixture::RawTiffBuilder::new(8, 8)
                .bands(3)
                .photometric(2)
                .geo_4326_bbox([-10.0, -10.0, 10.0, 10.0])
                .pixels_u8(&[10, 30, 50].repeat(64))
                .build(),
        )
        .unwrap();
        let mosaic_path = tmp.join("mosaic.json");
        std::fs::write(
            &mosaic_path,
            serde_json::json!({
                "mosaicjson": "0.0.3",
                "minzoom": 0,
                "maxzoom": 8,
                "quadkey_zoom": 0,
                "bounds": [-10.0, -10.0, 10.0, 10.0],
                "tiles": { "": [rgb_path.to_string_lossy()] }
            })
            .to_string(),
        )
        .unwrap();
        let catalog = open_catalog(py, mosaic_path.to_string_lossy().into_owned(), None).unwrap();
        let mosaic_init =
            PyMosaicReader::new(py, &catalog, None, "first", None, None, None, None, None).unwrap();
        let mosaic = Py::new(py, mosaic_init).unwrap();
        let mosaic_arr = mosaic
            .bind(py)
            .call_method("read", (gbox.clone(),), Some(&kwargs))
            .unwrap();
        let mosaic_px = mosaic_arr
            .cast::<PyRasterArray>()
            .unwrap()
            .borrow()
            .buf
            .band_f32_slice(0)
            .unwrap()[0];
        assert!(
            (mosaic_px - expected_ndwi).abs() < 1e-5,
            "mosaic.read(ndwi) expected {expected_ndwi}, got {mosaic_px}"
        );
        std::fs::remove_dir_all(tmp).unwrap();
    });
}
