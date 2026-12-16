//! Tiler-level integration test suite for [`ZarrReader`] (`Part of #1021`).
//!
//! Exercises `ZarrReader` over self-contained in-memory [`MemoryByteStore`] Zarr v2 and v3
//! fixtures (no external files or network):
//! - `open`, `info`, `variables`, `dims`, `coordinates`
//! - `read` (full extent, spatial sub-windowing, band selection, and expressions)
//! - `render` (PNG, RawF32, Auto, and vector format error handling)
//! - `point` (in-bounds finite, in-bounds nodata, and out-of-bounds)
//! - `statistics` (nodata exclusion and `nodata_override`)
//! - 3D temporal/coordinate slicing (`sel`, `bidx_0based`, `temporal_op`, `timeseries_at_points`)
//! - Error handling (missing store, invalid variable, invalid group, invalid selector, OOB read)

#![cfg(feature = "zarr")]

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, OutputFormat};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
#[cfg(feature = "zonal")]
use cogzilla_tiler::DatasetStatsOpts;
use cogzilla_tiler::ExprProgram;
use cogzilla_tiler::{
    BandSelection, DatasetReader, PointOpts, RasterMask, ReadOpts, RenderPlan, RenderStyle,
    TilerContext, TilerError, TilerOutputFormat, ZarrError, ZarrOpenOpts, ZarrReader,
};
use cogzilla_tms::GeoBox;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
#[cfg(feature = "zonal")]
use cogzilla_zonal::{StatCount, StatScalar};
use serde_json::json;

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn insert_fixture(mem: &MemoryByteStore, base: &str, builder: ZarrFixtureBuilder) {
    for (rel, bytes) in builder.build_files() {
        mem.insert(format!("{base}/{rel}"), bytes);
    }
}

#[cfg(feature = "zonal")]
fn stat_scalar_to_f64(s: StatScalar) -> f64 {
    match s {
        StatScalar::F32(v) => f64::from(v),
        StatScalar::F64(v) => v,
    }
}

/// Insert a 2D `(y=4, x=4)` consolidated Zarr v2 Float32 store covering `[0, 0, 4, 4]` in EPSG:4326.
fn insert_v2_2d_store(mem: &MemoryByteStore, base: &str, values: &[f32; 16]) {
    let b = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
        .array_meta(
            "temp",
            &[4, 4],
            &[4, 4],
            "<f4",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("temp", &[0, 0], f32_le_bytes(values));
    insert_fixture(mem, base, b);
}

/// Insert a 2D `(y=4, x=4)` consolidated Zarr v3 (`zarr.json`) Float32 store covering
/// `[-120.5, 31.5, -116.5, 35.5]` in EPSG:4326.
fn insert_v3_2d_store(mem: &MemoryByteStore, base: &str, values: &[f32; 16]) {
    let b = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .lat_lon_f64(&[35.0, 34.0, 33.0, 32.0], &[-120.0, -119.0, -118.0, -117.0])
        .array_meta(
            "temp",
            &[4, 4],
            &[4, 4],
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("temp", &[0, 0], f32_le_bytes(values));
    insert_fixture(mem, base, b);
}

/// Insert a 3D `(time=4, y=4, x=4)` consolidated Zarr v2 store where slice `t` has constant
/// value `10.0 * (t + 1)` and CF time units `"days since 2024-01-01"`.
fn insert_v2_3d_temporal_store(mem: &MemoryByteStore, base: &str) {
    let slice_chunk = |t0: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(32);
        for t in t0..t0 + 2 {
            out.extend(std::iter::repeat_n(10.0 * ((t + 1) as f32), 16));
        }
        f32_le_bytes(&out)
    };
    let b = ZarrFixtureBuilder::v2()
        .consolidated(true)
        .coord_f64(
            "time",
            &[0.0, 1.0, 2.0, 3.0],
            json!({ "units": "days since 2024-01-01" }),
        )
        .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
        .array_meta(
            "temp",
            &[4, 4, 4],
            &[2, 4, 4],
            "<f4",
            &["time", "y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("temp", &[0, 0, 0], slice_chunk(0))
        .chunk("temp", &[1, 0, 0], slice_chunk(2));
    insert_fixture(mem, base, b);
}

#[tokio::test]
async fn zarr_v2_open_info_windowed_read_and_band_selection() {
    let values: [f32; 16] = std::array::from_fn(|i| 10.0 + (i as f32) * 10.0);
    let mem = MemoryByteStore::new();
    insert_v2_2d_store(&mem, "mem://v2_read.zarr", &values);
    let ctx = TilerContext::new(mem, 4 * 1024 * 1024);

    // Open via ZarrReader::open directly with variable auto-detection (`None`).
    let reader = ZarrReader::open(
        &ctx.store,
        &ctx.zarr_caches,
        ctx.gpu.clone(),
        Some(ctx.stats.clone()),
        "mem://v2_read.zarr",
        None,
        None,
        &ZarrOpenOpts::default_pinned(),
    )
    .await
    .expect("open v2 zarr");

    assert_eq!(reader.variables(), vec!["temp"]);
    assert_eq!(
        reader.dims(),
        vec![("y".to_string(), 4), ("x".to_string(), 4)]
    );
    let mut coords = reader.coordinates();
    coords.sort();
    assert_eq!(coords, vec!["x", "y"]);

    let info = reader.info();
    assert_eq!((info.width, info.height, info.band_count), (4, 4, 1));
    assert_eq!(info.sample_type, SampleType::Float32);
    assert_eq!(info.band_descriptions, vec!["temp"]);
    assert_eq!(info.bounds_wgs84, [0.0, 0.0, 4.0, 4.0]);

    // Full-extent read
    let full_box =
        GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 4).expect("full geobox");
    let full_buf = reader
        .read(&full_box, &ReadOpts::default())
        .await
        .expect("full read");
    assert_eq!(
        (full_buf.width(), full_buf.height(), full_buf.bands()),
        (4, 4, 1)
    );
    assert!(matches!(full_buf.mask(), RasterMask::AllValid));
    let full_vals = full_buf.band_f32_slice(0).expect("f32 band");
    for (got, expected) in full_vals.iter().zip(values.iter()) {
        assert!(
            (got - expected).abs() < 1e-4,
            "got {got}, expected {expected}"
        );
    }

    // Spatial sub-windowing: top-right 2x2 quadrant ([2.0, 2.0, 4.0, 4.0]) -> rows 0..2, cols 2..4
    let sub_box =
        GeoBox::from_bbox([2.0, 2.0, 4.0, 4.0], CrsModel::WGS84, 2, 2).expect("sub geobox");
    let sub_buf = reader
        .read(
            &sub_box,
            &ReadOpts {
                bands: BandSelection::Indices(vec![1]),
                ..ReadOpts::default()
            },
        )
        .await
        .expect("sub-window read");
    assert_eq!(
        (sub_buf.width(), sub_buf.height(), sub_buf.bands()),
        (2, 2, 1)
    );
    let sub_vals = sub_buf.band_f32_slice(0).expect("f32 sub band");
    // Row 0 cols 2,3 = [30, 40]; Row 1 cols 2,3 = [70, 80]
    let expected_sub = [30.0f32, 40.0, 70.0, 80.0];
    for (got, expected) in sub_vals.iter().zip(expected_sub.iter()) {
        assert!(
            (got - expected).abs() < 1e-4,
            "got {got}, expected {expected}"
        );
    }

    // Band expression evaluation via BandSelection::Expr
    let expr = ExprProgram::compile("b1 * 2.0 + 5.0").expect("compile expr");
    let expr_buf = reader
        .read(
            &sub_box,
            &ReadOpts {
                bands: BandSelection::Expr(expr),
                ..ReadOpts::default()
            },
        )
        .await
        .expect("expr read");
    let expr_vals = expr_buf.band_f32_slice(0).expect("f32 expr band");
    for (got, base) in expr_vals.iter().zip(expected_sub.iter()) {
        let expected = base * 2.0 + 5.0;
        assert!(
            (got - expected).abs() < 1e-3,
            "got {got}, expected {expected}"
        );
    }
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_v3_open_info_read_point_and_statistics() {
    let values: [f32; 16] = std::array::from_fn(|i| 100.0 + (i as f32) * 5.0);
    let mem = MemoryByteStore::new();
    insert_v3_2d_store(&mem, "mem://v3_grid.zarr", &values);
    let ctx = TilerContext::new(mem, 4 * 1024 * 1024);

    let reader = ctx
        .open_zarr(
            "mem://v3_grid.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open v3 zarr");

    let info = reader.info();
    assert_eq!((info.width, info.height, info.band_count), (4, 4, 1));
    assert_eq!(info.sample_type, SampleType::Float32);
    assert_eq!(info.bounds_wgs84, [-120.5, 31.5, -116.5, 35.5]);

    let geobox = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::WGS84, 4, 4).expect("v3 geobox");
    let buf = reader
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("v3 read");
    let got = buf.band_f32_slice(0).expect("f32 band");
    assert!((got[0] - 100.0).abs() < 1e-4);
    assert!((got[15] - 175.0).abs() < 1e-4);

    // Point query at top-left cell center (-120.0, 35.0)
    let pt = reader
        .point(-120.0, 35.0, &PointOpts::default())
        .await
        .expect("v3 point");
    assert_eq!(pt.values.len(), 1);
    assert!((pt.values[0].expect("finite v3 point") - 100.0).abs() < 1e-4);

    // Whole-array statistics
    let stats = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .expect("v3 statistics");
    let b1 = stats.bands.get("b1").expect("b1 stats");
    assert!(matches!(b1.valid_pixels, StatCount::Int(16)));
    assert!((stat_scalar_to_f64(b1.min.unwrap()) - 100.0).abs() < 1e-4);
    assert!((stat_scalar_to_f64(b1.max.unwrap()) - 175.0).abs() < 1e-4);
    assert!((b1.mean.unwrap() - 137.5).abs() < 1e-4);
}

#[tokio::test]
async fn zarr_render_png_raw_f32_and_format_validation() {
    let values: [f32; 16] = std::array::from_fn(|i| 10.0 + (i as f32) * 10.0);
    let mem = MemoryByteStore::new();
    insert_v2_2d_store(&mem, "mem://v2_render.zarr", &values);
    let ctx = TilerContext::new(mem, 4 * 1024 * 1024);

    let reader = ctx
        .open_zarr(
            "mem://v2_render.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open v2 zarr");
    let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 4).expect("geobox");

    // 1. Render PNG
    let png_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let png = reader.render(&geobox, &png_plan).await.expect("render png");
    assert_eq!(png.content_type, "image/png");
    assert!(png.bytes.starts_with(PNG_MAGIC));

    // 2. Render RawF32 (raw little-endian float32 bytes: 1 band * 4 * 4 * 4 = 64 bytes)
    let raw_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::RawF32),
    );
    let raw = reader
        .render(&geobox, &raw_plan)
        .await
        .expect("render raw f32");
    assert_eq!(raw.content_type, "application/octet-stream");
    assert_eq!(
        raw.bytes.len(),
        4 * 4 * 4,
        "RawF32 output should be bands * w * h * 4 raw little-endian f32 bytes"
    );
    assert!(
        !raw.bytes.starts_with(b"II*\0") && !raw.bytes.starts_with(b"MM\0*"),
        "RawF32 output must be raw f32 bytes, not a TIFF container"
    );
    let raw_vals: Vec<f32> = raw
        .bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert!(
        raw_vals.iter().all(|v| v.is_finite()),
        "expected finite float32 pixels, got {raw_vals:?}"
    );

    // 2a. Render GeoTiff (actual GeoTIFF bytes with image/tiff content-type)
    let tif_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::GeoTiff(Default::default()),
    );
    let tif = reader
        .render(&geobox, &tif_plan)
        .await
        .expect("render geotiff");
    assert_eq!(tif.content_type, "image/tiff; application=geotiff");
    assert!(
        tif.bytes.starts_with(b"II*\0") || tif.bytes.starts_with(b"MM\0*"),
        "GeoTiff output should carry a valid TIFF header, got prefix {:?}",
        &tif.bytes[..tif.bytes.len().min(8)]
    );

    // 2b. Render Npy (raw unstyled float32 NumPy array)
    let npy_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Npy),
    );
    let npy = reader.render(&geobox, &npy_plan).await.expect("render npy");
    assert_eq!(npy.content_type, "application/x-binary");
    assert!(npy.bytes.starts_with(b"\x93NUMPY"));
    assert!(npy.bytes.len() > 16 * 4);

    // 3. Render Auto -> defaults to PNG
    let auto_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Auto,
    );
    let auto = reader
        .render(&geobox, &auto_plan)
        .await
        .expect("render auto");
    assert_eq!(auto.content_type, "image/png");
    assert!(auto.bytes.starts_with(PNG_MAGIC));

    // 4. Vector output format without RenderStyle::Vector is rejected as BadRequest
    let bad_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Mvt,
    );
    let err = reader.render(&geobox, &bad_plan).await.unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(_)),
        "expected BadRequest for MVT with SingleBand style, got {err:?}"
    );
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn zarr_point_in_bounds_nodata_and_out_of_bounds_and_statistics_nodata() {
    let mut values: [f32; 16] = std::array::from_fn(|i| 10.0 + (i as f32) * 10.0);
    // Mark cell (row=0, col=1) -> (x=1.5, y=3.5) and (row=3, col=3) -> (x=3.5, y=0.5) as NaN nodata.
    values[1] = f32::NAN;
    values[15] = f32::NAN;

    let mem = MemoryByteStore::new();
    insert_v2_2d_store(&mem, "mem://v2_nodata.zarr", &values);
    let ctx = TilerContext::new(mem, 4 * 1024 * 1024);

    let reader = ctx
        .open_zarr(
            "mem://v2_nodata.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open v2 nodata zarr");

    // In-bounds finite point at (0.5, 3.5) -> cell (row=0, col=0) = 10.0
    let finite_pt = reader
        .point(0.5, 3.5, &PointOpts::default())
        .await
        .expect("finite point");
    assert_eq!(finite_pt.values.len(), 1);
    assert!((finite_pt.values[0].expect("finite value") - 10.0).abs() < 1e-4);

    // In-bounds nodata point at (1.5, 3.5) -> cell (row=0, col=1) = NaN -> None
    let nodata_pt = reader
        .point(1.5, 3.5, &PointOpts::default())
        .await
        .expect("nodata point");
    assert_eq!(nodata_pt.values, vec![None]);

    // Out-of-bounds point -> OutOfBounds
    let oob_res = reader.point(50.0, -20.0, &PointOpts::default()).await;
    assert!(
        matches!(
            oob_res,
            Err(TilerError::OutOfBounds(_) | TilerError::Zarr(ZarrError::OutOfBounds { .. }))
        ),
        "expected OutOfBounds for OOB point, got {oob_res:?}"
    );

    // Statistics exclude the 2 NaN pixels (14 valid out of 16)
    let stats = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .expect("nodata stats");
    let b1 = stats.bands.get("b1").expect("b1 stats");
    assert!(matches!(b1.valid_pixels, StatCount::Int(14)));
    assert!((stat_scalar_to_f64(b1.min.unwrap()) - 10.0).abs() < 1e-4);
    assert!((stat_scalar_to_f64(b1.max.unwrap()) - 150.0).abs() < 1e-4);

    // Explicit nodata_override excludes an additional pixel (value 10.0 -> 13 valid)
    let stats_override = reader
        .statistics(&DatasetStatsOpts {
            nodata_override: Some(10.0),
            ..DatasetStatsOpts::default()
        })
        .await
        .expect("stats with nodata_override");
    let b1_ov = stats_override.bands.get("b1").expect("b1 override stats");
    assert!(matches!(b1_ov.valid_pixels, StatCount::Int(13)));
    assert!((stat_scalar_to_f64(b1_ov.min.unwrap()) - 30.0).abs() < 1e-4);
}

#[tokio::test]
async fn zarr_3d_temporal_and_coordinate_slicing() {
    let mem = MemoryByteStore::new();
    insert_v2_3d_temporal_store(&mem, "mem://v2_cube.zarr");
    let ctx = TilerContext::new(mem, 4 * 1024 * 1024);
    let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 4).expect("geobox");

    // 1. Coordinate slicing via ISO-8601 `sel` ("time=2024-01-03" -> t=2 -> value 30.0)
    let sel_opts = ZarrOpenOpts {
        sel: vec!["time=2024-01-03".into()],
        decode_times: true,
        require_pinned: true,
        ..ZarrOpenOpts::default()
    };
    let sel_reader = ctx
        .open_zarr("mem://v2_cube.zarr", Some("temp"), None, &sel_opts)
        .await
        .expect("open with sel");
    let sel_buf = sel_reader
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("read sel slice");
    assert!((sel_buf.band_f32_slice(0).unwrap()[0] - 30.0).abs() < 1e-3);

    // 2. Index slicing via `bidx_0based` (t=1 -> value 20.0)
    let bidx_opts = ZarrOpenOpts {
        bidx_0based: Some(1),
        decode_times: true,
        require_pinned: true,
        ..ZarrOpenOpts::default()
    };
    let bidx_reader = ctx
        .open_zarr("mem://v2_cube.zarr", Some("temp"), None, &bidx_opts)
        .await
        .expect("open with bidx_0based");
    let bidx_buf = bidx_reader
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("read bidx slice");
    assert!((bidx_buf.band_f32_slice(0).unwrap()[0] - 20.0).abs() < 1e-3);

    // 3. Temporal reduction across all 4 timesteps ("mean" of 10, 20, 30, 40 = 25.0)
    let mean_opts = ZarrOpenOpts {
        temporal_op: Some("mean".into()),
        decode_times: true,
        require_pinned: true,
        ..ZarrOpenOpts::default()
    };
    let mean_reader = ctx
        .open_zarr("mem://v2_cube.zarr", Some("temp"), None, &mean_opts)
        .await
        .expect("open temporal mean");
    let mean_buf = mean_reader
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("read temporal mean");
    assert!((mean_buf.band_f32_slice(0).unwrap()[0] - 25.0).abs() < 1e-3);

    // 4. Point timeseries extraction across all timesteps
    let base_reader = ctx
        .open_zarr(
            "mem://v2_cube.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open base 3d reader");
    let ts = base_reader
        .timeseries_at_points(&[], true, &[(0.5, 3.5)], None, false)
        .await
        .expect("timeseries_at_points");
    assert_eq!(ts.times.len(), 4);
    assert_eq!(ts.series.len(), 1);
    assert_eq!(
        ts.series[0].values,
        vec![Some(10.0), Some(20.0), Some(30.0), Some(40.0)]
    );
}

#[tokio::test]
async fn zarr_error_handling_missing_store_invalid_variable_group_and_oob_read() {
    let values: [f32; 16] = [42.0; 16];
    let mem = MemoryByteStore::new();
    insert_v2_2d_store(&mem, "mem://v2_err.zarr", &values);
    let ctx = TilerContext::new(mem, 4 * 1024 * 1024);

    // 1. Missing store URI
    let missing_store = ctx
        .open_zarr(
            "mem://does-not-exist.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await;
    assert!(
        missing_store.is_err(),
        "opening a nonexistent Zarr store must fail"
    );

    // 2. Invalid variable name
    let bad_var = ctx
        .open_zarr(
            "mem://v2_err.zarr",
            Some("no_such_variable"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await;
    assert!(bad_var.is_err(), "opening a nonexistent variable must fail");

    // 3. Invalid group path
    let bad_group = ctx
        .open_zarr(
            "mem://v2_err.zarr",
            Some("temp"),
            Some("missing_subgroup"),
            &ZarrOpenOpts::default_pinned(),
        )
        .await;
    assert!(bad_group.is_err(), "opening a nonexistent group must fail");

    // 4. Invalid coordinate selector dimension
    let bad_sel = ctx
        .open_zarr(
            "mem://v2_err.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts {
                sel: vec!["nonexistent_dim=0".into()],
                require_pinned: true,
                ..ZarrOpenOpts::default()
            },
        )
        .await;
    assert!(bad_sel.is_err(), "invalid selector dimension must fail");

    // 5. Out-of-bounds read returns an all-invalid NaN buffer rather than panicking
    let reader = ctx
        .open_zarr(
            "mem://v2_err.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open valid store");
    let oob_box =
        GeoBox::from_bbox([100.0, 50.0, 104.0, 54.0], CrsModel::WGS84, 4, 4).expect("oob geobox");
    let oob_buf = reader
        .read(&oob_box, &ReadOpts::default())
        .await
        .expect("oob read should succeed with empty mask");
    match oob_buf.mask() {
        RasterMask::AlphaU8(alpha) => {
            assert_eq!(alpha.len(), 16);
            assert!(
                alpha.iter().all(|&a| a == 0),
                "OOB read mask must be all invalid (0)"
            );
        }
        other => panic!("expected AlphaU8 all-zero mask for OOB read, got {other:?}"),
    }
    let oob_vals = oob_buf.band_f32_slice(0).expect("f32 band");
    assert!(
        oob_vals.iter().all(|v| v.is_nan()),
        "OOB read values must all be NaN"
    );
}

#[tokio::test]
async fn zarr_render_preserves_utm_epsg_geokey_and_rejects_unsupported_style_and_honors_caps() {
    let store = MemoryByteStore::new();
    let values: [f32; 16] = std::array::from_fn(|i| 10.0 + i as f32 * 5.0);
    insert_v2_2d_store(&store, "mem://v2_utm_1624.zarr", &values);
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let reader = ctx
        .open_zarr(
            "mem://v2_utm_1624.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open v2 store");

    // Fixture covers lon 0..4, lat 0..4 -> UTM 31N = EPSG:32631.
    let utm31 = CrsModel::from_epsg(32631).expect("EPSG:32631");
    let (minx, miny) = utm31.from_lonlat_deg(0.5, 0.5);
    let (maxx, maxy) = utm31.from_lonlat_deg(3.5, 3.5);
    let utm_box =
        GeoBox::from_bbox_epsg([minx, miny, maxx, maxy], 32631, 4, 4).expect("utm geobox");
    let tif_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Grayscale,
        },
        TilerOutputFormat::GeoTiff(Default::default()),
    );
    let tif = reader
        .render(&utm_box, &tif_plan)
        .await
        .expect("render utm geotiff");
    assert_eq!(tif.content_type, "image/tiff; application=geotiff");
    let parsed = cogzilla_tiff::parse_cog(&tif.bytes).expect("parse rendered geotiff");
    assert_eq!(
        parsed.epsg(),
        Some(32631),
        "projected UTM GeoTIFF must carry GeoKey 3072 == 32631, not 4326"
    );

    // 2. Unsupported RenderStyle (e.g. Rgb) returns explicit NotImplemented instead of silently falling back.
    let rgb_plan = RenderPlan::new(
        RenderStyle::Rgb {
            require_all_valid: false,
            bands_1based: [1, 1, 1],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let err = reader.render(&utm_box, &rgb_plan).await.unwrap_err();
    assert!(
        matches!(err, TilerError::NotImplemented(_)),
        "expected NotImplemented for RenderStyle::Rgb on ZarrReader, got {err:?}"
    );

    // 3. Per-reader ZarrCaps (1-byte chunk limit) must be enforced during render, not just read.
    let mut tiny_caps = cogzilla_zarr::ZarrCaps::from_env();
    tiny_caps.max_decoded_window_bytes = 1;
    let capped_reader = ctx
        .open_zarr(
            "mem://v2_utm_1624.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts {
                caps: Some(tiny_caps),
                ..ZarrOpenOpts::default_pinned()
            },
        )
        .await
        .expect("open capped store");
    let png_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Grayscale,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    assert!(
        capped_reader.render(&utm_box, &png_plan).await.is_err(),
        "per-reader max_chunk_bytes=1 must fail during render"
    );
}

#[tokio::test]
async fn zarr_render_tile_raster_honors_spec_expr_even_when_opts_flag_is_false() {
    let store = MemoryByteStore::new();
    let values: [f32; 16] = std::array::from_fn(|i| 10.0 + i as f32 * 5.0);
    insert_v2_2d_store(&store, "mem://v2_expr_1624.zarr", &values);
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let reader = ctx
        .open_zarr(
            "mem://v2_expr_1624.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open v2 store");

    let expr = ExprProgram::compile("b1 * 2").expect("compile b1 * 2");
    // Fast-path eligibility must derive directly from spec.expr.
    let opts = cogzilla_tiler::ZarrRenderOpts {
        resample: cogzilla_kernel::ResampleMode::Nearest,
        ..Default::default()
    };
    let spec_expr = cogzilla_tiler::ZarrRenderSpec {
        expr: Some(expr),
        ..Default::default()
    };
    let spec_plain = cogzilla_tiler::ZarrRenderSpec::default();
    let bounds = [0.0, 0.0, 4.0, 4.0];
    let coord = cogzilla_proj::TileCoord::new(0, 0, 0);

    let plain_256 = reader
        .render_tile_raster(
            "WorldCRS84Quad",
            4326,
            coord,
            &CrsModel::WGS84,
            bounds,
            256,
            256,
            0.0,
            &opts,
            &spec_plain,
            OutputFormat::Npy,
            "application/x-binary",
        )
        .await
        .expect("plain 256 npy");
    let doubled_256 = reader
        .render_tile_raster(
            "WorldCRS84Quad",
            4326,
            coord,
            &CrsModel::WGS84,
            bounds,
            256,
            256,
            0.0,
            &opts,
            &spec_expr,
            OutputFormat::Npy,
            "application/x-binary",
        )
        .await
        .expect("doubled 256 npy");
    assert_ne!(
        plain_256.bytes, doubled_256.bytes,
        "256px fast-path must not drop spec.expr"
    );
}

#[tokio::test]
async fn zarr_render_raw_f32_terrain_rgb_dem_nan_and_oob_parity() {
    let mem = MemoryByteStore::new();
    // 4x4 elevation ramp with a NaN/nodata pixel at (row=1, col=1) -> index 5.
    let mut vals: [f32; 16] = std::array::from_fn(|i| 100.0 + (i as f32) * 25.0);
    vals[5] = f32::NAN;
    insert_v2_2d_store(&mem, "mem://v2_raw_f32_alg.zarr", &vals);
    let ctx = TilerContext::new(mem, 4 * 1024 * 1024);

    let reader = ctx
        .open_zarr(
            "mem://v2_raw_f32_alg.zarr",
            Some("temp"),
            None,
            &ZarrOpenOpts::default_pinned(),
        )
        .await
        .expect("open v2 store");
    let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::WGS84, 4, 4).expect("geobox");

    // 1. TerrainRgb (Terrarium) + RawF32 -> 3 * 4 * 4 * 4 = 192 LE f32 bytes (not 48 u8 bytes).
    let mut terrain_plan = RenderPlan::new(
        RenderStyle::Terrain {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Terrarium {
                nodata_height: None,
            },
            math: None,
        },
        TilerOutputFormat::Raster(OutputFormat::RawF32),
    );
    terrain_plan.resample = cogzilla_kernel::ResampleMode::Nearest;
    let terrain = reader
        .render(&geobox, &terrain_plan)
        .await
        .expect("render terrain raw f32");
    assert_eq!(terrain.content_type, "application/octet-stream");
    assert_eq!(
        terrain.bytes.len(),
        3 * 4 * 4 * 4,
        "Terrarium RawF32 must be 3 CHW f32 planes (192 bytes)"
    );
    let tvals: Vec<f32> = terrain
        .bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // Pixel 0 is finite -> all 3 RGB channels finite in 0..=255.
    for band in 0..3 {
        let v = tvals[band * 16];
        assert!(
            v.is_finite() && (0.0..=255.0).contains(&v),
            "expected finite Terrarium channel {band} in 0..=255, got {v}"
        );
    }
    // Pixel 5 is NaN and nodata_height is None -> stays NaN across all 3 channels.
    for band in 0..3 {
        assert!(
            tvals[band * 16 + 5].is_nan(),
            "missing pixel must remain NaN in channel {band}, got {}",
            tvals[band * 16 + 5]
        );
    }

    // 2. DEM Slope + RawF32 -> preserves NaN for missing pixel (must not turn into 0.0).
    let mut slope_plan = RenderPlan::new(
        RenderStyle::Dem {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: ColormapName::Viridis,
            math: None,
        },
        TilerOutputFormat::Raster(OutputFormat::RawF32),
    );
    slope_plan.resample = cogzilla_kernel::ResampleMode::Nearest;
    let slope = reader
        .render(&geobox, &slope_plan)
        .await
        .expect("render slope raw f32");
    assert_eq!(slope.content_type, "application/octet-stream");
    assert_eq!(slope.bytes.len(), 4 * 4 * 4);
    let svals: Vec<f32> = slope
        .bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert!(
        svals[5].is_nan(),
        "DEM Slope on NaN pixel must preserve NaN, got {}",
        svals[5]
    );
    // Pixel (row=2, col=2) = index 10 has a complete finite 3x3 neighborhood (except NW=5 is NaN),
    // while pixel (row=3, col=3) = index 15 has finite neighbors (N=11, W=14, NW=10) -> finite slope.
    assert!(
        svals[15].is_finite(),
        "expected finite slope at valid pixel 15, got {}",
        svals[15]
    );

    // 3. Disjoint GeoBox on RawF32 returns OutOfBounds (parity with PNG/GeoTIFF).
    let oob_geobox =
        GeoBox::from_bbox([100.0, 10.0, 104.0, 14.0], CrsModel::WGS84, 4, 4).expect("oob geobox");
    let raw_plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 200.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::RawF32),
    );
    let err = reader.render(&oob_geobox, &raw_plan).await.unwrap_err();
    assert!(
        matches!(err, TilerError::Zarr(ZarrError::OutOfBounds { .. })),
        "expected ZarrError::OutOfBounds for disjoint RawF32 render, got {err:?}"
    );
}

#[tokio::test]
async fn greenwich_sampling_3031() {
    use cogzilla_kernel::ResampleMode::{Bilinear, Nearest};
    for (lon, row, center, half, mode, expected) in [
        (
            (0..360).map(|i| f64::from(i) + 0.5).collect(),
            (0..360).map(|i| if i == 359 { 100. } else { 0. }).collect(),
            -0.25,
            0.1,
            Bilinear,
            75.,
        ),
        (
            vec![0., 90., 180., 270., 360.],
            vec![0., 0., 0., 100., 0.],
            -45.,
            0.001,
            Bilinear,
            50.,
        ),
        (
            vec![90., 270.],
            vec![7., 7.],
            -0.000001,
            0.0000001,
            Nearest,
            7.,
        ),
        (
            vec![90., 270.],
            vec![0., 100.],
            -0.000001,
            0.0000001,
            Nearest,
            100.,
        ),
        (
            vec![60., 180., 300.],
            vec![100., 0., 100.],
            0.,
            1.,
            Bilinear,
            100.,
        ),
        (vec![270., 90.], vec![7., 7.], 0., 0.001, Nearest, 7.),
        (vec![90., 270.], vec![0., 100.], -45., 0.001, Bilinear, 75.),
        (vec![270., 90.], vec![100., 0.], -45., 0.001, Bilinear, 75.),
        (vec![90., 270.], vec![0., 100.], 45., 0.001, Bilinear, 25.),
    ] {
        let mem = MemoryByteStore::new();
        let url = "mem://greenwich.zarr";
        let mut fixture = ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(&[1., -1.], &lon)
            .array_meta(
                "temp",
                &[2, lon.len() as u64],
                &[2, 1],
                "<f4",
                &["y", "x"],
                json!("NaN"),
                json!({}),
            );
        for (i, &v) in row.iter().enumerate() {
            fixture = fixture.chunk("temp", &[0, i], f32_le_bytes(&[v, v]));
        }
        insert_fixture(&mem, url, fixture);
        let ctx = TilerContext::new(mem, 4 * 1024 * 1024);
        let reader = ZarrReader::open(
            &ctx.store,
            &ctx.zarr_caches,
            ctx.gpu.clone(),
            None,
            url,
            None,
            None,
            &ZarrOpenOpts {
                caps: Some(cogzilla_zarr::ZarrCaps {
                    max_chunks_per_request: 8,
                    ..Default::default()
                }),
                ..ZarrOpenOpts::default_pinned()
            },
        )
        .await
        .unwrap();
        let grid = GeoBox::from_bbox(
            [center - half, -0.001, center + half, 0.001],
            CrsModel::WGS84,
            1,
            1,
        )
        .unwrap();
        let buf = reader
            .read(
                &grid,
                &ReadOpts {
                    resample: mode,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(
            buf.band_f32_slice(0).unwrap(),
            &[expected],
            "{lon:?} {mode:?} {center}"
        );
        assert!(buf.mask().is_all_valid());
        let asset = &reader.asset;
        let batch = cogzilla_tiler::point_batch::sample_zarr_points(
            &asset.store,
            &asset.store_prefix,
            &asset.meta,
            asset.dims.x_axis,
            asset.dims.y_axis,
            &asset.geo,
            None,
            &[(center, 0.)],
            mode,
            false,
            None,
            2,
        )
        .await
        .unwrap();
        assert_eq!(batch.rows[0], [f64::from(expected)]);
        assert_eq!(batch.in_bounds_points, 1);
        if mode == Nearest {
            let point = reader
                .point(center, 0., &PointOpts::default())
                .await
                .unwrap();
            assert_eq!(point.values[0], Some(f64::from(expected)));
        }
    }
}
