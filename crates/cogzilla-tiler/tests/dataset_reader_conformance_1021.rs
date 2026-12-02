//! Shared [`DatasetReader`] trait conformance test suite (`Part of #1021`).
//!
//! Exercises `info()`, `read()`, `render()`, `point()` (in-bounds & out-of-bounds), and
//! `statistics()` across every `DatasetReader` implementation in `cogzilla-tiler` over
//! self-contained in-memory `MemoryByteStore` fixtures:
//! - [`CogReader`] (and `Arc<CogReader>`)
//! - [`MultiCogReader`]
//! - [`ZarrReader`]
//! - [`StacReader`]
//! - [`StacMultiEpochReader`]
//! - [`MosaicReader`]
//! - [`MosaicDiffReader`]
//!
//! Also verifies cross-reader numerical agreement when reading the exact same constant raster
//! value across `CogReader`, `MultiCogReader`, `StacReader`, `MosaicReader`, and `ZarrReader`.

#![cfg(feature = "native-io")]

use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, OutputFormat};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
};
use cogzilla_tiler::{
    CogReader, DatasetReader, DatasetStatsOpts, MultiCogReader, PointOpts, ReadOpts, RenderPlan,
    RenderStyle, TilerContext, TilerOutputFormat,
};
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{StatCount, StatScalar};

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const BOUNDS: [f64; 4] = [-10.0, 40.0, -9.0, 41.0];
const VALID_LON: f64 = -9.5;
const VALID_LAT: f64 = 40.5;
const OOB_LON: f64 = 50.0;
const OOB_LAT: f64 = -20.0;

fn stat_scalar_to_f64(s: StatScalar) -> f64 {
    match s {
        StatScalar::F32(v) => f64::from(v),
        StatScalar::F64(v) => v,
    }
}

fn stat_count_to_f64(c: StatCount) -> f64 {
    match c {
        StatCount::Int(n) => n as f64,
        StatCount::Float(v) => v,
    }
}

/// Build an in-memory multi-band Float32 GeoTIFF in EPSG:4326 with a deterministic gradient.
fn make_gradient_cog(w: u32, h: u32, bounds: [f64; 4], band_bases: &[f32]) -> Vec<u8> {
    let pixels = (w * h) as usize;
    let mut raw = Vec::with_capacity(band_bases.len() * pixels * 4);
    for &base in band_bases {
        for y in 0..h {
            for x in 0..w {
                let v = base + (x as f32) * 1.25 + (y as f32) * 1.75 + 2.0;
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        GeoTiffGridSpec {
            width: w,
            height: h,
            bbox: bounds,
            epsg: 4326,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec()
}

/// Build an in-memory single-band Float32 GeoTIFF filled with a constant value for exact
/// cross-reader numerical agreement checks.
fn make_constant_cog(w: u32, h: u32, bounds: [f64; 4], value: f32) -> Vec<u8> {
    let pixels = (w * h) as usize;
    let mut raw = Vec::with_capacity(pixels * 4);
    for _ in 0..pixels {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        GeoTiffGridSpec {
            width: w,
            height: h,
            bbox: bounds,
            epsg: 4326,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec()
}

/// Populate a tiny consolidated Zarr v2 Float32 grid in `MemoryByteStore`.
#[cfg(feature = "zarr")]
fn insert_zarr_v2_fixture(store: &MemoryByteStore, prefix: &str, values: &[f32; 16]) {
    let arr = serde_json::json!({
        "chunks": [4, 4],
        "compressor": null,
        "dtype": "<f4",
        "fill_value": null,
        "filters": null,
        "order": "C",
        "shape": [4, 4],
        "zarr_format": 2
    });
    let coord = serde_json::json!({
        "chunks": [4],
        "compressor": null,
        "dtype": "<f8",
        "fill_value": null,
        "filters": null,
        "order": "C",
        "shape": [4],
        "zarr_format": 2
    });
    let zmetadata = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "var/.zarray": arr,
            "var/.zattrs": { "_ARRAY_DIMENSIONS": ["lat", "lon"] },
            "lat/.zarray": coord,
            "lat/.zattrs": { "_ARRAY_DIMENSIONS": ["lat"] },
            "lon/.zarray": coord,
            "lon/.zattrs": { "_ARRAY_DIMENSIONS": ["lon"] }
        }
    });
    store.insert(
        format!("{prefix}/.zmetadata"),
        zmetadata.to_string().into_bytes(),
    );
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert(format!("{prefix}/var/0.0"), data);
    // Pixel centers spanning BOUNDS = [-10.0, 40.0, -9.0, 41.0]
    let lats: Vec<u8> = [40.875f64, 40.625, 40.375, 40.125]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    store.insert(format!("{prefix}/lat/0"), lats);
    let lons: Vec<u8> = [-9.875f64, -9.625, -9.375, -9.125]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    store.insert(format!("{prefix}/lon/0"), lons);
}

/// Shared [`DatasetReader`] conformance harness exercising `info()`, `read()`, `render()`,
/// `point()` (in-bounds and out-of-bounds), and `statistics()`.
async fn run_dataset_reader_conformance<R: DatasetReader>(reader: &R, label: &str) {
    // 1. info()
    let info = reader.info();
    let [min_lon, min_lat, max_lon, max_lat] = info.bounds_wgs84;
    assert!(
        info.bounds_wgs84.iter().all(|v| v.is_finite()),
        "{label}: bounds_wgs84 must be finite: {:?}",
        info.bounds_wgs84
    );
    assert!(
        min_lon < max_lon && min_lat < max_lat,
        "{label}: bounds_wgs84 must be strictly ordered: {:?}",
        info.bounds_wgs84
    );
    assert!(
        info.band_count > 0,
        "{label}: band_count must be > 0, got {}",
        info.band_count
    );
    assert!(
        (info.width > 0 && info.height > 0) || (info.width == 0 && info.height == 0),
        "{label}: width/height must both be >0 or both be 0, got {}x{}",
        info.width,
        info.height
    );

    // 2. read()
    let win_w = 8usize;
    let win_h = 8usize;
    let geobox = GeoBox::from_bbox(
        info.bounds_wgs84,
        CrsModel::Geographic,
        win_w as u32,
        win_h as u32,
    )
    .expect("valid GeoBox");
    let buf = reader
        .read(&geobox, &ReadOpts::default())
        .await
        .unwrap_or_else(|e| panic!("{label}: read() failed: {e}"));
    assert_eq!(buf.width(), win_w, "{label}: read() width mismatch");
    assert_eq!(buf.height(), win_h, "{label}: read() height mismatch");
    assert_eq!(
        buf.bands(),
        usize::from(info.band_count),
        "{label}: read() band count must match info().band_count"
    );
    for b in 0..buf.bands() {
        let plane = buf
            .band_to_f32(b)
            .unwrap_or_else(|| panic!("{label}: missing band plane {b}"));
        assert_eq!(plane.len(), win_w * win_h);
        assert!(
            plane.iter().all(|v| v.is_finite()),
            "{label}: read() band {b} must contain finite values"
        );
    }

    // 3. render() -> valid PNG output
    let plan = RenderPlan::new(
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Viridis,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );
    let rendered = reader
        .render(&geobox, &plan)
        .await
        .unwrap_or_else(|e| panic!("{label}: render() failed: {e}"));
    assert_eq!(rendered.content_type, "image/png");
    assert!(
        rendered.bytes.starts_with(PNG_MAGIC),
        "{label}: render() must produce valid PNG bytes"
    );

    // 4. point() in-bounds + out-of-bounds
    let pt = reader
        .point(VALID_LON, VALID_LAT, &PointOpts::default())
        .await
        .unwrap_or_else(|e| panic!("{label}: in-bounds point() failed: {e}"));
    assert_eq!(
        pt.values.len(),
        usize::from(info.band_count),
        "{label}: point().values length must match info().band_count"
    );
    assert_eq!(
        pt.band_names.len(),
        pt.values.len(),
        "{label}: point().band_names must match point().values"
    );
    for (i, val) in pt.values.iter().enumerate() {
        let v = val.unwrap_or_else(|| panic!("{label}: in-bounds point band {i} returned None"));
        assert!(
            v.is_finite(),
            "{label}: in-bounds point band {i} must be finite, got {v}"
        );
    }

    if let Ok(oob_pt) = reader.point(OOB_LON, OOB_LAT, &PointOpts::default()).await {
        assert!(
            oob_pt.values.iter().all(Option::is_none),
            "{label}: OOB point() must return None values when Ok, got {:?}",
            oob_pt.values
        );
    }

    // 5. statistics()
    let stats = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .unwrap_or_else(|e| panic!("{label}: statistics() failed: {e}"));
    assert_eq!(
        stats.bands.len(),
        usize::from(info.band_count),
        "{label}: statistics() band count must match info().band_count"
    );
    for (bname, bstat) in &stats.bands {
        let valid_px = stat_count_to_f64(bstat.valid_pixels);
        assert!(
            valid_px > 0.0,
            "{label}: statistics() band {bname} must have valid_pixels > 0"
        );
        let min = stat_scalar_to_f64(
            bstat
                .min
                .unwrap_or_else(|| panic!("{label}: band {bname} missing min")),
        );
        let max = stat_scalar_to_f64(
            bstat
                .max
                .unwrap_or_else(|| panic!("{label}: band {bname} missing max")),
        );
        let mean = bstat
            .mean
            .unwrap_or_else(|| panic!("{label}: band {bname} missing mean"));
        assert!(
            min.is_finite() && mean.is_finite() && max.is_finite(),
            "{label}: band {bname} min/mean/max must be finite: ({min}, {mean}, {max})"
        );
        assert!(
            min <= mean + 1e-6 && mean <= max + 1e-6,
            "{label}: band {bname} must satisfy min <= mean <= max, got ({min}, {mean}, {max})"
        );
    }
}

#[tokio::test]
async fn dataset_reader_conformance_cog_and_arc_1021() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://1021/cog.tif",
        make_gradient_cog(16, 16, BOUNDS, &[10.0, 50.0, 90.0]),
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://1021/cog.tif").await.unwrap();

    run_dataset_reader_conformance(&reader, "CogReader").await;

    // Blanket impl `DatasetReader for Arc<R>`
    let arc_reader = Arc::new(reader);
    run_dataset_reader_conformance(&arc_reader, "Arc<CogReader>").await;
}

#[tokio::test]
async fn dataset_reader_conformance_multi_cog_1021() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://1021/b1.tif",
        make_gradient_cog(16, 16, BOUNDS, &[12.0]),
    );
    store.insert(
        "mem://1021/b2.tif",
        make_gradient_cog(16, 16, BOUNDS, &[64.0]),
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let cogs = vec![
        ctx.open_cog("mem://1021/b1.tif").await.unwrap(),
        ctx.open_cog("mem://1021/b2.tif").await.unwrap(),
    ];
    let reader = MultiCogReader::new(ctx, cogs);

    run_dataset_reader_conformance(&reader, "MultiCogReader").await;
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn dataset_reader_conformance_zarr_1021() {
    use cogzilla_tiler::ZarrOpenOpts;

    let store = MemoryByteStore::new();
    let vals: [f32; 16] = std::array::from_fn(|i| 15.0 + (i as f32) * 2.5);
    insert_zarr_v2_fixture(&store, "mem://1021/grid.zarr", &vals);
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = ctx
        .open_zarr(
            "mem://1021/grid.zarr",
            Some("var"),
            None,
            &ZarrOpenOpts::default(),
        )
        .await
        .unwrap();

    run_dataset_reader_conformance(&reader, "ZarrReader").await;
}

#[cfg(feature = "stac")]
#[tokio::test]
async fn dataset_reader_conformance_stac_and_multi_epoch_1021() {
    use cogzilla_tiler::{
        AssetSpec, StacMultiEpochOpenOpts, StacMultiEpochReader, StacReader, stac_item_from_json,
    };

    let store = MemoryByteStore::new();
    store.insert(
        "mem://1021/t1_red.tif",
        make_gradient_cog(16, 16, BOUNDS, &[20.0]),
    );
    store.insert(
        "mem://1021/t1_nir.tif",
        make_gradient_cog(16, 16, BOUNDS, &[80.0]),
    );
    store.insert(
        "mem://1021/t2_red.tif",
        make_gradient_cog(16, 16, BOUNDS, &[35.0]),
    );
    store.insert(
        "mem://1021/t2_nir.tif",
        make_gradient_cog(16, 16, BOUNDS, &[95.0]),
    );

    let item1_json = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "epoch-1",
        "bbox": BOUNDS,
        "geometry": null,
        "properties": { "datetime": "2024-06-01T00:00:00Z" },
        "assets": {
            "red": { "href": "mem://1021/t1_red.tif", "type": "image/tiff; application=geotiff" },
            "nir": { "href": "mem://1021/t1_nir.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    let item2_json = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "epoch-2",
        "bbox": BOUNDS,
        "geometry": null,
        "properties": { "datetime": "2024-09-01T00:00:00Z" },
        "assets": {
            "red": { "href": "mem://1021/t2_red.tif", "type": "image/tiff; application=geotiff" },
            "nir": { "href": "mem://1021/t2_nir.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    let item1 = Arc::new(stac_item_from_json(&item1_json, "mem://1021/item1.json"));
    let item2 = Arc::new(stac_item_from_json(&item2_json, "mem://1021/item2.json"));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let stac_reader = StacReader::from_item(
        Arc::clone(&ctx),
        Arc::clone(&item1),
        &["red".to_string(), "nir".to_string()],
        None,
        None,
    )
    .await
    .unwrap();
    run_dataset_reader_conformance(&stac_reader, "StacReader").await;

    let specs = [AssetSpec::named("red")];
    let multi_epoch = StacMultiEpochReader::from_items(
        Arc::clone(&ctx),
        vec![Arc::clone(&item1), Arc::clone(&item2)],
        &StacMultiEpochOpenOpts {
            asset_specs: &specs,
            asset_bidx_by_name: &[],
            expr_raw: None,
            top_bidx: &[],
            nodata: None,
            asset_as_band: false,
        },
    )
    .await
    .unwrap();
    run_dataset_reader_conformance(&multi_epoch, "StacMultiEpochReader").await;

    // Documented discrepancy: when `expr_raw` is set on `StacMultiEpochReader`, `info().band_count`
    // reports the underlying input asset-slot count (2) whereas `read()` evaluates the expression
    // and returns 1 output band (unlike `MosaicDiffReader`, where `info().band_count` counts
    // expression outputs = 1).
    let multi_epoch_expr = StacMultiEpochReader::from_items(
        ctx,
        vec![item1, item2],
        &StacMultiEpochOpenOpts {
            asset_specs: &specs,
            asset_bidx_by_name: &[],
            expr_raw: Some("t2_red - t1_red"),
            top_bidx: &[],
            nodata: None,
            asset_as_band: false,
        },
    )
    .await
    .unwrap();
    assert_eq!(multi_epoch_expr.info().band_count, 2);
    let geobox = GeoBox::from_bbox(BOUNDS, CrsModel::Geographic, 8, 8).unwrap();
    let expr_buf = multi_epoch_expr
        .read(&geobox, &ReadOpts::default())
        .await
        .unwrap();
    assert_eq!(expr_buf.bands(), 1);
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn dataset_reader_conformance_mosaic_and_mosaic_diff_1021() {
    use cogzilla_catalog::{
        InMemoryCatalog, SceneEntry, parse_iso_datetime_bounds_ns, wgs84_bbox_to_3857,
    };
    use cogzilla_kernel::pixel_selection::Selection;
    use cogzilla_tiler::{MosaicDiffReader, MosaicQuery, MosaicReader, MosaicWindowSpec};

    let bbox_3857 = wgs84_bbox_to_3857(BOUNDS);
    let store = MemoryByteStore::new();
    store.insert(
        "mem://1021/m_jun.tif",
        make_gradient_cog(16, 16, BOUNDS, &[20.0]),
    );
    store.insert(
        "mem://1021/m_sep.tif",
        make_gradient_cog(16, 16, BOUNDS, &[55.0]),
    );

    let dt_jun = parse_iso_datetime_bounds_ns("2024-06-15T12:00:00Z").unwrap();
    let dt_sep = parse_iso_datetime_bounds_ns("2024-09-15T12:00:00Z").unwrap();
    let catalog = Arc::new(InMemoryCatalog::new_with_datetimes(vec![
        (
            SceneEntry {
                uri: "mem://1021/m_jun.tif".into(),
                bbox_3857,
                priority: 10,
            },
            Some(dt_jun),
        ),
        (
            SceneEntry {
                uri: "mem://1021/m_sep.tif".into(),
                bbox_3857,
                priority: 20,
            },
            Some(dt_sep),
        ),
    ]));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let mosaic_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&catalog),
        MosaicQuery {
            pixel_selection: Selection::First,
            ..MosaicQuery::default()
        },
    );
    run_dataset_reader_conformance(&mosaic_reader, "MosaicReader").await;

    let diff_reader = MosaicDiffReader::new(
        ctx,
        catalog,
        MosaicQuery::default(),
        vec![
            MosaicWindowSpec::new(
                "2024-06-01T00:00:00Z/2024-06-30T23:59:59Z",
                Selection::First,
            ),
            MosaicWindowSpec::new(
                "2024-09-01T00:00:00Z/2024-09-30T23:59:59Z",
                Selection::First,
            ),
        ],
        "t2_b1 - t1_b1",
    )
    .unwrap();
    run_dataset_reader_conformance(&diff_reader, "MosaicDiffReader").await;
}

#[cfg(all(feature = "zarr", feature = "stac", feature = "mosaic"))]
#[tokio::test]
async fn dataset_reader_cross_backend_numerical_agreement_1021() {
    use cogzilla_catalog::{InMemoryCatalog, SceneEntry, wgs84_bbox_to_3857};
    use cogzilla_kernel::pixel_selection::Selection;
    use cogzilla_tiler::{
        MosaicQuery, MosaicReader, StacReader, ZarrOpenOpts, stac_item_from_json,
    };

    const EXPECTED_VAL: f32 = 42.5;
    let store = MemoryByteStore::new();
    store.insert(
        "mem://1021/const.tif",
        make_constant_cog(16, 16, BOUNDS, EXPECTED_VAL),
    );
    insert_zarr_v2_fixture(&store, "mem://1021/const.zarr", &[EXPECTED_VAL; 16]);
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let cog = CogReader::open(Arc::clone(&ctx), "mem://1021/const.tif")
        .await
        .unwrap();
    let multi = MultiCogReader::new(
        Arc::clone(&ctx),
        vec![ctx.open_cog("mem://1021/const.tif").await.unwrap()],
    );
    let zarr = ctx
        .open_zarr(
            "mem://1021/const.zarr",
            Some("var"),
            None,
            &ZarrOpenOpts::default(),
        )
        .await
        .unwrap();
    let item = Arc::new(stac_item_from_json(
        &serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "const-item",
            "bbox": BOUNDS,
            "geometry": null,
            "properties": { "datetime": "2024-06-01T00:00:00Z" },
            "assets": {
                "data": { "href": "mem://1021/const.tif", "type": "image/tiff; application=geotiff" }
            }
        }),
        "mem://1021/const_item.json",
    ));
    let stac = StacReader::from_item(Arc::clone(&ctx), item, &["data".to_string()], None, None)
        .await
        .unwrap();
    let mosaic = MosaicReader::new(
        ctx,
        Arc::new(InMemoryCatalog::new(vec![SceneEntry {
            uri: "mem://1021/const.tif".into(),
            bbox_3857: wgs84_bbox_to_3857(BOUNDS),
            priority: 1,
        }])),
        MosaicQuery {
            pixel_selection: Selection::First,
            ..MosaicQuery::default()
        },
    );

    async fn check_value<R: DatasetReader>(r: &R, name: &str) {
        let pt = r
            .point(VALID_LON, VALID_LAT, &PointOpts::default())
            .await
            .unwrap();
        let v = pt.values[0].unwrap();
        assert!(
            (v - f64::from(EXPECTED_VAL)).abs() < 1e-4,
            "{name}: point() mismatch: expected {EXPECTED_VAL}, got {v}"
        );
        let stats = r.statistics(&DatasetStatsOpts::default()).await.unwrap();
        let mean = stats.bands.values().next().unwrap().mean.unwrap();
        assert!(
            (mean - f64::from(EXPECTED_VAL)).abs() < 1e-4,
            "{name}: statistics().mean mismatch: expected {EXPECTED_VAL}, got {mean}"
        );
    }

    check_value(&cog, "CogReader").await;
    check_value(&multi, "MultiCogReader").await;
    check_value(&zarr, "ZarrReader").await;
    check_value(&stac, "StacReader").await;
    check_value(&mosaic, "MosaicReader").await;
}
