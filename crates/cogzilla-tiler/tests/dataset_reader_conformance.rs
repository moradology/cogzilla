//! Reusable [`DatasetReader`] trait conformance test suite.
//!
//! Exercises `info()`, `read()`, `render()`, `point()` (in-bounds & out-of-bounds), and
//! `statistics()` across every `DatasetReader` implementation in `cogzilla-tiler` over
//! self-contained in-memory `MemoryByteStore` fixtures:
//! - [`CogReader`] (and `Arc<CogReader>`)
//! - [`MultiCogReader`]
//! - [`ZarrReader`] (under `zarr`)
//! - [`StacReader`] and [`StacMultiEpochReader`] (under `stac`)
//! - [`MosaicReader`] and [`MosaicDiffReader`] (under `mosaic`)
//!
//! Also verifies cross-reader numerical agreement when reading the exact same constant raster
//! value across `CogReader`, `MultiCogReader`, `ZarrReader`, `StacReader`, and `MosaicReader`.

#![cfg(feature = "native-io")]

use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, DemAlgorithm, OutputFormat};
use cogzilla_proj::CrsModel;
#[cfg(feature = "zonal")]
use cogzilla_tiler::DatasetStatsOpts;
use cogzilla_tiler::ExprProgram;
use cogzilla_tiler::{
    CogReader, DatasetReader, MultiCogReader, PointOpts, ReadOpts, RenderPlan, RenderStyle,
    TilerContext, TilerError, TilerOutputFormat,
};
use cogzilla_tms::GeoBox;
#[cfg(feature = "zonal")]
use cogzilla_zonal::{StatCount, StatScalar};

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const BOUNDS: [f64; 4] = [-10.0, 40.0, -9.0, 41.0];
const VALID_LON: f64 = -9.5;
const VALID_LAT: f64 = 40.5;
const OOB_LON: f64 = 50.0;
const OOB_LAT: f64 = -20.0;

#[cfg(feature = "zonal")]
fn stat_scalar_to_f64(s: StatScalar) -> f64 {
    match s {
        StatScalar::F32(v) => f64::from(v),
        StatScalar::F64(v) => v,
    }
}

#[cfg(feature = "zonal")]
fn stat_count_to_f64(c: StatCount) -> f64 {
    match c {
        StatCount::Int(n) => n as f64,
        StatCount::Float(v) => v,
    }
}

/// Synthesize a multi-band `w x h` Float32 GeoTIFF in WGS84 (`EPSG:4326`) with
/// smooth finite gradient values so `min <= mean <= max` is non-trivial.
fn make_gradient_wgs84_cog(w: u32, h: u32, bounds: [f64; 4], band_offsets: &[f32]) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
        .bounds(bounds)
        .build_f32_fn(band_offsets.len(), |b, x, y| {
            band_offsets[b] + (x as f32) * 1.5 + (y as f32) * 2.0 + 1.0
        })
}

/// Build an in-memory single-band Float32 GeoTIFF filled with a constant value for exact
/// cross-reader numerical agreement checks.
#[cfg(all(feature = "zarr", feature = "stac", feature = "mosaic"))]
fn make_constant_wgs84_cog(w: u32, h: u32, bounds: [f64; 4], value: f32) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
        .bounds(bounds)
        .build_f32_const(&[value])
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

/// Shared [`DatasetReader`] conformance contract.
///
/// Verifies `info()`, `read()`, `render()`, `point()` (in-bounds and out-of-bounds),
/// and `statistics()` against any `DatasetReader` implementation.
async fn assert_dataset_reader_conformance<R: DatasetReader>(reader: &R, label: &str) {
    // 1. info(): finite ordered bounds, non-empty bands, consistent native grid dimensions
    let info = reader.info();
    let [min_lon, min_lat, max_lon, max_lat] = info.bounds_wgs84;
    assert!(
        info.bounds_wgs84.iter().all(|v| v.is_finite()),
        "{label}: info().bounds_wgs84 must be finite: {:?}",
        info.bounds_wgs84
    );
    assert!(
        min_lon < max_lon && min_lat < max_lat,
        "{label}: info().bounds_wgs84 must be ordered (min < max): {:?}",
        info.bounds_wgs84
    );
    assert!(
        info.band_count > 0,
        "{label}: info().band_count must be > 0, got {}",
        info.band_count
    );
    assert!(
        (info.width > 0 && info.height > 0) || (info.width == 0 && info.height == 0),
        "{label}: info() width/height must both be positive (gridded) or both 0 (virtual mosaic), got {}x{}",
        info.width,
        info.height
    );

    // 2. read(): small window returns finite pixel data matching band count & dimensions
    let win_w = 8usize;
    let win_h = 8usize;
    let geobox = GeoBox::from_bbox(
        info.bounds_wgs84,
        CrsModel::WGS84,
        win_w as u32,
        win_h as u32,
    )
    .expect("valid GeoBox from info().bounds_wgs84");
    let buf = reader
        .read(&geobox, &ReadOpts::default())
        .await
        .unwrap_or_else(|e| panic!("{label}: DatasetReader::read failed: {e}"));
    assert_eq!(
        buf.width(),
        win_w,
        "{label}: read() width must match requested GeoBox"
    );
    assert_eq!(
        buf.height(),
        win_h,
        "{label}: read() height must match requested GeoBox"
    );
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
            "{label}: read() band {b} should contain finite values over full fixture bounds"
        );
    }

    // 3. render(): produces valid PNG bytes starting with PNG magic header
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
        .unwrap_or_else(|e| panic!("{label}: DatasetReader::render failed: {e}"));
    assert_eq!(rendered.content_type, "image/png");
    assert!(
        rendered.bytes.starts_with(PNG_MAGIC),
        "{label}: rendered PNG must start with PNG magic bytes"
    );

    // 3b. render() invalid-input gate across all DatasetReader implementations.
    let mut zero_w = geobox.clone();
    zero_w.width = 0;
    let mut padded = plan.clone();
    padded.buffer_px = 2;
    let dem_const = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Terrain,
        math: Some(ExprProgram::compile("5").unwrap()),
    };
    let mb = RenderStyle::MultiBand {
        bands_1based: vec![1],
    };
    let em = RenderStyle::ExprMulti {
        progs: vec![ExprProgram::compile("b1").unwrap()],
    };
    let png = TilerOutputFormat::Raster(OutputFormat::Png);
    for (name, gb, p) in [
        ("MultiBand+PNG", &geobox, RenderPlan::new(mb, png.clone())),
        (
            "ExprMulti+Auto",
            &geobox,
            RenderPlan::new(em, TilerOutputFormat::Auto),
        ),
        (
            "SingleBand+MVT",
            &geobox,
            RenderPlan::new(plan.style.clone(), TilerOutputFormat::Mvt),
        ),
        ("const DEM math", &geobox, RenderPlan::new(dem_const, png)),
        ("zero width+pad", &zero_w, padded),
        (
            "pad overflow",
            &geobox,
            RenderPlan {
                buffer_px: u32::MAX,
                ..plan.clone()
            },
        ),
    ] {
        let res = reader.render(gb, &p).await;
        assert!(
            matches!(res, Err(TilerError::BadRequest(_))),
            "{label}: {name} got {res:?}"
        );
    }

    // 3c. A grid rotated 90 degrees over the same extent either renders at the requested size
    //     or is refused with NotImplemented, never another error.
    let aff = geobox.affine;
    let rotated = GeoBox::new(
        CrsModel::WGS84,
        cogzilla_tms::Affine2D {
            a: 0.0,
            b: aff.a,
            c: aff.c,
            d: aff.e,
            e: 0.0,
            f: aff.f,
        },
        geobox.height,
        geobox.width,
    )
    .unwrap();
    match reader.render(&rotated, &plan).await {
        Ok(out) => {
            // PNG IHDR: big-endian width and height at bytes 16..24.
            assert!(
                out.bytes.starts_with(PNG_MAGIC),
                "{label}: rotated render must be PNG"
            );
            let dim = |i: usize| u32::from_be_bytes(out.bytes[i..i + 4].try_into().unwrap());
            assert_eq!(
                (dim(16), dim(20)),
                (rotated.width, rotated.height),
                "{label}"
            );
        }
        Err(TilerError::NotImplemented(_)) => {}
        Err(e) => panic!("{label}: rotated grid must render or return NotImplemented, got {e:?}"),
    }

    // 4. point(): in-bounds returns finite values matching band count; OOB returns None or Err
    let pt = reader
        .point(VALID_LON, VALID_LAT, &PointOpts::default())
        .await
        .unwrap_or_else(|e| {
            panic!("{label}: DatasetReader::point at valid coordinates failed: {e}")
        });
    assert_eq!(
        pt.values.len(),
        usize::from(info.band_count),
        "{label}: point() values length must match info().band_count"
    );
    assert_eq!(
        pt.band_names.len(),
        pt.values.len(),
        "{label}: point() band_names must align with values"
    );
    for (idx, val) in pt.values.iter().enumerate() {
        let v = val.unwrap_or_else(|| {
            panic!(
                "{label}: point({VALID_LON}, {VALID_LAT}) band {idx} returned None on valid fixture"
            )
        });
        assert!(
            v.is_finite(),
            "{label}: point({VALID_LON}, {VALID_LAT}) band {idx} must be finite, got {v}"
        );
    }

    if let Ok(oob_pt) = reader.point(OOB_LON, OOB_LAT, &PointOpts::default()).await {
        assert!(
            oob_pt.values.iter().all(Option::is_none),
            "{label}: out-of-bounds point({OOB_LON}, {OOB_LAT}) must return None values when Ok, got {:?}",
            oob_pt.values
        );
    }

    #[cfg(feature = "zonal")]
    assert_dataset_statistics(reader, label, info.band_count).await;
}

#[cfg(feature = "zonal")]
async fn assert_dataset_statistics<R: DatasetReader>(reader: &R, label: &str, band_count: u16) {
    // 5. statistics(): valid DatasetStatistics with valid_pixels > 0 and min <= mean <= max
    let stats = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .unwrap_or_else(|e| panic!("{label}: DatasetReader::statistics failed: {e}"));
    assert_eq!(
        stats.bands.len(),
        usize::from(band_count),
        "{label}: statistics() band count must match info().band_count"
    );
    for (name, band) in &stats.bands {
        let valid_px = stat_count_to_f64(band.valid_pixels);
        assert!(
            valid_px > 0.0,
            "{label}: statistics() band {name} must have valid_pixels > 0, got {valid_px}"
        );
        let min = stat_scalar_to_f64(
            band.min
                .unwrap_or_else(|| panic!("{label}: statistics() band {name} missing min")),
        );
        let max = stat_scalar_to_f64(
            band.max
                .unwrap_or_else(|| panic!("{label}: statistics() band {name} missing max")),
        );
        let mean = band
            .mean
            .unwrap_or_else(|| panic!("{label}: statistics() band {name} missing mean"));
        assert!(
            min.is_finite() && mean.is_finite() && max.is_finite(),
            "{label}: statistics() band {name} min/mean/max must be finite: ({min}, {mean}, {max})"
        );
        assert!(
            min <= mean + 1e-6 && mean <= max + 1e-6,
            "{label}: statistics() band {name} must satisfy min <= mean <= max, got ({min}, {mean}, {max})"
        );
    }
}

#[tokio::test]
async fn dataset_reader_conformance_cog_reader() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://conformance/cog.tif",
        make_gradient_wgs84_cog(16, 16, BOUNDS, &[10.0, 50.0, 90.0]),
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://conformance/cog.tif")
        .await
        .unwrap();

    let info = reader.info();
    assert!(info.width > 0 && info.height > 0);
    assert_dataset_reader_conformance(&reader, "CogReader").await;

    // Blanket impl `DatasetReader for Arc<R>`
    let arc_reader = Arc::new(reader);
    assert_dataset_reader_conformance(&arc_reader, "Arc<CogReader>").await;
}

#[tokio::test]
async fn dataset_reader_conformance_multi_cog_reader() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://conformance/b1.tif",
        make_gradient_wgs84_cog(16, 16, BOUNDS, &[10.0]),
    );
    store.insert(
        "mem://conformance/b2.tif",
        make_gradient_wgs84_cog(16, 16, BOUNDS, &[60.0]),
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let cogs = vec![
        ctx.open_cog("mem://conformance/b1.tif").await.unwrap(),
        ctx.open_cog("mem://conformance/b2.tif").await.unwrap(),
    ];
    let reader = MultiCogReader::new(ctx, cogs);

    let info = reader.info();
    assert!(info.width > 0 && info.height > 0);
    assert_dataset_reader_conformance(&reader, "MultiCogReader").await;
}

#[cfg(feature = "stac")]
#[tokio::test]
async fn dataset_reader_conformance_stac_and_multi_epoch_reader() {
    use cogzilla_tiler::{
        AssetSpec, StacMultiEpochOpenOpts, StacMultiEpochReader, StacReader, stac_item_from_json,
    };

    let store = MemoryByteStore::new();
    store.insert(
        "mem://conformance/t1_red.tif",
        make_gradient_wgs84_cog(16, 16, BOUNDS, &[20.0]),
    );
    store.insert(
        "mem://conformance/t1_nir.tif",
        make_gradient_wgs84_cog(16, 16, BOUNDS, &[80.0]),
    );
    store.insert(
        "mem://conformance/t2_red.tif",
        make_gradient_wgs84_cog(16, 16, BOUNDS, &[35.0]),
    );
    store.insert(
        "mem://conformance/t2_nir.tif",
        make_gradient_wgs84_cog(16, 16, BOUNDS, &[95.0]),
    );

    let item1_json = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "epoch-1",
        "bbox": BOUNDS,
        "geometry": null,
        "properties": { "datetime": "2024-06-01T00:00:00Z" },
        "assets": {
            "red": { "href": "mem://conformance/t1_red.tif", "type": "image/tiff; application=geotiff" },
            "nir": { "href": "mem://conformance/t1_nir.tif", "type": "image/tiff; application=geotiff" }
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
            "red": { "href": "mem://conformance/t2_red.tif", "type": "image/tiff; application=geotiff" },
            "nir": { "href": "mem://conformance/t2_nir.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    let item1 = Arc::new(stac_item_from_json(
        &item1_json,
        "mem://conformance/item1.json",
    ));
    let item2 = Arc::new(stac_item_from_json(
        &item2_json,
        "mem://conformance/item2.json",
    ));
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
    let info = stac_reader.info();
    assert!(info.width > 0 && info.height > 0);
    assert_dataset_reader_conformance(&stac_reader, "StacReader").await;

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
    assert_dataset_reader_conformance(&multi_epoch, "StacMultiEpochReader").await;

    // When `expr_raw` is set on `StacMultiEpochReader`, `info().band_count` and `try_info()`
    // report the expression output band count (1), matching `read()`, `point()`, `statistics()`,
    // and `MosaicDiffReader`.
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
    assert_eq!(multi_epoch_expr.info().band_count, 1);
    assert_eq!(multi_epoch_expr.try_info().unwrap().band_count, 1);
    assert_dataset_reader_conformance(&multi_epoch_expr, "StacMultiEpochReader (expr)").await;
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn dataset_reader_conformance_mosaic_and_mosaic_diff_reader() {
    use cogzilla_catalog::{
        InMemoryCatalog, SceneEntry, parse_iso_datetime_bounds_ns, wgs84_bbox_to_3857,
    };
    use cogzilla_kernel::pixel_selection::Selection;
    use cogzilla_tiler::{MosaicDiffReader, MosaicQuery, MosaicReader, MosaicWindowSpec};

    let bbox_3857 = wgs84_bbox_to_3857(BOUNDS);
    let store = MemoryByteStore::new();
    store.insert(
        "mem://conformance/m_jun.tif",
        make_gradient_wgs84_cog(16, 16, BOUNDS, &[15.0]),
    );
    store.insert(
        "mem://conformance/m_sep.tif",
        make_gradient_wgs84_cog(16, 16, BOUNDS, &[45.0]),
    );

    let dt_jun = parse_iso_datetime_bounds_ns("2024-06-15T12:00:00Z").unwrap();
    let dt_sep = parse_iso_datetime_bounds_ns("2024-09-15T12:00:00Z").unwrap();
    let catalog = Arc::new(InMemoryCatalog::new_with_datetimes(vec![
        (
            SceneEntry {
                uri: "mem://conformance/m_jun.tif".into(),
                bbox_3857,
                priority: 10,
            },
            Some(dt_jun),
        ),
        (
            SceneEntry {
                uri: "mem://conformance/m_sep.tif".into(),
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
    assert_dataset_reader_conformance(&mosaic_reader, "MosaicReader").await;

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
    assert_dataset_reader_conformance(&diff_reader, "MosaicDiffReader").await;
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn dataset_reader_conformance_zarr_reader() {
    use cogzilla_tiler::ZarrOpenOpts;

    let store = MemoryByteStore::new();
    let vals: [f32; 16] = std::array::from_fn(|i| 20.0 + (i as f32) * 1.5);
    insert_zarr_v2_fixture(&store, "mem://conformance/climate.zarr", &vals);
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = ctx
        .open_zarr(
            "mem://conformance/climate.zarr",
            Some("var"),
            None,
            &ZarrOpenOpts::default(),
        )
        .await
        .unwrap();

    let info = reader.info();
    assert!(info.width > 0 && info.height > 0);
    assert_dataset_reader_conformance(&reader, "ZarrReader").await;
}

#[cfg(all(feature = "zarr", feature = "stac", feature = "mosaic"))]
#[cfg(feature = "zonal")]
#[tokio::test]
async fn dataset_reader_cross_backend_numerical_agreement() {
    use cogzilla_catalog::{InMemoryCatalog, SceneEntry, wgs84_bbox_to_3857};
    use cogzilla_kernel::pixel_selection::Selection;
    use cogzilla_tiler::{
        MosaicQuery, MosaicReader, StacReader, ZarrOpenOpts, stac_item_from_json,
    };

    const EXPECTED_VAL: f32 = 42.5;
    let store = MemoryByteStore::new();
    store.insert(
        "mem://conformance/const.tif",
        make_constant_wgs84_cog(16, 16, BOUNDS, EXPECTED_VAL),
    );
    insert_zarr_v2_fixture(&store, "mem://conformance/const.zarr", &[EXPECTED_VAL; 16]);
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let cog = CogReader::open(Arc::clone(&ctx), "mem://conformance/const.tif")
        .await
        .unwrap();
    let multi = MultiCogReader::new(
        Arc::clone(&ctx),
        vec![ctx.open_cog("mem://conformance/const.tif").await.unwrap()],
    );
    let zarr = ctx
        .open_zarr(
            "mem://conformance/const.zarr",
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
                "data": { "href": "mem://conformance/const.tif", "type": "image/tiff; application=geotiff" }
            }
        }),
        "mem://conformance/const_item.json",
    ));
    let stac = StacReader::from_item(Arc::clone(&ctx), item, &["data".to_string()], None, None)
        .await
        .unwrap();
    let mosaic = MosaicReader::new(
        ctx,
        Arc::new(InMemoryCatalog::new(vec![SceneEntry {
            uri: "mem://conformance/const.tif".into(),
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

#[cfg(feature = "zarr")]
#[tokio::test]
async fn cog_zarr_wave2_reader_parity() {
    use cogzilla_tiler::{SampleType, ZarrOpenOpts};
    let values = std::array::from_fn(|i| 1.0 + i as f32);
    let store = MemoryByteStore::new();
    store.insert(
        "mem://grid.tif",
        cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 4)
            .bounds(BOUNDS)
            .build_f32_fn(1, |_, x, y| values[(4 * y + x) as usize]),
    );
    insert_zarr_v2_fixture(&store, "mem://grid.zarr", &values);
    let ctx = Arc::new(TilerContext::new(store, 4 << 20));
    let cog = CogReader::open(ctx.clone(), "mem://grid.tif")
        .await
        .unwrap();
    let zarr = ctx
        .open_zarr(
            "mem://grid.zarr",
            Some("var"),
            None,
            &ZarrOpenOpts::default(),
        )
        .await
        .unwrap();

    async fn check(reader: &impl DatasetReader, values: &[f32]) -> Vec<u8> {
        let info = reader.try_info().unwrap();
        assert_eq!((info.width, info.height, info.band_count), (4, 4, 1));
        assert_eq!(info.sample_type, SampleType::Float32);
        assert_eq!(info.bounds_wgs84, BOUNDS);
        assert_eq!(info.crs, Some(CrsModel::WGS84));
        let window = GeoBox::from_bbox(BOUNDS, CrsModel::WGS84, 4, 4).unwrap();
        let samples = reader.read(&window, &ReadOpts::default()).await.unwrap();
        assert_eq!(samples.band_to_f32(0).unwrap(), values);
        let plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (1., 16.),
                colormap: ColormapName::Viridis,
            },
            TilerOutputFormat::Raster(OutputFormat::Png),
        );
        let png = reader.render(&window, &plan).await.unwrap();
        assert_eq!(png.content_type, "image/png");
        let (w, h, rgba) = cogzilla_codec::decode_png_rgba(&png.bytes).unwrap();
        assert_eq!((w, h), (4, 4));
        assert_ne!(rgba[..4], rgba[60..]);
        rgba
    }
    assert_eq!(check(&cog, &values).await, check(&zarr, &values).await);
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn cog_zarr_wave2_metadata_failures() {
    use cogzilla_tiler::ZarrOpenOpts;
    let store = MemoryByteStore::new();
    store.insert(
        "mem://unknown.tif",
        cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 4)
            .bounds(BOUNDS)
            .epsg(65000)
            .build_f32_const(&[1.]),
    );
    for (uri, attrs, latitudes) in [
        (
            "mem://unknown.zarr",
            serde_json::json!({"proj:epsg": 65000}),
            [3.5, 2.5, 1.5, 0.5],
        ),
        ("mem://no-bounds.zarr", serde_json::json!({}), [f64::NAN; 4]),
    ] {
        let fixture = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .consolidated(true)
            .group_attrs(attrs)
            .lat_lon_f64(&latitudes, &[0.5, 1.5, 2.5, 3.5])
            .array_meta(
                "var",
                &[4, 4],
                &[4, 4],
                "<f4",
                &["y", "x"],
                serde_json::Value::Null,
                serde_json::json!({}),
            );
        for (key, bytes) in fixture.build_files() {
            store.insert(format!("{uri}/{key}"), bytes);
        }
    }
    let ctx = Arc::new(TilerContext::new(store, 4 << 20));
    let cog = CogReader::open(ctx.clone(), "mem://unknown.tif")
        .await
        .unwrap();
    assert!(matches!(cog.try_info(), Err(TilerError::Proj(_))));
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(4, 4).build();
    let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
        .georeferenced(false)
        .build();
    let opened = cogzilla_io::OpenedCog::from_index(123, "mem://no-bounds.tif", index);
    let unreferenced = CogReader::from_opened(ctx.clone(), Arc::new(opened));
    assert!(matches!(
        unreferenced.try_info(),
        Err(TilerError::BadRequest(_))
    ));

    // Zarr resolves its native grid during open, before a DatasetReader is available.
    let opts = ZarrOpenOpts::default();
    let unsupported = ctx
        .open_zarr("mem://unknown.zarr", Some("var"), None, &opts)
        .await
        .unwrap_err();
    assert!(
        matches!(
            &unsupported,
            TilerError::BadRequest(message) if message.contains("EPSG:65000")
        ),
        "{unsupported:?}"
    );
    let unavailable = ctx
        .open_zarr("mem://no-bounds.zarr", Some("var"), None, &opts)
        .await
        .unwrap_err();
    assert!(
        matches!(
            &unavailable,
            TilerError::BadRequest(message) if message.contains("non-finite")
        ),
        "{unavailable:?}"
    );
}

/// Synthetic user-defined [`DatasetReader`] verifying [`cogzilla_tiler::Dataset::Custom`].
struct SyntheticCustomReader {
    bounds: [f64; 4],
    value: f32,
}

impl DatasetReader for SyntheticCustomReader {
    fn info(&self) -> cogzilla_tiler::DatasetInfo {
        cogzilla_tiler::DatasetInfo {
            bounds_wgs84: self.bounds,
            minzoom: 0,
            maxzoom: 12,
            width: 32,
            height: 32,
            band_count: 1,
            sample_type: cogzilla_tiler::SampleType::Float32,
            nodata: None,
            band_descriptions: vec!["synthetic".into()],
            crs: Some(CrsModel::WGS84),
            native_affine: None,
        }
    }

    fn try_info(&self) -> Result<cogzilla_tiler::DatasetInfo, TilerError> {
        Ok(self.info())
    }

    async fn read(
        &self,
        geobox: &GeoBox,
        _opts: &ReadOpts,
    ) -> Result<cogzilla_tiler::RasterBuffer, TilerError> {
        let n = (geobox.width as usize) * (geobox.height as usize);
        cogzilla_tiler::RasterBuffer::try_new(
            geobox.clone(),
            cogzilla_tiler::RasterStorage::ContiguousChw {
                bands: 1,
                data: cogzilla_tiler::RasterPlanes::from_f32_planes(&[&vec![self.value; n]]),
            },
            cogzilla_tiler::RasterMask::AllValid,
            vec![cogzilla_tiler::BandMeta {
                name: "synthetic".into(),
                source_sample_type: cogzilla_tiler::SampleType::Float32,
                ..Default::default()
            }],
        )
    }

    async fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<cogzilla_tiler::EncodedOutput, TilerError> {
        cogzilla_tiler::render_via_read(self, geobox, plan).await
    }

    async fn point(
        &self,
        lon: f64,
        lat: f64,
        _opts: &PointOpts,
    ) -> Result<cogzilla_tiler::PointResult, TilerError> {
        let [min_x, min_y, max_x, max_y] = self.bounds;
        if lon < min_x || lon > max_x || lat < min_y || lat > max_y {
            return Err(TilerError::Empty);
        }
        Ok(cogzilla_tiler::PointResult {
            exact_values: vec![],
            coordinates: [lon, lat],
            values: vec![Some(f64::from(self.value))],
            band_names: vec!["synthetic".into()],
        })
    }

    #[cfg(feature = "zonal")]
    async fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> Result<cogzilla_tiler::DatasetStatistics, TilerError> {
        let geobox = GeoBox::from_bbox(self.bounds, CrsModel::WGS84, 8, 8)?;
        let buf = self.read(&geobox, &ReadOpts::default()).await?;
        let plane = buf.band_to_f32(0).unwrap();
        let stats = cogzilla_zonal::compute_f32_band_stats_typed(&plane, "synthetic", &opts.stats);
        let mut bands = std::collections::BTreeMap::new();
        bands.insert("b1".to_string(), stats);
        Ok(cogzilla_tiler::DatasetStatistics { bands })
    }

    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        None
    }
}

struct ScaleBiasAlgorithm;

impl cogzilla_tiler::CustomAlgorithm for ScaleBiasAlgorithm {
    fn name(&self) -> &str {
        "scale_bias"
    }

    fn execute(
        &self,
        input: &cogzilla_tiler::RasterBuffer,
        params: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Result<cogzilla_tiler::RasterBuffer, TilerError> {
        let gain = params
            .and_then(|m| m.get("gain"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(2.0) as f32;
        let bias = params
            .and_then(|m| m.get("bias"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(5.0) as f32;
        let src = input
            .band_as_f32(0)
            .ok_or_else(|| TilerError::BadRequest("missing band 0".into()))?;
        let out: Vec<f32> = src.iter().map(|&v| v * gain + bias).collect();
        cogzilla_tiler::RasterBuffer::try_new(
            input.geobox().clone(),
            cogzilla_tiler::RasterStorage::ContiguousChw {
                bands: 1,
                data: cogzilla_tiler::RasterPlanes::from_f32_planes(&[&out]),
            },
            input.mask().clone(),
            input.band_meta().to_vec(),
        )
    }
}

#[tokio::test]
async fn custom_dataset_reader_conformance_and_hooks() {
    // 1. Dataset::Custom passes the full DatasetReader conformance contract.
    let dataset: cogzilla_tiler::Dataset<MemoryByteStore> =
        cogzilla_tiler::Dataset::custom(SyntheticCustomReader {
            bounds: BOUNDS,
            value: 25.0,
        });
    assert_eq!(dataset.band_count(), 1);
    assert_dataset_reader_conformance(&dataset, "Dataset::Custom").await;

    // 2. CustomAlgorithm + custom RGBA LUT work on both Dataset::Custom and built-in CogReader,
    //    while built-in CogReader keeps its non-Generic fast path when no custom algorithm is set.
    let mut lut = [[0u8; 4]; 256];
    for (i, entry) in lut.iter_mut().enumerate() {
        *entry = [i as u8, 255 - i as u8, 128, 255];
    }
    let geobox = GeoBox::from_bbox(BOUNDS, CrsModel::WGS84, 8, 8).unwrap();

    let mut params = serde_json::Map::new();
    params.insert("gain".into(), serde_json::json!(2.0));
    params.insert("bias".into(), serde_json::json!(10.0));
    let inv = cogzilla_tiler::CustomAlgorithmInvocation::with_params(
        Arc::new(ScaleBiasAlgorithm),
        Some(Arc::new(params)),
    );

    let custom_plan = RenderPlan::single_band(1)
        .with_rescale(0.0, 100.0)
        .with_custom_colormap_lut(&lut)
        .with_custom_algorithm_invocation(inv.clone())
        .with_format(TilerOutputFormat::Raster(OutputFormat::RawF32));
    let out_custom = dataset.render(&geobox, &custom_plan).await.unwrap();
    let sample = f32::from_le_bytes(out_custom.bytes[0..4].try_into().unwrap());
    assert!(
        (sample - 60.0).abs() < 1e-4,
        "expected 25*2+10=60, got {sample}"
    );

    // Verify on built-in CogReader: fast path without custom_algorithm, custom hook with it.
    let store = MemoryByteStore::new();
    let tiff = cogzilla_tiff::fixture::GeoTiffBuilder::new(16, 16)
        .bounds(BOUNDS)
        .build_f32_const(&[25.0]);
    store.insert("mem://fast.tif", tiff);
    let ctx = Arc::new(TilerContext::new(store, 4 << 20));
    let cog = CogReader::open(ctx, "mem://fast.tif").await.unwrap();

    let fast_out = cog
        .render(
            &geobox,
            &RenderPlan::single_band(1).with_rescale(0.0, 100.0).png(),
        )
        .await
        .unwrap();
    assert_ne!(
        fast_out.path,
        cogzilla_tiler::RenderPath::Generic,
        "built-in CogReader must preserve static fast path when custom_algorithm is None"
    );

    let hooked_out = cog.render(&geobox, &custom_plan).await.unwrap();
    let cog_sample = f32::from_le_bytes(hooked_out.bytes[0..4].try_into().unwrap());
    assert!(
        (cog_sample - 60.0).abs() < 1e-4,
        "expected 25*2+10=60 from CogReader + CustomAlgorithm, got {cog_sample}"
    );

    let png_out = cog
        .render(
            &geobox,
            &RenderPlan::single_band(1)
                .with_rescale(0.0, 100.0)
                .with_custom_colormap_lut(&lut)
                .with_custom_algorithm_invocation(inv)
                .with_format(TilerOutputFormat::Raster(OutputFormat::RawRgba)),
        )
        .await
        .unwrap();
    // 60.0 on [0, 100] -> index 153 -> lut[153] = [153, 102, 128, 255]
    assert_eq!(&png_out.bytes[0..4], &[153, 102, 128, 255]);
}
