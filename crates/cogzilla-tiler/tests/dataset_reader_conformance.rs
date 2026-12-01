//! Reusable `DatasetReader` trait conformance test suite (#1021).
//!
//! Runs the same `info()` / `read()` / `render()` / `point()` / `statistics()`
//! contract against `CogReader`, `MultiCogReader`, `StacReader`, `MosaicReader`,
//! and `ZarrReader` over synthetic in-memory fixtures.

#![cfg(feature = "native-io")]

use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, OutputFormat};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_tiler::{
    CogReader, DatasetReader, DatasetStatsOpts, MultiCogReader, PointOpts, ReadOpts, RenderPlan,
    RenderStyle, TilerContext, TilerOutputFormat,
};
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{StatCount, StatScalar};

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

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

/// Synthesize a multi-band `w x h` Float32 GeoTIFF in WGS84 (`EPSG:4326`) with
/// smooth finite gradient values so `min <= mean <= max` is non-trivial.
fn make_gradient_wgs84_cog(
    w: u32,
    h: u32,
    bounds: [f64; 4],
    band_offsets: &[f32],
) -> Vec<u8> {
    let pixels = (w * h) as usize;
    let mut raw = Vec::with_capacity(band_offsets.len() * pixels * 4);
    for &base in band_offsets {
        for y in 0..h {
            for x in 0..w {
                let v = base + (x as f32) * 1.5 + (y as f32) * 2.0 + 1.0;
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
        cogzilla_tiff::geotiff::GeoTiffGridSpec {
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

/// Shared `DatasetReader` conformance contract (#1021).
///
/// Verifies `info()`, `read()`, `render()`, `point()` (in-bounds and out-of-bounds),
/// and `statistics()` against any `DatasetReader` implementation.
async fn assert_dataset_reader_conformance<R: DatasetReader>(
    reader: &R,
    valid_lon: f64,
    valid_lat: f64,
    oob_lon: f64,
    oob_lat: f64,
) {
    // 1. info(): finite ordered bounds, non-empty bands, consistent native grid dimensions
    let info = reader.info();
    let [min_lon, min_lat, max_lon, max_lat] = info.bounds_wgs84;
    assert!(
        info.bounds_wgs84.iter().all(|v| v.is_finite()),
        "info().bounds_wgs84 must be finite: {:?}",
        info.bounds_wgs84
    );
    assert!(
        min_lon < max_lon && min_lat < max_lat,
        "info().bounds_wgs84 must be ordered (min < max): {:?}",
        info.bounds_wgs84
    );
    assert!(
        info.band_count > 0,
        "info().band_count must be > 0, got {}",
        info.band_count
    );
    assert!(
        (info.width > 0 && info.height > 0) || (info.width == 0 && info.height == 0),
        "info() width/height must both be positive (gridded) or both 0 (virtual mosaic), got {}x{}",
        info.width,
        info.height
    );

    // 2. read(): small window returns finite pixel data matching band count & dimensions
    let win_w = 8usize;
    let win_h = 8usize;
    let geobox = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::Geographic, win_w as u32, win_h as u32)
        .expect("valid GeoBox from info().bounds_wgs84");
    let buf = reader
        .read(&geobox, &ReadOpts::default())
        .await
        .expect("DatasetReader::read should succeed");
    assert_eq!(buf.width(), win_w, "read() width must match requested GeoBox");
    assert_eq!(buf.height(), win_h, "read() height must match requested GeoBox");
    assert_eq!(
        buf.bands(),
        usize::from(info.band_count),
        "read() band count must match info().band_count"
    );
    for b in 0..buf.bands() {
        let plane = buf
            .band_to_f32(b)
            .unwrap_or_else(|| panic!("missing band plane {b}"));
        assert_eq!(plane.len(), win_w * win_h);
        assert!(
            plane.iter().all(|v| v.is_finite()),
            "read() band {b} should contain finite values over full fixture bounds"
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
        .expect("DatasetReader::render should succeed");
    assert_eq!(rendered.content_type, "image/png");
    assert!(
        rendered.bytes.starts_with(PNG_MAGIC),
        "rendered PNG must start with PNG magic bytes"
    );

    // 4. point(): in-bounds returns finite values matching band count; OOB returns None or Err
    let pt = reader
        .point(valid_lon, valid_lat, &PointOpts::default())
        .await
        .expect("DatasetReader::point at valid coordinates should succeed");
    assert_eq!(
        pt.values.len(),
        usize::from(info.band_count),
        "point() values length must match info().band_count"
    );
    assert_eq!(
        pt.band_names.len(),
        pt.values.len(),
        "point() band_names must align with values"
    );
    for (idx, val) in pt.values.iter().enumerate() {
        let v = val.unwrap_or_else(|| {
            panic!("point({valid_lon}, {valid_lat}) band {idx} returned None on valid fixture")
        });
        assert!(
            v.is_finite(),
            "point({valid_lon}, {valid_lat}) band {idx} must be finite, got {v}"
        );
    }

    if let Ok(oob_pt) = reader.point(oob_lon, oob_lat, &PointOpts::default()).await {
        assert!(
            oob_pt.values.iter().all(Option::is_none),
            "out-of-bounds point({oob_lon}, {oob_lat}) must return None values when Ok, got {:?}",
            oob_pt.values
        );
    }

    // 5. statistics(): valid DatasetStatistics with valid_pixels > 0 and min <= mean <= max
    let stats = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .expect("DatasetReader::statistics should succeed");
    assert_eq!(
        stats.bands.len(),
        usize::from(info.band_count),
        "statistics() band count must match info().band_count"
    );
    for (name, band) in &stats.bands {
        let valid_px = stat_count_to_f64(band.valid_pixels);
        assert!(
            valid_px > 0.0,
            "statistics() band {name} must have valid_pixels > 0, got {valid_px}"
        );
        let min = stat_scalar_to_f64(
            band.min
                .unwrap_or_else(|| panic!("statistics() band {name} missing min")),
        );
        let max = stat_scalar_to_f64(
            band.max
                .unwrap_or_else(|| panic!("statistics() band {name} missing max")),
        );
        let mean = band
            .mean
            .unwrap_or_else(|| panic!("statistics() band {name} missing mean"));
        assert!(
            min.is_finite() && mean.is_finite() && max.is_finite(),
            "statistics() band {name} min/mean/max must be finite: ({min}, {mean}, {max})"
        );
        assert!(
            min <= mean + 1e-6 && mean <= max + 1e-6,
            "statistics() band {name} must satisfy min <= mean <= max, got ({min}, {mean}, {max})"
        );
    }
}

#[tokio::test]
async fn dataset_reader_conformance_cog_reader() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert(
        "mem://conformance/cog.tif",
        make_gradient_wgs84_cog(16, 16, bounds, &[10.0, 50.0, 90.0]),
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://conformance/cog.tif")
        .await
        .unwrap();

    let info = reader.info();
    assert!(info.width > 0 && info.height > 0);
    assert_dataset_reader_conformance(&reader, -9.5, 40.5, 50.0, -20.0).await;
}

#[tokio::test]
async fn dataset_reader_conformance_multi_cog_reader() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert(
        "mem://conformance/b1.tif",
        make_gradient_wgs84_cog(16, 16, bounds, &[10.0]),
    );
    store.insert(
        "mem://conformance/b2.tif",
        make_gradient_wgs84_cog(16, 16, bounds, &[60.0]),
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let cogs = vec![
        ctx.open_cog("mem://conformance/b1.tif").await.unwrap(),
        ctx.open_cog("mem://conformance/b2.tif").await.unwrap(),
    ];
    let reader = MultiCogReader::new(ctx, cogs);

    let info = reader.info();
    assert!(info.width > 0 && info.height > 0);
    assert_dataset_reader_conformance(&reader, -9.5, 40.5, 50.0, -20.0).await;
}

#[cfg(feature = "stac")]
#[tokio::test]
async fn dataset_reader_conformance_stac_reader() {
    use cogzilla_tiler::{StacReader, stac_item_from_json};

    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert(
        "mem://conformance/red.tif",
        make_gradient_wgs84_cog(16, 16, bounds, &[20.0]),
    );
    store.insert(
        "mem://conformance/nir.tif",
        make_gradient_wgs84_cog(16, 16, bounds, &[80.0]),
    );
    let item_json = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "conformance-item",
        "bbox": bounds,
        "geometry": null,
        "properties": { "datetime": "2024-06-01T00:00:00Z" },
        "assets": {
            "red": { "href": "mem://conformance/red.tif", "type": "image/tiff; application=geotiff" },
            "nir": { "href": "mem://conformance/nir.tif", "type": "image/tiff; application=geotiff" }
        }
    });
    let item = Arc::new(stac_item_from_json(&item_json, "mem://conformance/item.json"));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = StacReader::from_item(
        ctx,
        item,
        &["red".to_string(), "nir".to_string()],
        None,
        None,
    )
    .await
    .unwrap();

    let info = reader.info();
    assert!(info.width > 0 && info.height > 0);
    assert_dataset_reader_conformance(&reader, -9.5, 40.5, 50.0, -20.0).await;
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn dataset_reader_conformance_mosaic_reader() {
    use cogzilla_catalog::{InMemoryCatalog, SceneEntry, wgs84_bbox_to_3857};
    use cogzilla_kernel::pixel_selection::Selection;
    use cogzilla_tiler::{MosaicQuery, MosaicReader};

    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    let store = MemoryByteStore::new();
    store.insert(
        "mem://conformance/m1.tif",
        make_gradient_wgs84_cog(16, 16, bounds, &[15.0]),
    );
    store.insert(
        "mem://conformance/m2.tif",
        make_gradient_wgs84_cog(16, 16, bounds, &[45.0]),
    );
    let catalog = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://conformance/m1.tif".into(),
            bbox_3857,
            priority: 20,
        },
        SceneEntry {
            uri: "mem://conformance/m2.tif".into(),
            bbox_3857,
            priority: 10,
        },
    ]));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = MosaicReader::new(
        ctx,
        catalog,
        MosaicQuery {
            pixel_selection: Selection::First,
            ..MosaicQuery::default()
        },
    );

    assert_dataset_reader_conformance(&reader, -9.5, 40.5, 50.0, -20.0).await;
}

#[cfg(feature = "zarr")]
#[tokio::test]
async fn dataset_reader_conformance_zarr_reader() {
    use cogzilla_tiler::ZarrOpenOpts;

    let store = MemoryByteStore::new();
    let prefix = "mem://conformance/climate.zarr";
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
            "temp/.zarray": arr,
            "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["lat", "lon"] },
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
    let data: Vec<u8> = (0..16)
        .flat_map(|i| (20.0f32 + i as f32 * 1.5).to_le_bytes())
        .collect();
    store.insert(format!("{prefix}/temp/0.0"), data);
    let lats: Vec<u8> = [41.0f64, 40.7, 40.3, 40.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    store.insert(format!("{prefix}/lat/0"), lats);
    let lons: Vec<u8> = [-10.0f64, -9.7, -9.3, -9.0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    store.insert(format!("{prefix}/lon/0"), lons);

    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = ctx
        .open_zarr(prefix, Some("temp"), None, &ZarrOpenOpts::default())
        .await
        .unwrap();

    let info = reader.info();
    assert!(info.width > 0 && info.height > 0);
    assert_dataset_reader_conformance(&reader, -9.5, 40.5, 50.0, -20.0).await;
}
