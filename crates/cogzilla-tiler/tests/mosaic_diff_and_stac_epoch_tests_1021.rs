//! Dedicated tiler-level tests for [`MosaicDiffReader`] and [`StacMultiEpochReader`]
//! (`Part of #1021`).
//!
//! Exercises both readers directly over in-memory [`MemoryByteStore`] fixtures generated with
//! `cogzilla_tiff::geotiff::write_geotiff`:
//! - Difference & spectral change-detection expressions (`b2 - b1`, multi-output `;`, NDVI diff)
//! - Nodata propagation across epochs/mosaics (`Intersection` masking vs `where(...)` `Union`)
//! - Full [`DatasetReader`] surface: `info()`, `try_info()`, `read()`, `render()`, `point()`,
//!   and `statistics()`
//! - Error handling on invalid expressions, out-of-range epoch indices, and empty epochs/catalogs

#![cfg(all(feature = "stac", feature = "mosaic"))]

mod common;

use std::sync::Arc;

use cogzilla_catalog::{InMemoryCatalog, parse_iso_datetime_bounds_ns, wgs84_bbox_to_3857};
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_kernel::{ColormapName, OutputFormat};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample};
use cogzilla_tiler::{
    AssetSpec, DatasetReader, EpochFootprintMode, MosaicDiffReader, MosaicQuery, MosaicWindowSpec,
    PointOpts, ReadOpts, RenderPlan, StacMultiEpochOpenOpts, StacMultiEpochReader, TilerContext,
    TilerOutputFormat, stac_item_from_json,
};
#[cfg(feature = "zonal")]
use cogzilla_tiler::{DatasetStatistics, DatasetStatsOpts, RasterBuffer};
use cogzilla_tms::GeoBox;
use common::{band_style, scene_entry};

#[cfg(feature = "zonal")]
use common::stat_count_to_f64;

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const BOUNDS: [f64; 4] = [-10.0, 40.0, -9.0, 41.0];
const LEFT_LON: f64 = -9.75;
const RIGHT_LON: f64 = -9.25;
const CENTER_LON: f64 = -9.5;
const CENTER_LAT: f64 = 40.5;
const OOB_LON: f64 = 50.0;
const OOB_LAT: f64 = -20.0;
const NODATA_VAL: f32 = -9999.0;

fn make_cog_f32_planes(
    w: u32,
    h: u32,
    bounds: [f64; 4],
    planes: &[&[f32]],
    nodata: Option<&str>,
) -> Vec<u8> {
    let pixels = (w * h) as usize;
    for plane in planes {
        assert_eq!(plane.len(), pixels);
    }
    GeoTiffBuilder::new(w, h)
        .bounds(bounds)
        .nodata(nodata.and_then(|s| s.parse().ok()))
        .build_raw(
            planes.len() as u16,
            GeoTiffSample::F32,
            GeoTiffLayout::Chunky,
            |out| {
                for i in 0..pixels {
                    for plane in planes {
                        out.extend_from_slice(&plane[i].to_le_bytes());
                    }
                }
            },
        )
}

fn make_const_cog(
    w: u32,
    h: u32,
    bounds: [f64; 4],
    band_vals: &[f32],
    nodata: Option<&str>,
) -> Vec<u8> {
    let pixels = (w * h) as usize;
    let owned: Vec<Vec<f32>> = band_vals.iter().map(|&v| vec![v; pixels]).collect();
    let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
    make_cog_f32_planes(w, h, bounds, &refs, nodata)
}

fn make_left_nodata_plane(w: u32, h: u32, right_val: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity((w * h) as usize);
    for _y in 0..h {
        for x in 0..w {
            if x < w / 2 {
                out.push(NODATA_VAL);
            } else {
                out.push(right_val);
            }
        }
    }
    out
}

fn make_stac_item(
    id: &str,
    bounds: [f64; 4],
    datetime: &str,
    assets: &[(&str, &str)],
) -> Arc<cogzilla_tiler::StacItem> {
    let mut asset_map = serde_json::Map::new();
    for &(name, href) in assets {
        asset_map.insert(
            name.to_string(),
            serde_json::json!({
                "href": href,
                "type": "image/tiff; application=geotiff"
            }),
        );
    }
    let json = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": id,
        "bbox": bounds,
        "geometry": null,
        "properties": { "datetime": datetime },
        "assets": asset_map
    });
    Arc::new(stac_item_from_json(&json, &format!("mem://1021/{id}.json")))
}

#[cfg(feature = "zonal")]
fn geobox() -> GeoBox {
    GeoBox::from_bbox(BOUNDS, CrsModel::WGS84, 8, 8).unwrap()
}

/// Values of `reader` at `(lon, CENTER_LAT)`.
#[cfg(feature = "zonal")]
async fn point_values(reader: &impl DatasetReader, lon: f64) -> Vec<Option<f64>> {
    let pt = reader.point(lon, CENTER_LAT, &PointOpts::default()).await;
    pt.unwrap().values
}

/// Red falls from 20 to 10: read, render, point and statistics all give -10.
#[cfg(feature = "zonal")]
async fn assert_red_diff(diff: &impl DatasetReader) {
    let buf = diff.read(&geobox(), &ReadOpts::default()).await.unwrap();
    assert_eq!(buf.bands(), 1);
    let plane = buf.band_to_f32(0).unwrap();
    assert!(plane.iter().all(|&v| (v - (-10.0)).abs() < 1e-4));

    let png = diff
        .render(
            &geobox(),
            &RenderPlan::new(
                band_style(1, (-50.0, 50.0), ColormapName::Viridis),
                TilerOutputFormat::Raster(OutputFormat::Png),
            ),
        )
        .await
        .unwrap();
    assert_eq!(png.content_type, "image/png");
    assert!(png.bytes.starts_with(PNG_MAGIC));

    let values = point_values(diff, CENTER_LON).await;
    assert_eq!(values.len(), 1);
    assert!((values[0].unwrap() - (-10.0)).abs() < 1e-4);
    if let Ok(oob) = diff.point(OOB_LON, OOB_LAT, &PointOpts::default()).await {
        assert!(oob.values.iter().all(Option::is_none));
    }

    let stats = diff.statistics(&DatasetStatsOpts::default()).await.unwrap();
    assert_eq!(stats.bands.len(), 1);
    let bstat = stats.bands.values().next().unwrap();
    assert!((bstat.mean.unwrap() - (-10.0)).abs() < 1e-4);
}

/// Two outputs: red falls by 10 and nir rises by 30.
#[cfg(feature = "zonal")]
async fn assert_red_and_nir_diff(diff: &impl DatasetReader) {
    let buf = diff.read(&geobox(), &ReadOpts::default()).await.unwrap();
    assert_eq!(buf.bands(), 2);
    assert!((buf.band_to_f32(0).unwrap()[0] - (-10.0)).abs() < 1e-4);
    assert!((buf.band_to_f32(1).unwrap()[0] - 30.0).abs() < 1e-4);

    let values = point_values(diff, CENTER_LON).await;
    assert_eq!(values.len(), 2);
    assert!((values[0].unwrap() - (-10.0)).abs() < 1e-4);
    assert!((values[1].unwrap() - 30.0).abs() < 1e-4);

    let stats = diff.statistics(&DatasetStatsOpts::default()).await.unwrap();
    assert_eq!(stats.bands.len(), 2);
}

/// dNDVI = NDVI(t2) - NDVI(t1) = 0.8 - 0.5 = 0.3.
#[cfg(feature = "zonal")]
async fn assert_ndvi_diff(diff: &impl DatasetReader) {
    let buf = diff.read(&geobox(), &ReadOpts::default()).await.unwrap();
    assert_eq!(buf.bands(), 1);
    let plane = buf.band_to_f32(0).unwrap();
    assert!(plane.iter().all(|&v| (v - 0.3).abs() < 1e-4));

    let values = point_values(diff, CENTER_LON).await;
    assert!((values[0].unwrap() - 0.3).abs() < 1e-4);

    let stats = diff.statistics(&DatasetStatsOpts::default()).await.unwrap();
    let bstat = stats.bands.values().next().unwrap();
    assert!((bstat.mean.unwrap() - 0.3).abs() < 1e-4);
}

/// The left half is nodata and the right half is `right`, in the read, points and statistics,
/// which are returned for further checks.
#[cfg(feature = "zonal")]
async fn assert_left_half_nodata(
    diff: &impl DatasetReader,
    right: f32,
) -> (RasterBuffer, DatasetStatistics) {
    let buf = diff.read(&geobox(), &ReadOpts::default()).await.unwrap();
    let plane = buf.band_to_f32(0).unwrap();
    let alpha = buf.mask().to_alpha_vec(buf.pixels());
    for y in 0..8 {
        for x in 0..8 {
            let idx = y * 8 + x;
            if x < 4 {
                assert_eq!(alpha[idx], 0, "left half pixel ({x},{y}) must be masked");
            } else {
                assert_eq!(alpha[idx], 255, "right half pixel ({x},{y}) must be valid");
                assert!(
                    (plane[idx] - right).abs() < 1e-4,
                    "right half pixel ({x},{y}) expected {right}, got {}",
                    plane[idx]
                );
            }
        }
    }
    drop(plane);

    assert_eq!(point_values(diff, LEFT_LON).await[0], None);
    let right_pt = point_values(diff, RIGHT_LON).await[0].unwrap();
    assert!((right_pt - f64::from(right)).abs() < 1e-4);

    let stats = diff.statistics(&DatasetStatsOpts::default()).await.unwrap();
    let bstat = stats.bands.values().next().unwrap();
    let valid_px = stat_count_to_f64(bstat.valid_pixels);
    let masked_px = stat_count_to_f64(bstat.masked_pixels);
    assert!(valid_px > 0.0 && masked_px > 0.0);
    assert!((bstat.mean.unwrap() - f64::from(right)).abs() < 1e-4);
    (buf, stats)
}

/// Every pixel is valid: `left` where the first epoch is nodata, `right` elsewhere.
#[cfg(feature = "zonal")]
async fn assert_union_halves(reader: &impl DatasetReader, left: f32, right: f32) {
    let buf = reader.read(&geobox(), &ReadOpts::default()).await.unwrap();
    let plane = buf.band_to_f32(0).unwrap();
    let alpha = buf.mask().to_alpha_vec(buf.pixels());
    for y in 0..8 {
        for x in 0..8 {
            let idx = y * 8 + x;
            assert_eq!(alpha[idx], 255);
            let expected = if x < 4 { left } else { right };
            assert!(
                (plane[idx] - expected).abs() < 1e-4,
                "union pixel ({x},{y}) expected {expected}, got {}",
                plane[idx]
            );
        }
    }
}

/// A June scene and a September scene over `BOUNDS`, with one window for each.
#[cfg(feature = "zonal")]
fn two_window_catalog(
    june: &str,
    september: &str,
) -> (Arc<InMemoryCatalog>, Vec<MosaicWindowSpec>) {
    let bbox_3857 = wgs84_bbox_to_3857(BOUNDS);
    let at = |iso| Some(parse_iso_datetime_bounds_ns(iso).unwrap());
    let catalog = InMemoryCatalog::new_with_datetimes(vec![
        (scene_entry(june, bbox_3857, 10), at("2024-06-15T12:00:00Z")),
        (
            scene_entry(september, bbox_3857, 20),
            at("2024-09-15T12:00:00Z"),
        ),
    ]);
    let windows = vec![
        MosaicWindowSpec::new(
            "2024-06-01T00:00:00Z/2024-06-30T23:59:59Z",
            Selection::First,
        ),
        MosaicWindowSpec::new(
            "2024-09-01T00:00:00Z/2024-09-30T23:59:59Z",
            Selection::First,
        ),
    ];
    (Arc::new(catalog), windows)
}

#[cfg(feature = "zonal")]
async fn open_epochs(
    ctx: &Arc<TilerContext<MemoryByteStore>>,
    items: &[Arc<cogzilla_tiler::StacItem>],
    asset_specs: &[AssetSpec],
    expr_raw: Option<&str>,
) -> StacMultiEpochReader<MemoryByteStore> {
    StacMultiEpochReader::from_items(
        Arc::clone(ctx),
        items.to_vec(),
        &StacMultiEpochOpenOpts {
            asset_specs,
            asset_bidx_by_name: &[],
            expr_raw,
            top_bidx: &[],
            nodata: None,
            asset_as_band: false,
        },
    )
    .await
    .unwrap()
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn mosaic_diff_change_detection_diff_and_ndvi_diff() {
    let store = MemoryByteStore::new();
    // Band 1 = red, Band 2 = nir:
    //   t1: red=20, nir=60 -> NDVI = (60-20)/(60+20) = 0.5
    //   t2: red=10, nir=90 -> NDVI = (90-10)/(90+10) = 0.8
    store.insert(
        "mem://1021/md/t1.tif",
        make_const_cog(16, 16, BOUNDS, &[20.0, 60.0], None),
    );
    store.insert(
        "mem://1021/md/t2.tif",
        make_const_cog(16, 16, BOUNDS, &[10.0, 90.0], None),
    );

    let (catalog, windows) = two_window_catalog("mem://1021/md/t1.tif", "mem://1021/md/t2.tif");
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let open = |expr| {
        MosaicDiffReader::new(
            Arc::clone(&ctx),
            Arc::clone(&catalog),
            MosaicQuery::default(),
            windows.clone(),
            expr,
        )
        .unwrap()
    };

    // 1. Single-output difference expression: t2_b1 - t1_b1 = 10 - 20 = -10.0
    let diff = open("t2_b1 - t1_b1").with_bounds_wgs84(BOUNDS);
    assert_eq!(diff.footprint_mode(), EpochFootprintMode::Intersection);
    assert_eq!(diff.info().band_count, 1);
    assert_eq!(diff.info().bounds_wgs84, BOUNDS);
    assert_eq!(diff.try_info().unwrap().band_count, 1);
    assert_eq!(diff.try_info().unwrap().bounds_wgs84, BOUNDS);
    assert_red_diff(&diff).await;

    // 2. Multi-output difference expression: two semicolon-separated bands (-10.0, +30.0)
    let multi_diff = open("t2_b1 - t1_b1; t2_b2 - t1_b2");
    assert_eq!(multi_diff.info().band_count, 2);
    assert_eq!(multi_diff.try_info().unwrap().band_count, 2);
    assert_red_and_nir_diff(&multi_diff).await;

    // 3. NDVI diff
    let ndvi_diff =
        open("((t2_b2 - t2_b1) / (t2_b2 + t2_b1)) - ((t1_b2 - t1_b1) / (t1_b2 + t1_b1))");
    assert_eq!(ndvi_diff.info().band_count, 1);
    assert_ndvi_diff(&ndvi_diff).await;
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn mosaic_diff_nodata_propagation_and_union_where() {
    let store = MemoryByteStore::new();
    let t1_plane = make_left_nodata_plane(16, 16, 10.0);
    store.insert(
        "mem://1021/md_nd/t1.tif",
        make_cog_f32_planes(16, 16, BOUNDS, &[&t1_plane], Some("-9999")),
    );
    store.insert(
        "mem://1021/md_nd/t2.tif",
        make_const_cog(16, 16, BOUNDS, &[30.0], Some("-9999")),
    );

    let (catalog, windows) =
        two_window_catalog("mem://1021/md_nd/t1.tif", "mem://1021/md_nd/t2.tif");
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let open = |expr| {
        MosaicDiffReader::new(
            Arc::clone(&ctx),
            Arc::clone(&catalog),
            MosaicQuery::default(),
            windows.clone(),
            expr,
        )
        .unwrap()
    };

    // 1. Intersection diff propagates nodata from t1's left half.
    let diff = open("t2_b1 - t1_b1");
    assert_eq!(diff.footprint_mode(), EpochFootprintMode::Intersection);
    let (buf, stats) = assert_left_half_nodata(&diff, 20.0).await;
    let plane = buf.band_to_f32(0).unwrap();
    for row in plane.chunks_exact(8) {
        let left_is_nan = row[..4].iter().all(|v| !v.is_finite());
        assert!(left_is_nan, "left half pixel must be NaN");
    }
    let bstat = stats.bands.values().next().unwrap();
    assert!((bstat.min.unwrap().as_f64() - 20.0).abs() < 1e-4);
    assert!((bstat.max.unwrap().as_f64() - 20.0).abs() < 1e-4);

    // 2. `where(...)` switches to Union mode and falls back to t2 when t1 is NaN.
    let union_diff = open("where(isfinite(t1_b1), t2_b1 - t1_b1, t2_b1)");
    assert_eq!(union_diff.footprint_mode(), EpochFootprintMode::Union);
    assert_union_halves(&union_diff, 30.0, 20.0).await;
}

#[tokio::test]
async fn mosaic_diff_error_handling_invalid_expr_windows_and_empty_catalog() {
    let store = MemoryByteStore::new();
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let empty_catalog = Arc::new(InMemoryCatalog::new(vec![]));
    let w1 = MosaicWindowSpec::new(
        "2024-06-01T00:00:00Z/2024-06-30T23:59:59Z",
        Selection::First,
    );
    let w2 = MosaicWindowSpec::new(
        "2024-09-01T00:00:00Z/2024-09-30T23:59:59Z",
        Selection::First,
    );

    // Too few windows (0 and 1)
    assert!(
        MosaicDiffReader::new(
            Arc::clone(&ctx),
            Arc::clone(&empty_catalog),
            MosaicQuery::default(),
            vec![],
            "t2_b1 - t1_b1",
        )
        .is_err()
    );
    assert!(
        MosaicDiffReader::new(
            Arc::clone(&ctx),
            Arc::clone(&empty_catalog),
            MosaicQuery::default(),
            vec![w1.clone()],
            "t2_b1 - t1_b1",
        )
        .is_err()
    );

    // Too many windows (5 > MAX_STAC_EPOCHS=4)
    assert!(
        MosaicDiffReader::new(
            Arc::clone(&ctx),
            Arc::clone(&empty_catalog),
            MosaicQuery::default(),
            vec![w1.clone(), w2.clone(), w1.clone(), w2.clone(), w1.clone()],
            "t2_b1 - t1_b1",
        )
        .is_err()
    );

    // Invalid expression syntax, unqualified band identifier, and out-of-range epoch index
    for bad_expr in ["t2_b1 + * t1_b1", "b2 - b1", "t3_b1 - t1_b1"] {
        assert!(
            MosaicDiffReader::new(
                Arc::clone(&ctx),
                Arc::clone(&empty_catalog),
                MosaicQuery::default(),
                vec![w1.clone(), w2.clone()],
                bad_expr,
            )
            .is_err(),
            "expected error for invalid expression `{bad_expr}`"
        );
    }

    // Empty catalog: `try_info()` must report missing bounds, while `info()` returns fallback bounds.
    let empty_diff = MosaicDiffReader::new(
        ctx,
        empty_catalog,
        MosaicQuery::default(),
        vec![w1, w2],
        "t2_b1 - t1_b1",
    )
    .unwrap();
    assert!(empty_diff.try_info().is_err());
    assert_eq!(empty_diff.info().band_count, 1);

    let geobox = GeoBox::from_bbox(BOUNDS, CrsModel::WGS84, 8, 8).unwrap();
    if let Ok(buf) = empty_diff.read(&geobox, &ReadOpts::default()).await {
        let alpha = buf.mask().to_alpha_vec(buf.pixels());
        assert!(
            alpha.iter().all(|&a| a == 0),
            "empty catalog read must be fully masked when Ok"
        );
    }
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn stac_multi_epoch_diff_ndvi_and_multi_output_expr() {
    let store = MemoryByteStore::new();
    // t1: red=20, nir=60 (NDVI = 0.5)
    // t2: red=10, nir=90 (NDVI = 0.8)
    store.insert(
        "mem://1021/se/t1_red.tif",
        make_const_cog(16, 16, BOUNDS, &[20.0], None),
    );
    store.insert(
        "mem://1021/se/t1_nir.tif",
        make_const_cog(16, 16, BOUNDS, &[60.0], None),
    );
    store.insert(
        "mem://1021/se/t2_red.tif",
        make_const_cog(16, 16, BOUNDS, &[10.0], None),
    );
    store.insert(
        "mem://1021/se/t2_nir.tif",
        make_const_cog(16, 16, BOUNDS, &[90.0], None),
    );

    let june = make_stac_item(
        "se-epoch-1",
        BOUNDS,
        "2024-06-01T00:00:00Z",
        &[
            ("red", "mem://1021/se/t1_red.tif"),
            ("nir", "mem://1021/se/t1_nir.tif"),
        ],
    );
    let september = make_stac_item(
        "se-epoch-2",
        BOUNDS,
        "2024-09-01T00:00:00Z",
        &[
            ("red", "mem://1021/se/t2_red.tif"),
            ("nir", "mem://1021/se/t2_nir.tif"),
        ],
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let items = [june, september];
    let red = [AssetSpec::named("red")];
    let red_nir = [AssetSpec::named("red"), AssetSpec::named("nir")];

    // 1. Single-band diff expression (`t2_red - t1_red` = -10.0)
    let diff = open_epochs(&ctx, &items, &red, Some("t2_red - t1_red")).await;
    assert_eq!(diff.footprint_mode(), EpochFootprintMode::Intersection);
    assert_eq!(diff.info().band_count, 1);
    assert_eq!(diff.info().sample_type, SampleType::Float32);
    assert_eq!(diff.info().band_descriptions, vec!["b1"]);
    assert_eq!(diff.try_info().unwrap().band_count, 1);
    assert_red_diff(&diff).await;

    // 2. NDVI diff expression
    let ndvi = "((t2_nir - t2_red) / (t2_nir + t2_red)) - ((t1_nir - t1_red) / (t1_nir + t1_red))";
    let ndvi_diff = open_epochs(&ctx, &items, &red_nir, Some(ndvi)).await;
    assert_eq!(ndvi_diff.info().band_count, 1);
    assert_eq!(ndvi_diff.try_info().unwrap().band_count, 1);
    assert_ndvi_diff(&ndvi_diff).await;

    // 3. Multi-output expression (2 bands: -10.0, +30.0)
    let multi = "t2_red - t1_red; t2_nir - t1_nir";
    let multi_expr = open_epochs(&ctx, &items, &red_nir, Some(multi)).await;
    assert_eq!(multi_expr.info().band_count, 2);
    assert_eq!(multi_expr.info().band_descriptions, vec!["b1", "b2"]);
    assert_eq!(multi_expr.try_info().unwrap().band_count, 2);
    assert_red_and_nir_diff(&multi_expr).await;

    // 4. Without `expr_raw`, `info().band_count` reflects all stacked epoch asset slots (2).
    let stacked = open_epochs(&ctx, &items, &red, None).await;
    assert_eq!(stacked.info().band_count, 2);
    assert_eq!(stacked.try_info().unwrap().band_count, 2);
    let sbuf = stacked.read(&geobox(), &ReadOpts::default()).await.unwrap();
    assert_eq!(sbuf.bands(), 2);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn stac_multi_epoch_nodata_propagation_and_union_where() {
    let store = MemoryByteStore::new();
    let t1_plane = make_left_nodata_plane(16, 16, 25.0);
    store.insert(
        "mem://1021/se_nd/t1_red.tif",
        make_cog_f32_planes(16, 16, BOUNDS, &[&t1_plane], Some("-9999")),
    );
    store.insert(
        "mem://1021/se_nd/t2_red.tif",
        make_const_cog(16, 16, BOUNDS, &[75.0], Some("-9999")),
    );

    let june = make_stac_item(
        "se-nd-1",
        BOUNDS,
        "2024-06-01T00:00:00Z",
        &[("red", "mem://1021/se_nd/t1_red.tif")],
    );
    let september = make_stac_item(
        "se-nd-2",
        BOUNDS,
        "2024-09-01T00:00:00Z",
        &[("red", "mem://1021/se_nd/t2_red.tif")],
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let items = [june, september];
    let red = [AssetSpec::named("red")];

    // 1. Intersection diff propagates nodata from epoch 1's left half.
    let diff = open_epochs(&ctx, &items, &red, Some("t2_red - t1_red")).await;
    assert_eq!(diff.footprint_mode(), EpochFootprintMode::Intersection);
    assert_left_half_nodata(&diff, 50.0).await;

    // 2. `where(...)` expression enables Union mode and recovers t2 where t1 is NaN.
    let union = "where(isfinite(t1_red), t2_red - t1_red, t2_red)";
    let union_reader = open_epochs(&ctx, &items, &red, Some(union)).await;
    assert_eq!(union_reader.footprint_mode(), EpochFootprintMode::Union);
    assert_union_halves(&union_reader, 75.0, 50.0).await;
    let left = point_values(&union_reader, LEFT_LON).await[0].unwrap();
    assert!((left - 75.0).abs() < 1e-4);
    let right = point_values(&union_reader, RIGHT_LON).await[0].unwrap();
    assert!((right - 50.0).abs() < 1e-4);
}

#[tokio::test]
async fn stac_multi_epoch_error_handling_invalid_expr_and_epochs() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://1021/se_err/red.tif",
        make_const_cog(16, 16, BOUNDS, &[10.0], None),
    );
    let item1 = make_stac_item(
        "err-1",
        BOUNDS,
        "2024-06-01T00:00:00Z",
        &[("red", "mem://1021/se_err/red.tif")],
    );
    let item2 = make_stac_item(
        "err-2",
        BOUNDS,
        "2024-09-01T00:00:00Z",
        &[("red", "mem://1021/se_err/red.tif")],
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let specs = [AssetSpec::named("red")];
    let base_opts = StacMultiEpochOpenOpts {
        asset_specs: &specs,
        asset_bidx_by_name: &[],
        expr_raw: Some("t2_red - t1_red"),
        top_bidx: &[],
        nodata: None,
        asset_as_band: false,
    };

    // Empty epoch list via `open` and `from_items`
    assert!(
        StacMultiEpochReader::open(Arc::clone(&ctx), &[], &base_opts)
            .await
            .is_err()
    );
    assert!(
        StacMultiEpochReader::from_items(Arc::clone(&ctx), vec![], &base_opts)
            .await
            .is_err()
    );

    // Single epoch (< 2) and too many epochs (5 > 4)
    assert!(
        StacMultiEpochReader::from_items(Arc::clone(&ctx), vec![Arc::clone(&item1)], &base_opts)
            .await
            .is_err()
    );
    assert!(
        StacMultiEpochReader::from_items(
            Arc::clone(&ctx),
            vec![
                Arc::clone(&item1),
                Arc::clone(&item2),
                Arc::clone(&item1),
                Arc::clone(&item2),
                Arc::clone(&item1),
            ],
            &base_opts,
        )
        .await
        .is_err()
    );

    // Invalid expression syntax, unknown asset, and out-of-range epoch index
    for bad_expr in [
        "t2_red + * t1_red",
        "t2_missing - t1_missing",
        "t3_red - t1_red",
    ] {
        let bad_opts = StacMultiEpochOpenOpts {
            expr_raw: Some(bad_expr),
            ..base_opts
        };
        assert!(
            StacMultiEpochReader::from_items(
                Arc::clone(&ctx),
                vec![Arc::clone(&item1), Arc::clone(&item2)],
                &bad_opts,
            )
            .await
            .is_err(),
            "expected error for invalid expression `{bad_expr}`"
        );
    }
}
