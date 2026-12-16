//! End-to-end `MemoryByteStore` unit tests for #856 / #944:
//! - `StacReader<MemoryByteStore>` (mixed-resolution COG+COG co-registration + SCL mask + real Zarr asset)
//! - `StacMultiEpochReader<MemoryByteStore>` (2..=4 epochs, `t1_`/`t2_`, `where(...)` `Union` mode)
//! - `MosaicReader<MemoryByteStore, C>` (`First` short-circuiting vs `Median` vs `QualityHigh`)
//! - `MosaicDiffReader<MemoryByteStore, C>` (2-window change algebra)
//! - `zonal_ext` (`burn_zones_to_geobox`, `compute_native_exact_multi_cog_expr_stats`,
//!   `compute_native_exact_mosaic_fold_stats`, `compute_dataset_polygon_stats`, `ZoneStatsRecord`)

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::Arc;

use cogzilla_catalog::{
    CatalogError, CatalogQuery, CatalogScene, InMemoryCatalog, SceneCatalog, SceneEntry,
    wgs84_bbox_to_3857,
};
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiler::ExprProgram;
use cogzilla_tiler::zones::{ZoneFeature, ZoneGeometry};
use cogzilla_tiler::{
    AssetSpec, ContourExtractSpec, DatasetReader, DatasetStatsOpts, EpochFootprintMode,
    MosaicDiffReader, MosaicQuery, MosaicReader, MosaicWindowSpec, PointOpts, ReadOpts, RenderPlan,
    RenderStyle, StacMultiEpochReader, StacReader, TilerContext, TilerOutputFormat,
    VectorExtractMode, ZoneStatsRecord, burn_zones_to_geobox, compute_dataset_polygon_stats,
    compute_native_exact_mosaic_fold_stats, compute_native_exact_multi_cog_expr_stats,
};
use cogzilla_tms::GeoBox;
use cogzilla_zonal::{BurnMode, PolygonMask, StatsOptions};

/// Synthesize a constant-value N-band `w x h` Float32 GeoTIFF in WGS84.
fn make_const_cog_bytes(w: u32, h: u32, bounds: [f64; 4], band_vals: &[f32]) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bounds)
        .build_f32_const(band_vals)
}

/// Synthesize a 1-band `w x h` Float32 GeoTIFF with left half = `left_val` and right half = `right_val`.
fn make_split_cog_bytes(
    w: u32,
    h: u32,
    bounds: [f64; 4],
    left_val: f32,
    right_val: f32,
) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bounds)
        .build_f32_fn(1, |_, x, _| if x < w / 2 { left_val } else { right_val })
}

/// Insert a real consolidated 2D Zarr v2 store filled with `value` over `bounds` in WGS84.
fn insert_const_zarr_v2(store: &MemoryByteStore, base: &str, bounds: [f64; 4], value: f32) {
    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            ".zattrs": {},
            "x/.zarray": {
                "zarr_format": 2, "shape": [4], "chunks": [4],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
            "y/.zarray": {
                "zarr_format": 2, "shape": [4], "chunks": [4],
                "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
            },
            "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
            "temp/.zarray": {
                "zarr_format": 2, "shape": [4, 4], "chunks": [4, 4],
                "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
            },
            "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["y", "x"] }
        }
    });
    store.insert(format!("{base}/.zmetadata"), zmeta.to_string().into_bytes());
    let dx = (bounds[2] - bounds[0]) / 4.0;
    let dy = (bounds[3] - bounds[1]) / 4.0;
    let xs: Vec<u8> = (0..4)
        .flat_map(|i| (bounds[0] + (i as f64 + 0.5) * dx).to_le_bytes())
        .collect();
    let ys: Vec<u8> = (0..4)
        .flat_map(|i| (bounds[3] - (i as f64 + 0.5) * dy).to_le_bytes())
        .collect();
    let data: Vec<u8> = std::iter::repeat_n(value, 16)
        .flat_map(f32::to_le_bytes)
        .collect();
    store.insert(format!("{base}/x/0"), xs);
    store.insert(format!("{base}/y/0"), ys);
    store.insert(format!("{base}/temp/0.0"), data);
}

#[tokio::test]
async fn stac_reader_mixed_resolution_scl_mask_and_real_zarr_asset() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    // 32x32 "10m" red & nir, 16x16 "20m" SCL (left=4 clear, right=9 cloud), and a real Zarr v2 store
    store.insert(
        "mem://s2/B04.tif",
        make_const_cog_bytes(32, 32, bounds, &[100.0]),
    );
    store.insert(
        "mem://s2/B08.tif",
        make_const_cog_bytes(32, 32, bounds, &[300.0]),
    );
    store.insert(
        "mem://s2/SCL.tif",
        make_split_cog_bytes(16, 16, bounds, 4.0, 9.0),
    );
    insert_const_zarr_v2(&store, "mem://era5.zarr", bounds, 25.0);
    let item_json = serde_json::json!({
        "type": "Feature",
        "id": "s2-mixed",
        "bbox": bounds,
        "assets": {
            "B04": { "href": "./B04.tif", "type": "image/tiff; application=geotiff" },
            "B08": { "href": "./B08.tif", "type": "image/tiff; application=geotiff" },
            "SCL": { "href": "./SCL.tif", "type": "image/tiff; application=geotiff" },
            "ERA5": { "href": "mem://era5.zarr", "type": "application/vnd+zarr" }
        }
    });
    store.insert("mem://s2/item.json", item_json.to_string().into_bytes());

    // Zero registration boilerplate: TilerContext opens Zarr STAC assets directly via its ZarrCaches.
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    // 1. Mixed-resolution 10m B04/B08 + 20m SCL cloud-masked NDVI
    let reader = StacReader::open(
        Arc::clone(&ctx),
        "mem://s2/item.json",
        &["B08".into(), "B04".into(), "SCL".into()],
        Some("where(SCL == 4, (B08 - B04) / (B08 + B04), nan)"),
        None,
    )
    .await
    .unwrap();
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 16, 16).unwrap();
    let buf = reader
        .read(
            &geobox,
            &ReadOpts {
                resample: ResampleMode::Nearest,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let ndvi = buf.band_to_f32(0).unwrap();
    // Left half clear: (300 - 100) / (300 + 100) = 0.5
    assert!(
        (ndvi[0] - 0.5).abs() < 1e-4,
        "expected 0.5, got {}",
        ndvi[0]
    );
    // Right half cloud-masked: NaN
    assert!(
        ndvi[15].is_nan(),
        "expected NaN on cloud half, got {}",
        ndvi[15]
    );

    // 2. Single Zarr asset via StacReader::open (no mock, no opener registration)
    let zarr_only = StacReader::open(
        Arc::clone(&ctx),
        "mem://s2/item.json",
        &["ERA5".into()],
        None,
        None,
    )
    .await
    .unwrap();
    let zbuf = zarr_only.read(&geobox, &ReadOpts::default()).await.unwrap();
    let zvals = zbuf.band_to_f32(0).unwrap();
    assert!(
        (zvals[0] - 25.0).abs() < 1e-3,
        "expected 25.0, got {}",
        zvals[0]
    );
    let zpt = zarr_only
        .point(-9.5, 40.5, &PointOpts::default())
        .await
        .unwrap();
    assert!((zpt.values[0].unwrap() - 25.0).abs() < 1e-3);
    let zstats = zarr_only
        .statistics(&DatasetStatsOpts::default())
        .await
        .unwrap();
    assert!((zstats.bands.get("ERA5").unwrap().mean.unwrap() - 25.0).abs() < 1e-3);
    let zpng = zarr_only
        .render(
            &geobox,
            &RenderPlan::new(
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 50.0),
                    colormap: ColormapName::Viridis,
                },
                TilerOutputFormat::Raster(OutputFormat::Png),
            ),
        )
        .await
        .unwrap();
    assert_eq!(&zpng.bytes[..4], b"\x89PNG");

    // 3. Mixed COG + Zarr directly through TilerContext::zarr_caches
    let mixed = StacReader::open(
        Arc::clone(&ctx),
        "mem://s2/item.json",
        &["B04".into(), "ERA5".into()],
        Some("B04 + ERA5"),
        None,
    )
    .await
    .unwrap();
    let mbuf = mixed.read(&geobox, &ReadOpts::default()).await.unwrap();
    let sum = mbuf.band_to_f32(0).unwrap();
    assert!(
        (sum[0] - 125.0).abs() < 1e-3,
        "expected 100 + 25 = 125, got {}",
        sum[0]
    );

    // 3. Render PNG & MVT contours from StacReader
    let png = reader
        .render(
            &geobox,
            &RenderPlan::new(
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 500.0),
                    colormap: ColormapName::Viridis,
                },
                TilerOutputFormat::Raster(OutputFormat::Png),
            ),
        )
        .await
        .unwrap();
    assert_eq!(&png.bytes[..4], b"\x89PNG");

    let mvt = reader
        .render(
            &geobox,
            &RenderPlan::new(
                RenderStyle::Vector {
                    band_1based: 3,
                    math: None,
                    mode: VectorExtractMode::Contours,
                    spec: ContourExtractSpec {
                        increment: 2.0,
                        minz: Some(5.0),
                        maxz: Some(8.0),
                        max_levels: 16,
                    },
                    mvt_extent: 4096,
                    mvt_buffer: 64,
                    corner_lattice: false,
                },
                TilerOutputFormat::Mvt,
            ),
        )
        .await
        .unwrap();
    assert_eq!(mvt.content_type, "application/vnd.mapbox-vector-tile");
    assert!(!mvt.bytes.is_empty());
}

#[tokio::test]
async fn stac_multi_epoch_reader_intersection_and_where_union() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert(
        "mem://e1/nir.tif",
        make_const_cog_bytes(16, 16, bounds, &[200.0]),
    );
    store.insert(
        "mem://e2/nir.tif",
        make_const_cog_bytes(16, 16, bounds, &[350.0]),
    );
    store.insert(
        "mem://e1/item.json",
        serde_json::json!({
            "type": "Feature",
            "id": "epoch-1",
            "bbox": bounds,
            "assets": { "nir": { "href": "./nir.tif", "type": "image/tiff; application=geotiff" } }
        })
        .to_string()
        .into_bytes(),
    );
    store.insert(
        "mem://e2/item.json",
        serde_json::json!({
            "type": "Feature",
            "id": "epoch-2",
            "bbox": bounds,
            "assets": { "nir": { "href": "./nir.tif", "type": "image/tiff; application=geotiff" } }
        })
        .to_string()
        .into_bytes(),
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let urls = vec!["mem://e1/item.json".into(), "mem://e2/item.json".into()];

    // Standard change algebra -> Intersection mode
    let diff = StacMultiEpochReader::open(
        Arc::clone(&ctx),
        &urls,
        &cogzilla_tiler::StacMultiEpochOpenOpts {
            asset_specs: &[AssetSpec::named("nir")],
            asset_bidx_by_name: &[],
            expr_raw: Some("t2_nir - t1_nir"),
            top_bidx: &[],
            nodata: None,
            asset_as_band: true,
        },
    )
    .await
    .unwrap();
    assert_eq!(diff.footprint_mode(), EpochFootprintMode::Intersection);
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 8, 8).unwrap();
    let buf = diff.read(&geobox, &ReadOpts::default()).await.unwrap();
    let vals = buf.band_to_f32(0).unwrap();
    assert!((vals[0] - 150.0).abs() < 1e-3);

    // Point query evaluates rewritten expression
    let pt = diff.point(-9.5, 40.5, &PointOpts::default()).await.unwrap();
    assert!((pt.values[0].unwrap() - 150.0).abs() < 1e-3);

    // `where(...)` -> Union mode automatically
    let union_reader = StacMultiEpochReader::open(
        Arc::clone(&ctx),
        &urls,
        &cogzilla_tiler::StacMultiEpochOpenOpts {
            asset_specs: &[AssetSpec::named("nir")],
            asset_bidx_by_name: &[],
            expr_raw: Some("where(t2_b1 > t1_b1, t2_b1 - t1_b1, 0)"),
            top_bidx: &[],
            nodata: None,
            asset_as_band: true,
        },
    )
    .await
    .unwrap();
    assert_eq!(union_reader.footprint_mode(), EpochFootprintMode::Union);
    let ubuf = union_reader
        .read(&geobox, &ReadOpts::default())
        .await
        .unwrap();
    assert!((ubuf.band_to_f32(0).unwrap()[0] - 150.0).abs() < 1e-3);
}

#[tokio::test]
async fn mosaic_reader_first_short_circuit_median_and_quality_expr() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bounds);
    let store = MemoryByteStore::new();
    // 3 overlapping 2-band scenes:
    //   scene1: b1=10, b2=12  (quality b2-b1 = 2)
    //   scene2: b1=50, b2=150 (quality b2-b1 = 100 -> highest quality!)
    //   scene3: b1=90, b2=95  (quality b2-b1 = 5)
    store.insert(
        "mem://m/s1.tif",
        make_const_cog_bytes(16, 16, bounds, &[10.0, 12.0]),
    );
    store.insert(
        "mem://m/s2.tif",
        make_const_cog_bytes(16, 16, bounds, &[50.0, 150.0]),
    );
    store.insert(
        "mem://m/s3.tif",
        make_const_cog_bytes(16, 16, bounds, &[90.0, 95.0]),
    );

    let catalog = Arc::new(InMemoryCatalog::new(vec![
        SceneEntry {
            uri: "mem://m/s1.tif".into(),
            bbox_3857,
            priority: 30,
        },
        SceneEntry {
            uri: "mem://m/s2.tif".into(),
            bbox_3857,
            priority: 20,
        },
        SceneEntry {
            uri: "mem://m/s3.tif".into(),
            bbox_3857,
            priority: 10,
        },
    ]));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 8, 8).unwrap();

    // 1. Selection::First short-circuits after evaluating ONLY 1 scene!
    let first_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&catalog),
        MosaicQuery {
            pixel_selection: Selection::First,
            ..Default::default()
        },
    );
    let (fbuf, evaluated) = first_reader
        .read_with_scene_count(&geobox, &ReadOpts::default())
        .await
        .unwrap();
    assert_eq!(
        evaluated, 1,
        "Selection::First must short-circuit after 1 covering scene"
    );
    assert!((fbuf.band_to_f32(0).unwrap()[0] - 10.0).abs() < 1e-3);

    // 2. Selection::Median across [10, 50, 90] -> 50.0
    let median_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&catalog),
        MosaicQuery {
            pixel_selection: Selection::Median,
            ..Default::default()
        },
    );
    let (mbuf, m_eval) = median_reader
        .read_with_scene_count(&geobox, &ReadOpts::default())
        .await
        .unwrap();
    assert_eq!(m_eval, 3);
    assert!((mbuf.band_to_f32(0).unwrap()[0] - 50.0).abs() < 1e-3);

    // 3. Selection::QualityHigh with `b2 - b1` picks scene2 (b1=50, b2=150)
    let qual_reader = MosaicReader::new(
        Arc::clone(&ctx),
        Arc::clone(&catalog),
        MosaicQuery {
            pixel_selection: Selection::QualityHigh,
            quality_expr: Some("b2 - b1".into()),
            ..Default::default()
        },
    );
    let qbuf = qual_reader
        .read(&geobox, &ReadOpts::default())
        .await
        .unwrap();
    assert!((qbuf.band_to_f32(0).unwrap()[0] - 50.0).abs() < 1e-3);
    assert!((qbuf.band_to_f32(1).unwrap()[0] - 150.0).abs() < 1e-3);
}

/// Simple temporal catalog for testing `MosaicDiffReader`.
struct TimedTestCatalog {
    entries: Vec<(String, String)>, // (datetime_tag, uri)
}

impl SceneCatalog for TimedTestCatalog {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
        self.entries.iter().map(|(_, u)| u.clone()).collect()
    }

    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> Pin<
        Box<dyn std::future::Future<Output = Result<Vec<CatalogScene>, CatalogError>> + Send + 'a>,
    > {
        let dt = q.datetime.clone();
        let matched: Vec<CatalogScene> = self
            .entries
            .iter()
            .filter(|(tag, _)| dt.as_deref().is_none_or(|d| d == tag))
            .map(|(_, uri)| {
                let mut assets = BTreeMap::new();
                assets.insert("data".into(), uri.clone());
                CatalogScene {
                    id: None,
                    collection: None,
                    bbox_wgs84: None,
                    assets,
                }
            })
            .collect();
        Box::pin(async move { Ok(matched) })
    }
}

#[tokio::test]
async fn mosaic_diff_reader_two_window_change_algebra() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert(
        "mem://diff/t1.tif",
        make_const_cog_bytes(16, 16, bounds, &[40.0]),
    );
    store.insert(
        "mem://diff/t2.tif",
        make_const_cog_bytes(16, 16, bounds, &[115.0]),
    );

    let catalog = Arc::new(TimedTestCatalog {
        entries: vec![
            ("2024-01".into(), "mem://diff/t1.tif".into()),
            ("2024-07".into(), "mem://diff/t2.tif".into()),
        ],
    });
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    // Reject unqualified `b1`
    assert!(
        MosaicDiffReader::new(
            Arc::clone(&ctx),
            Arc::clone(&catalog),
            MosaicQuery::default(),
            vec![
                MosaicWindowSpec::new("2024-01", Selection::First),
                MosaicWindowSpec::new("2024-07", Selection::First),
            ],
            "b1 - 10",
        )
        .is_err()
    );

    let diff = MosaicDiffReader::new(
        Arc::clone(&ctx),
        Arc::clone(&catalog),
        MosaicQuery::default(),
        vec![
            MosaicWindowSpec::new("2024-01", Selection::First),
            MosaicWindowSpec::new("2024-07", Selection::First),
        ],
        "t2_b1 - t1_b1",
    )
    .unwrap();
    assert_eq!(diff.footprint_mode(), EpochFootprintMode::Intersection);

    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 8, 8).unwrap();
    let buf = diff.read(&geobox, &ReadOpts::default()).await.unwrap();
    assert!((buf.band_to_f32(0).unwrap()[0] - 75.0).abs() < 1e-3);
}

#[tokio::test]
async fn zonal_ext_native_multi_cog_mosaic_fold_and_burn_geobox() {
    let bounds = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert(
        "mem://z/a.tif",
        make_const_cog_bytes(16, 16, bounds, &[20.0]),
    );
    store.insert(
        "mem://z/b.tif",
        make_const_cog_bytes(16, 16, bounds, &[60.0]),
    );
    store.insert(
        "mem://z/c.tif",
        make_const_cog_bytes(16, 16, bounds, &[100.0]),
    );
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));

    let cog_a = ctx.open_cog("mem://z/a.tif").await.unwrap();
    let cog_b = ctx.open_cog("mem://z/b.tif").await.unwrap();
    let cog_c = ctx.open_cog("mem://z/c.tif").await.unwrap();

    let gj = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[-9.75, 40.25], [-9.25, 40.25], [-9.25, 40.75], [-9.75, 40.75], [-9.75, 40.25]]]
    });
    let (pm, bbox) = PolygonMask::from_geojson(&gj).unwrap();
    let opts = StatsOptions::default();

    // 1. Native exact multi-COG expression stats: b2 - b1 = 60 - 20 = 40
    let prog = ExprProgram::compile("b2 - b1").unwrap();
    let exprs = [("b2 - b1".into(), prog)];
    let expr_stats = compute_native_exact_multi_cog_expr_stats(
        &ctx,
        &[Arc::clone(&cog_a), Arc::clone(&cog_b)],
        &cogzilla_tiler::MultiCogExprStatsParams {
            slot_bands: None,
            pm: &pm,
            max_size: 1024,
            unscale: false,
            nodata_override: None,
            exprs: &exprs,
            opts: &opts,
        },
    )
    .await
    .unwrap()
    .unwrap();
    let mean = expr_stats["b1"]["mean"].as_f64().unwrap();
    assert!((mean - 40.0).abs() < 1e-3, "expected mean 40, got {mean}");

    // 2. Native exact mosaic fold stats: Median([20, 60, 100]) = 60
    let (fold_stats, used) = compute_native_exact_mosaic_fold_stats(
        &ctx,
        &[
            ("a".into(), Arc::clone(&cog_a)),
            ("b".into(), Arc::clone(&cog_b)),
            ("c".into(), Arc::clone(&cog_c)),
        ],
        &cogzilla_tiler::MosaicFoldStatsParams {
            pm: &pm,
            max_size: 1024,
            unscale: false,
            nodata_override: None,
            method: Selection::Median,
            quality_expr: None,
            max_fold_bytes: 64 * 1024 * 1024,
            opts: &opts,
        },
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(used.len(), 3);
    assert!((fold_stats["b1"]["mean"].as_f64().unwrap() - 60.0).abs() < 1e-3);

    // 3. Generic DatasetReader polygon stats via CogReader
    let reader = cogzilla_tiler::CogReader::from_opened(Arc::clone(&ctx), Arc::clone(&cog_b));
    let ds_stats =
        compute_dataset_polygon_stats(&reader, &pm, bbox, 64, &ReadOpts::default(), &opts)
            .await
            .unwrap();
    assert!((ds_stats["b1"]["mean"].as_f64().unwrap() - 60.0).abs() < 1e-3);

    // 4. ZoneStatsRecord serialization (GeoJSON + NDJSON)
    let rec = ZoneStatsRecord {
        id: serde_json::json!(42),
        properties: serde_json::Map::new(),
        geometry: Some(gj),
        statistics: ds_stats,
    };
    let mut ndjson = String::new();
    rec.append_ndjson_line(&mut ndjson, false);
    assert!(ndjson.contains("\"id\":42"));
    assert!(!ndjson.contains("\"geometry\""));
    let feat = rec.into_geojson_feature(true);
    assert_eq!(feat["type"], "Feature");
    assert_eq!(feat["id"], 42);

    // 5. burn_zones_to_geobox
    let geobox = GeoBox::from_bbox(bounds, CrsModel::WGS84, 16, 16).unwrap();
    let zone = ZoneFeature {
        id: None,
        geometry: ZoneGeometry::Polygon(vec![vec![
            [-9.75, 40.25],
            [-9.25, 40.25],
            [-9.25, 40.75],
            [-9.75, 40.75],
            [-9.75, 40.25],
        ]]),
        properties: BTreeMap::new(),
        srid: None,
    };
    let burned = burn_zones_to_geobox(
        &geobox,
        &[zone],
        &CrsModel::WGS84,
        BurnMode::Constant {
            fill_value: 1,
            background: 0,
            all_touched: false,
        },
    )
    .unwrap();
    match burned {
        cogzilla_zonal::BurnedLabels::I32 {
            data,
            width,
            height,
        } => {
            assert_eq!((width, height), (16, 16));
            assert_eq!(data.len(), 16 * 16);
            assert!(data.contains(&1));
        }
        other => panic!("expected BurnedLabels::I32, got {other:?}"),
    }
}

// #3015 oracle: rio-tiler 9.6.1 Reader.statistics(max_size=None / 1024)
// and ImageData.create_from_list of nearest Reader.part calls on these grids.
fn issue_3015_context() -> Arc<TilerContext<MemoryByteStore>> {
    let store = MemoryByteStore::new();
    for (name, x, start, width) in [
        ("red", 15., 1, 8),
        ("nir", 15.05, 100, 8),
        ("wide", 15., 1, 2048),
    ] {
        let pixels = (start..start + width * 8).map(|v| v as u8).collect();
        store.insert(
            format!("mem://scene/{name}.tif"),
            GeoTiffBuilder::new(width, 8)
                .bounds([x, 45., x + 0.1, 45.1])
                .build_u8_planes(&[pixels]),
        );
    }
    store.insert(
        "mem://scene/item.json",
        serde_json::json!({
            "type":"Feature","id":"scene","bbox":[15.,45.,15.15,45.1],
            "assets":{"red":{"href":"./red.tif"},"nir":{"href":"./nir.tif"}}
        })
        .to_string()
        .into_bytes(),
    );
    Arc::new(TilerContext::new(store, 16 * 1024 * 1024))
}

#[tokio::test]
async fn issue_3015_native_statistics() {
    let ctx = issue_3015_context();
    let red = cogzilla_tiler::CogReader::open(ctx.clone(), "mem://scene/red.tif")
        .await
        .unwrap();
    let wide = cogzilla_tiler::CogReader::open(ctx.clone(), "mem://scene/wide.tif")
        .await
        .unwrap();
    let stac = StacReader::open(
        ctx,
        "mem://scene/item.json",
        &["red".into(), "nir".into()],
        None,
        None,
    )
    .await
    .unwrap();
    for (max_size, count, max) in [(1024, 4096., 254.), (0, 16384., 255.)] {
        let opts = DatasetStatsOpts {
            max_size,
            ..Default::default()
        };
        let single = red.statistics(&opts).await.unwrap().to_json();
        let both = stac.statistics(&opts).await.unwrap().to_json();
        for (stats, lo, hi) in [
            (&single["b1"], 1., 64.),
            (&both["red"], 1., 64.),
            (&both["nir"], 100., 163.),
        ] {
            assert_eq!(stats["count"].as_f64(), Some(64.));
            assert_eq!(stats["min"].as_f64(), Some(lo));
            assert_eq!(stats["max"].as_f64(), Some(hi));
        }
        let large = wide.statistics(&opts).await.unwrap().to_json();
        assert_eq!(large["b1"]["count"].as_f64(), Some(count));
        assert_eq!(large["b1"]["max"].as_f64(), Some(max));
    }
    for (width, height, count) in [
        (Some(4), None, 16.),
        (None, Some(2), 4.),
        (Some(3), Some(4), 12.),
    ] {
        let opts = DatasetStatsOpts {
            max_size: 0,
            stats: StatsOptions {
                width,
                height,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(
            red.statistics(&opts).await.unwrap().to_json()["b1"]["count"].as_f64(),
            Some(count)
        );
    }
}

#[tokio::test]
async fn issue_3015_partial_overlap() {
    use cogzilla_tiler::{BandSelection, RasterMask, TilerError};
    let ctx = issue_3015_context();
    let names = ["red".into(), "nir".into()];
    let reader = StacReader::open(ctx.clone(), "mem://scene/item.json", &names, None, None)
        .await
        .unwrap();
    let grid = GeoBox::from_bbox([15., 45., 15.04, 45.1], CrsModel::WGS84, 4, 8).unwrap();
    let opts = ReadOpts {
        resample: ResampleMode::Nearest,
        return_mask: true,
        ..Default::default()
    };
    let buf = reader.read(&grid, &opts).await.unwrap();
    assert_eq!(
        buf.band_meta().iter().map(|m| &m.name).collect::<Vec<_>>(),
        names.iter().collect::<Vec<_>>()
    );
    let expected: Vec<_> = (0..8)
        .flat_map(|r| [1, 2, 3, 3].map(|v| (8 * r + v) as f32))
        .collect();
    assert_eq!(buf.band_to_f32(0).unwrap(), expected);
    assert!(buf.band_to_f32(1).unwrap().iter().all(|v| v.is_nan()));
    assert!(matches!(buf.mask(), RasterMask::AllValid));
    let outside = GeoBox::from_bbox([16., 45., 16.04, 45.1], CrsModel::WGS84, 4, 8).unwrap();
    assert!(matches!(
        reader.read(&outside, &opts).await,
        Err(TilerError::OutOfBounds(_))
    ));
    assert!(matches!(
        reader
            .read(
                &grid,
                &ReadOpts {
                    bands: BandSelection::Indices(vec![2]),
                    ..opts.clone()
                }
            )
            .await,
        Err(TilerError::OutOfBounds(_))
    ));
    for format in [OutputFormat::RawF32, OutputFormat::RawF64] {
        let plan = RenderPlan::multi_band(vec![1, 2])
            .with_resample(ResampleMode::Nearest)
            .with_format(TilerOutputFormat::Raster(format));
        let rendered = reader.render(&grid, &plan).await.unwrap();
        let values: Vec<f32> = if format == OutputFormat::RawF32 {
            rendered
                .bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect()
        } else {
            rendered
                .bytes
                .chunks_exact(8)
                .map(|v| f64::from_le_bytes(v.try_into().unwrap()) as f32)
                .collect()
        };
        assert_eq!(&values[..32], expected, "{format:?}");
        assert!(values[32..64].iter().all(|v| v.is_nan()));
        assert!(
            matches!(
                reader.render(&outside, &plan).await,
                Err(TilerError::OutOfBounds(_))
            ),
            "{format:?}"
        );
    }
    let ndvi = StacReader::open(
        ctx,
        "mem://scene/item.json",
        &names,
        Some("(nir - red) / (nir + red)"),
        None,
    )
    .await
    .unwrap();
    let expr = ndvi.read(&grid, &opts).await.unwrap();
    assert!(expr.band_to_f32(0).unwrap().iter().all(|v| v.is_nan()));
    assert!(matches!(expr.mask(), RasterMask::AlphaU8(a) if a.as_slice() == [0;32]));
    let fallback = reader
        .read(
            &grid,
            &ReadOpts {
                bands: BandSelection::Expr(ExprProgram::compile("where(b1 > 0, b1, b2)").unwrap()),
                ..opts.clone()
            },
        )
        .await
        .unwrap();
    assert_eq!(fallback.band_to_f32(0).unwrap(), expected);
    let point = reader
        .point(15.005, 45.095, &PointOpts::default())
        .await
        .unwrap();
    assert_eq!(point.values, vec![Some(1.), None]);
    assert!(matches!(
        reader.point(16., 45.095, &PointOpts::default()).await,
        Err(TilerError::OutOfBounds(_))
    ));
}

#[tokio::test]
async fn issue_3015_mosaic_and_polygon_native_grid() {
    let ctx = issue_3015_context();
    let bounds = [15., 45., 15.1, 45.1];
    let catalog: Arc<dyn SceneCatalog> = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
        uri: "mem://scene/red.tif".into(),
        bbox_3857: wgs84_bbox_to_3857(bounds),
        priority: 1,
    }]));
    let mosaic =
        MosaicReader::new(ctx.clone(), catalog, MosaicQuery::default()).with_bounds_wgs84(bounds);
    let opts = DatasetStatsOpts {
        max_size: 0,
        ..Default::default()
    };
    let stats = mosaic.statistics(&opts).await.unwrap().to_json();
    assert_eq!(stats["b1"]["count"].as_f64(), Some(64.));
    let reader = cogzilla_tiler::CogReader::open(ctx, "mem://scene/red.tif")
        .await
        .unwrap();
    let (poly, bbox) = PolygonMask::from_geojson(&serde_json::json!({
        "type":"Polygon","coordinates":[[[15.,45.],[15.05,45.],[15.05,45.1],[15.,45.1],[15.,45.]]]
    }))
    .unwrap();
    let mosaic_stats =
        compute_dataset_polygon_stats(&mosaic, &poly, bbox, 0, &ReadOpts::default(), &opts.stats)
            .await
            .unwrap();
    assert!((mosaic_stats["b1"]["count"].as_f64().unwrap() - 32.).abs() < 1e-6);
    let dataset = cogzilla_tiler::Dataset::Mosaic(Arc::new(mosaic));
    let wrapped =
        compute_dataset_polygon_stats(&dataset, &poly, bbox, 0, &ReadOpts::default(), &opts.stats)
            .await
            .unwrap();
    assert_eq!(wrapped["b1"]["count"], mosaic_stats["b1"]["count"]);
    let erased = cogzilla_tiler::Dataset::<MemoryByteStore>::custom(dataset);
    let custom =
        compute_dataset_polygon_stats(&erased, &poly, bbox, 0, &ReadOpts::default(), &opts.stats)
            .await
            .unwrap();
    assert_eq!(custom["b1"]["count"], mosaic_stats["b1"]["count"]);
    let stats =
        compute_dataset_polygon_stats(&reader, &poly, bbox, 0, &ReadOpts::default(), &opts.stats)
            .await
            .unwrap();
    assert!((stats["b1"]["count"].as_f64().unwrap() - 32.).abs() < 1e-6);
}
