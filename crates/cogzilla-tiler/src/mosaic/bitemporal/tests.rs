use super::*;
use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;

use cogzilla_catalog::CatalogError;
use cogzilla_catalog::catalog::DatetimeRange;
use cogzilla_io::MemoryByteStore;

use serde_json::json;

#[derive(Clone)]
struct TimedScene {
    uri: String,
    bbox_3857: [f64; 4],
    ts_ns: i128,
}

struct TemporalTestCatalog {
    scenes: Vec<TimedScene>,
    recorded_grids: Mutex<Vec<Option<SampleGrid>>>,
}

impl TemporalTestCatalog {
    fn new(scenes: Vec<TimedScene>) -> Self {
        Self {
            scenes,
            recorded_grids: Mutex::new(Vec::new()),
        }
    }

    fn recorded_grids(&self) -> Vec<Option<SampleGrid>> {
        self.recorded_grids.lock().unwrap().clone()
    }
}

impl SceneCatalog for TemporalTestCatalog {
    fn len(&self) -> usize {
        self.scenes.len()
    }

    fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String> {
        self.scenes
            .iter()
            .filter(|s| {
                s.bbox_3857[0] <= max_x
                    && s.bbox_3857[2] >= min_x
                    && s.bbox_3857[1] <= max_y
                    && s.bbox_3857[3] >= min_y
            })
            .map(|s| s.uri.clone())
            .collect()
    }

    fn query_bbox_3857_in_datetime_async<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        range: &'a DatetimeRange,
        grid: Option<SampleGrid>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, CatalogError>> + Send + 'a>> {
        self.recorded_grids.lock().unwrap().push(grid);
        let matched: Vec<String> = self
            .scenes
            .iter()
            .filter(|s| {
                s.bbox_3857[0] <= max_x
                    && s.bbox_3857[2] >= min_x
                    && s.bbox_3857[1] <= max_y
                    && s.bbox_3857[3] >= min_y
                    && range.intersects((s.ts_ns, s.ts_ns))
            })
            .map(|s| s.uri.clone())
            .collect();
        Box::pin(async move { Ok(matched) })
    }
}

/// Minimal catalog that relies on the default `query_bbox_3857_in_datetime_async`
/// implementation (which returns `CatalogError::BadRequest`).
struct UnsupportedDatetimeCatalog;

impl SceneCatalog for UnsupportedDatetimeCatalog {
    fn len(&self) -> usize {
        0
    }

    fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
        Vec::new()
    }
}

fn make_window(raw_dt: &str, selection: Selection) -> TemporalWindow {
    TemporalWindow {
        datetime: raw_dt.to_string(),
        range: DatetimeRange::parse(raw_dt).expect("valid datetime range"),
        selection,
    }
}

fn ts_ns(iso: &str) -> i128 {
    DatetimeRange::parse(iso)
        .expect("valid iso timestamp")
        .start_ns
        .expect("start_ns")
}

fn make_const_wgs84_cog(
    width: u32,
    height: u32,
    bbox: [f64; 4],
    band_vals: &[f32],
    nodata: Option<f32>,
) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(width, height)
        .bounds(bbox)
        .nodata(nodata.map(f64::from))
        .build_f32_const(band_vals)
}

fn make_default_opts<'a>(expr_raw: &'a str) -> TemporalRasterOpts<'a> {
    TemporalRasterOpts {
        tolerate_asset_failure: true,
        expr_raw,
        bidx: &[],
        assets: &[],
        unscale: false,
        nodata: None,
        quality_expr: None,
        max_median_buffer_bytes: 16 * 1024 * 1024,
    }
}

fn square_mask(west: f64, south: f64, east: f64, north: f64) -> PolygonMask {
    let gj = json!({
        "type": "Polygon",
        "coordinates": [[
            [west, south],
            [east, south],
            [east, north],
            [west, north],
            [west, south]
        ]]
    });
    PolygonMask::from_geojson(&gj)
        .expect("valid polygon mask")
        .0
}

#[test]
fn cache_key_for_windows_formats_and_caps_at_64_urls() {
    let w1 = make_window("2024-01", Selection::First);
    let w2 = make_window("2024-07", Selection::Mean);
    let urls_1: Vec<String> = (0..70).map(|i| format!("mem://bitemp/u{i}.tif")).collect();
    let urls_2 = vec!["mem://bitemp/v0.tif".to_string()];

    let struct_key = TemporalKey::from_windows(
        "tile:z0",
        &[w1.clone(), w2.clone()],
        &[urls_1.clone(), urls_2.clone()],
    );
    assert_eq!(struct_key.windows.len(), 2);
    assert_eq!(struct_key.windows[0].urls.len(), 64);
    assert_eq!(struct_key.windows[0].urls[0], "mem://bitemp/u0.tif");
    assert_eq!(struct_key.windows[0].urls[63], "mem://bitemp/u63.tif");
    assert_eq!(
        struct_key.windows[1].urls.as_ref(),
        &["mem://bitemp/v0.tif"]
    );

    let key = cache_key_for_windows("tile:z0", &[w1.clone(), w2.clone()], &[urls_1, urls_2]);
    assert_eq!(key, struct_key.encode_canonical());
    assert!(key.contains("mem://bitemp/u0.tif"));
    assert!(key.contains("mem://bitemp/u63.tif"));
    assert!(!key.contains("mem://bitemp/u64.tif"));
    assert!(key.contains("mem://bitemp/v0.tif"));

    // Different selection produces a distinct cache key.
    let w2_alt = make_window("2024-07", Selection::Highest);
    let key_alt = cache_key_for_windows(
        "tile:z0",
        &[w1, w2_alt],
        &[
            vec!["mem://bitemp/u0.tif".into()],
            vec!["mem://bitemp/v0.tif".into()],
        ],
    );
    assert_ne!(key, key_alt);
}

#[test]
fn temporal_key_and_canonical_encoding_never_collide_on_delimiters_or_unicode() {
    use std::collections::HashSet;

    type Case<'a> = (&'a str, Vec<TemporalWindow>, Vec<Vec<String>>);
    let w = make_window("2024-01", Selection::First);
    let cases: Vec<Case<'_>> = vec![
        // Comma collision (#2944): single URL containing `,` vs two separate URLs
        (
            "tile",
            vec![w.clone()],
            vec![vec!["https://a/x,https://b/y".into()]],
        ),
        (
            "tile",
            vec![w.clone()],
            vec![vec!["https://a/x".into(), "https://b/y".into()]],
        ),
        // Reordered & repeated URLs
        (
            "tile",
            vec![w.clone()],
            vec![vec!["https://b/y".into(), "https://a/x".into()]],
        ),
        (
            "tile",
            vec![w.clone()],
            vec![vec!["https://a/x".into(), "https://a/x".into()]],
        ),
        // Empty strings & empty URL lists
        ("tile", vec![w.clone()], vec![vec![]]),
        ("tile", vec![w.clone()], vec![vec![String::new()]]),
        (
            "tile",
            vec![w.clone()],
            vec![vec![String::new(), String::new()]],
        ),
        // Embedded `&`, `=`, `;`, `|`, brackets, and Unicode
        (
            "tile",
            vec![w.clone()],
            vec![vec!["https://a/x?k=1&m=2;n=3|p=[🌍]".into()]],
        ),
        (
            "tile",
            vec![w.clone()],
            vec![vec!["https://a/x?k=1".into(), "m=2;n=3|p=[🌍]".into()]],
        ),
        (
            "tile",
            vec![w.clone()],
            vec![vec!["https://a/日本語,α&β=γ".into()]],
        ),
        // Cross-window boundary shifting
        (
            "tile",
            vec![w.clone(), w.clone()],
            vec![vec!["https://a/x".into()], vec!["https://b/y".into()]],
        ),
        (
            "tile",
            vec![w.clone(), w.clone()],
            vec![vec!["https://a/x".into(), "https://b/y".into()], vec![]],
        ),
        (
            "tile",
            vec![w.clone(), w.clone()],
            vec![vec![], vec!["https://a/x".into(), "https://b/y".into()]],
        ),
        // Base key delimiter smuggling
        ("tile|twin=1[t1(dt=", vec![w.clone()], vec![vec![]]),
        ("", vec![w], vec![vec!["tile".into()]]),
    ];

    let mut struct_set = HashSet::new();
    let mut encoded_set = HashSet::new();
    for (base, wins, urls) in &cases {
        let tk = TemporalKey::from_windows(base, wins, urls);
        let enc = cache_key_for_windows(base, wins, urls);
        assert_eq!(tk.encode_canonical(), enc);
        assert!(struct_set.insert(tk), "structural TemporalKey collision");
        assert!(encoded_set.insert(enc), "encoded TemporalKey collision");
    }
    assert_eq!(struct_set.len(), cases.len());
    assert_eq!(encoded_set.len(), cases.len());
}

#[test]
fn check_windows_availability_treats_epoch_zero_as_missing() {
    let urls = vec![vec!["a".into()]];
    let empty_err = || TilerError::Empty;
    for mode in [EpochFootprintMode::Intersection, EpochFootprintMode::Union] {
        assert!(matches!(
            check_windows_availability(&urls, &[0], mode, empty_err),
            Err(TilerError::Empty)
        ));
    }
    assert!(
        check_windows_availability(&urls, &[0, 1], EpochFootprintMode::Union, empty_err).is_ok()
    );
}

#[test]
fn check_windows_availability_intersection_and_union() {
    let empty_err = || TilerError::NotFound("empty".into());
    let both_present = vec![vec!["a".into()], vec!["b".into()]];
    let second_empty = vec![vec!["a".into()], vec![]];
    let all_empty: Vec<Vec<String>> = vec![vec![], vec![]];

    // Intersection requires every referenced epoch to have scenes.
    assert!(
        check_windows_availability(
            &both_present,
            &[1, 2],
            EpochFootprintMode::Intersection,
            empty_err,
        )
        .is_ok()
    );
    assert!(matches!(
        check_windows_availability(
            &second_empty,
            &[1, 2],
            EpochFootprintMode::Intersection,
            empty_err,
        ),
        Err(TilerError::NotFound(_))
    ));
    // Unreferenced empty epoch does not fail Intersection.
    assert!(
        check_windows_availability(
            &second_empty,
            &[1],
            EpochFootprintMode::Intersection,
            empty_err,
        )
        .is_ok()
    );
    // Out-of-bounds epoch index fails Intersection.
    assert!(matches!(
        check_windows_availability(
            &both_present,
            &[1, 3],
            EpochFootprintMode::Intersection,
            empty_err,
        ),
        Err(TilerError::NotFound(_))
    ));

    // Union succeeds as long as at least one referenced epoch has scenes.
    assert!(
        check_windows_availability(&second_empty, &[1, 2], EpochFootprintMode::Union, empty_err,)
            .is_ok()
    );
    assert!(matches!(
        check_windows_availability(&all_empty, &[1, 2], EpochFootprintMode::Union, empty_err),
        Err(TilerError::NotFound(_))
    ));
}

#[test]
fn format_window_asset_labels_preserves_epoch_indices() {
    let labels = format_window_asset_labels(&[
        vec!["mem://a.tif".into(), "mem://b.tif".into()],
        vec![],
        vec!["mem://c.tif".into()],
    ]);
    assert_eq!(
        labels,
        vec!["t1:mem://a.tif", "t1:mem://b.tif", "t3:mem://c.tif"]
    );
}

#[test]
fn encode_temporal_raw_f32_and_npy_outputs() {
    let sel = Selected {
        bands: 2,
        values: vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
    };
    let raw = encode_temporal_raw_f32_or_npy(&sel, 2, 2, false, false);
    assert_eq!(raw.len(), 2 * 4 * 4);
    let decoded: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(decoded, sel.values);

    let npy = encode_temporal_raw_f32_or_npy(&sel, 2, 2, true, false);
    assert!(npy.starts_with(b"\x93NUMPY"));
    assert!(npy.len() > raw.len());
}

#[test]
fn compute_temporal_feature_stats_computes_exact_zonal_values() {
    // Symmetric across the equator so both rows have equal geodesic cell area.
    let bbox = [-1.0, -1.0, 1.0, 1.0];
    let mask = square_mask(-1.0, -1.0, 1.0, 1.0);
    // 2x2 grid, 2 bands: band1 = [10, 20, 30, 40], band2 = [5, 5, 5, 5]
    let sel = Selected {
        bands: 2,
        values: vec![10.0, 20.0, 30.0, 40.0, 5.0, 5.0, 5.0, 5.0],
    };
    // Only supply one description so band 2 exercises the fallback `b2` description.
    let descs = vec!["t2_b1 - t1_b1".to_string()];
    let stats =
        compute_temporal_feature_stats(&sel, &descs, 2, 2, bbox, &mask, &StatsOptions::default())
            .unwrap();
    assert_eq!(stats["b1"]["min"].as_f64().unwrap(), 10.0);
    assert_eq!(stats["b1"]["max"].as_f64().unwrap(), 40.0);
    assert!((stats["b1"]["mean"].as_f64().unwrap() - 25.0).abs() < 1e-6);
    assert_eq!(stats["b2"]["min"].as_f64().unwrap(), 5.0);
    assert_eq!(stats["b2"]["max"].as_f64().unwrap(), 5.0);
}

#[tokio::test]
async fn query_catalog_windows_forwards_grid_only_for_first_and_propagates_errors() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bbox);
    let cat = TemporalTestCatalog::new(vec![
        TimedScene {
            uri: "mem://bitemp/q_jan.tif".into(),
            bbox_3857,
            ts_ns: ts_ns("2024-01-15T00:00:00Z"),
        },
        TimedScene {
            uri: "mem://bitemp/q_jul.tif".into(),
            bbox_3857,
            ts_ns: ts_ns("2024-07-15T00:00:00Z"),
        },
    ]);
    let windows = vec![
        make_window("2024-01", Selection::First),
        make_window("2024-07", Selection::Mean),
    ];
    let grid = SampleGrid::for_image(256, 256, true);
    let res = query_catalog_windows(&cat, &windows, bbox_3857, grid)
        .await
        .expect("catalog query succeeds");
    assert_eq!(res.len(), 2);
    assert_eq!(res[0], vec!["mem://bitemp/q_jan.tif"]);
    assert_eq!(res[1], vec!["mem://bitemp/q_jul.tif"]);

    let recorded = cat.recorded_grids();
    assert_eq!(recorded.len(), 2);
    assert!(
        recorded[0].is_some(),
        "Selection::First should receive SampleGrid"
    );
    assert!(
        recorded[1].is_none(),
        "Selection::Mean should not receive SampleGrid"
    );

    // Catalog without datetime support wraps CatalogError::BadRequest as TilerError::Catalog.
    let err = query_catalog_windows(&UnsupportedDatetimeCatalog, &windows, bbox_3857, grid)
        .await
        .unwrap_err();
    assert!(matches!(err, TilerError::Catalog(_)));
}

#[tokio::test]
async fn prepare_temporal_tile_plan_validates_inputs_and_resolves_3857_and_4326() {
    let world_3857 = wgs84_bbox_to_3857([-179.0, -80.0, 179.0, 80.0]);
    let cat = TemporalTestCatalog::new(vec![
        TimedScene {
            uri: "mem://bitemp/plan_t1.tif".into(),
            bbox_3857: world_3857,
            ts_ns: ts_ns("2024-01-10T00:00:00Z"),
        },
        TimedScene {
            uri: "mem://bitemp/plan_t2.tif".into(),
            bbox_3857: world_3857,
            ts_ns: ts_ns("2024-07-10T00:00:00Z"),
        },
    ]);
    let windows = vec![
        make_window("2024-01", Selection::First),
        make_window("2024-07", Selection::Mean),
    ];

    // z > 30 -> BadRequest
    let err = prepare_temporal_tile_plan(
        &cat,
        &windows,
        &[],
        "WebMercatorQuad",
        31,
        0,
        0,
        None,
        256,
        0.0,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Unknown TMS -> NotFound
    let err = prepare_temporal_tile_plan(&cat, &windows, &[], "NoSuchTms", 0, 0, 0, None, 256, 0.0)
        .await
        .unwrap_err();
    assert!(matches!(err, TilerError::NotFound(_)));

    // Out-of-range tile coordinate -> NotFound
    let err = prepare_temporal_tile_plan(
        &cat,
        &windows,
        &[],
        "WebMercatorQuad",
        0,
        5,
        0,
        None,
        256,
        0.0,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::OutOfBounds(_)));

    // Valid WebMercatorQuad with scale=2 (512px) and buffer=4 -> out_dim = 520.
    let plan = prepare_temporal_tile_plan(
        &cat,
        &windows,
        &[],
        "WebMercatorQuad",
        0,
        0,
        0,
        Some(2),
        256,
        4.0,
    )
    .await
    .expect("valid 3857 plan");
    assert_eq!(plan.dst_epsg, 3857);
    assert_eq!(plan.out_dim, 520);
    assert_eq!(plan.window_urls.len(), 2);
    assert_eq!(
        plan.all_urls,
        vec!["mem://bitemp/plan_t1.tif", "mem://bitemp/plan_t2.tif"]
    );

    // Scale outside 1..=4 falls back to tile_size.
    let plan_fallback = prepare_temporal_tile_plan(
        &cat,
        &windows,
        &[],
        "WebMercatorQuad",
        0,
        0,
        0,
        Some(5),
        128,
        0.0,
    )
    .await
    .expect("valid fallback plan");
    assert_eq!(plan_fallback.out_dim, 128);

    // Non-3857 TMS (WorldCRS84Quad, EPSG:4326) transforms bounds to 3857 for catalog query.
    let plan_4326 = prepare_temporal_tile_plan(
        &cat,
        &windows,
        &[],
        "WorldCRS84Quad",
        0,
        0,
        0,
        None,
        256,
        0.0,
    )
    .await
    .expect("valid 4326 plan");
    assert_eq!(plan_4326.dst_epsg, 4326);
    assert_eq!(plan_4326.out_dim, 256);
    assert_eq!(plan_4326.all_urls.len(), 2);
}

#[tokio::test]
async fn temporal_change_retains_uint32_low_bit_and_ignores_physical_alpha() {
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample};
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let store = MemoryByteStore::new();
    let builder = || GeoTiffBuilder::new(1, 1).bounds(bbox);
    for (uri, value) in [("mem://t1", 16_777_216.0), ("mem://t2", 16_777_217.0)] {
        store.insert(
            uri,
            builder().build_typed_f64(cogzilla_raster::SampleType::Uint32, 1, &[value]),
        );
    }
    for (uri, pixel) in [("mem://gray1", [10, 255, 1]), ("mem://gray2", [20, 255, 9])] {
        store.insert(
            uri,
            builder()
                .photometric(GeoTiffPhotometric::MinIsBlack)
                .extra_samples(&[2, 0])
                .build_raw(3, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
                    buf.extend_from_slice(&pixel)
                }),
        );
    }
    let ctx = TilerContext::new(store, 1 << 20);
    let windows = [
        make_window("2024-01", Selection::First),
        make_window("2024-02", Selection::First),
        make_window("2024-03", Selection::LastBandHigh),
    ];
    let urls = [
        vec!["mem://t1".into()],
        vec!["mem://t2".into()],
        vec!["mem://gray1".into(), "mem://gray2".into()],
    ];
    let comp = composite_temporal_windows_raster(
        &ctx,
        &make_default_opts("t2_b1-t1_b1;t3_b1"),
        &windows,
        &urls,
        bbox,
        &CrsModel::WGS84,
        1,
        1,
        None,
        || TilerError::Empty,
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .unwrap();
    assert_eq!(comp.selected.values, [1.0, 20.0]);

    let cog = ctx.open_cog("mem://gray1").await.unwrap();
    let mut style = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    super::super::fold::promote_by_last_band_style(
        &mut style,
        Selection::LastBandHigh,
        true,
        false,
        false,
        &[cog],
    );
    assert_eq!(style.direct_band_indices(), Some([1, 3].as_slice()));
}

#[tokio::test]
async fn composite_temporal_windows_raster_two_window_diff_and_multipart_expr() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    let u1 = "mem://bitemp/diff_t1.tif";
    let u2 = "mem://bitemp/diff_t2.tif";
    store.insert(u1, make_const_wgs84_cog(8, 8, bbox, &[30.0], None));
    store.insert(u2, make_const_wgs84_cog(8, 8, bbox, &[105.0], None));
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let windows = vec![
        make_window("2024-01", Selection::First),
        make_window("2024-07", Selection::First),
    ];
    let window_urls = vec![vec![u1.to_string()], vec![u2.to_string()]];
    let opts = make_default_opts("t2_b1 - t1_b1; t2_b1 + t1_b1");

    let comp = composite_temporal_windows_raster(
        &ctx,
        &opts,
        &windows,
        &window_urls,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        || TilerError::NotFound("empty".into()),
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .expect("composite succeeds");

    assert_eq!(comp.selected.bands, 2);
    assert_eq!(comp.selected.values.len(), 2 * 16);
    assert_eq!(comp.expr_descs, vec!["t2_b1 - t1_b1", "t2_b1 + t1_b1"]);
    assert_eq!(
        comp.used_assets,
        vec![format!("t1:{u1}"), format!("t2:{u2}")]
    );

    for &v in &comp.selected.values[..16] {
        assert!((v - 75.0).abs() < 1e-4, "expected 75.0, got {v}");
    }
    for &v in &comp.selected.values[16..] {
        assert!((v - 135.0).abs() < 1e-4, "expected 135.0, got {v}");
    }
}

#[tokio::test]
async fn bitemporal_evaluation_peak_and_retry() {
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};

    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    let urls = [vec!["mem://a".to_string()], vec!["mem://b".to_string()]];
    for (window, value) in urls.iter().zip([30.0, 105.0]) {
        store.insert(&window[0], make_const_wgs84_cog(4, 4, bbox, &[value], None));
    }
    let windows = [
        make_window("2024-01", Selection::First),
        make_window("2024-07", Selection::First),
    ];
    let opts = make_default_opts("t1_b1;t2_b1;t2_b1-t1_b1");
    let run = async |ctx: &TilerContext<_>| {
        composite_temporal_windows_raster(
            ctx,
            &opts,
            &windows,
            &urls,
            bbox,
            &CrsModel::WGS84,
            4,
            4,
            None,
            || TilerError::Empty,
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
    };
    // Both f64 windows coexist with three f32 outputs during evaluation.
    let peak = 16 * (2 * 8 + 3 * 4);
    let context = |limit| {
        TilerContext::new(store.clone(), 1024 * 1024)
            .with_working_mem(Arc::new(WorkingMemoryBudget::new(limit)))
    };
    let tight = context(peak - 1);
    let err = run(&tight).await.unwrap_err();
    assert!(matches!(err, TilerError::Work(WorkError::TooLarge { needed, .. }) if needed == peak));
    assert_eq!(tight.working_mem.snapshot().live_bytes, 0);

    let ctx = context(peak);
    let control = run(&ctx).await.unwrap();
    assert_eq!(ctx.working_mem.snapshot().live_bytes, 0);
    let held = ctx.working_mem.try_acquire(1).unwrap();
    let err = run(&ctx).await.unwrap_err();
    assert!(matches!(err, TilerError::Work(WorkError::Busy { needed, .. }) if needed == peak));
    assert_eq!(ctx.working_mem.snapshot().live_bytes, 1);
    drop(held);

    let retry = run(&ctx).await.unwrap();
    assert_eq!(ctx.working_mem.snapshot().live_bytes, 0);
    assert!(
        retry.selected.values.iter().map(|v| v.to_bits()).eq(control
            .selected
            .values
            .iter()
            .map(|v| v.to_bits()))
    );
}

#[tokio::test]
async fn composite_temporal_windows_raster_mean_and_quality_high_selection() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    let u1a = "mem://bitemp/mean_t1a.tif";
    let u1b = "mem://bitemp/mean_t1b.tif";
    let u2_low = "mem://bitemp/qual_t2_low.tif";
    let u2_high = "mem://bitemp/qual_t2_high.tif";
    // Window 1 (Mean): 2-band scenes -> mean band1 = 20, mean band2 = 40
    store.insert(u1a, make_const_wgs84_cog(4, 4, bbox, &[10.0, 20.0], None));
    store.insert(u1b, make_const_wgs84_cog(4, 4, bbox, &[30.0, 60.0], None));
    // Window 2 (QualityHigh with `b2 - b1`):
    // u2_low: score = 50 - 40 = 10; u2_high: score = 200 - 50 = 150 -> picks u2_high (b1=50)
    store.insert(
        u2_low,
        make_const_wgs84_cog(4, 4, bbox, &[40.0, 50.0], None),
    );
    store.insert(
        u2_high,
        make_const_wgs84_cog(4, 4, bbox, &[50.0, 200.0], None),
    );
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let windows = vec![
        make_window("2024-01", Selection::Mean),
        make_window("2024-07", Selection::QualityHigh),
    ];
    let window_urls = vec![
        vec![u1a.to_string(), u1b.to_string()],
        vec![u2_low.to_string(), u2_high.to_string()],
    ];
    let mut opts = make_default_opts("t2_b1 - t1_b1");
    opts.quality_expr = Some("b2 - b1");

    let comp = composite_temporal_windows_raster(
        &ctx,
        &opts,
        &windows,
        &window_urls,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        || TilerError::NotFound("empty".into()),
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .expect("mean + quality_high composite succeeds");

    assert_eq!(comp.selected.bands, 1);
    for &v in &comp.selected.values {
        // 50.0 - 20.0 = 30.0
        assert!((v - 30.0).abs() < 1e-4, "expected 30.0, got {v}");
    }
}

#[tokio::test]
async fn composite_temporal_windows_raster_union_mode_fills_empty_window_with_nan() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    let u1 = "mem://bitemp/union_t1.tif";
    store.insert(u1, make_const_wgs84_cog(4, 4, bbox, &[42.0], None));
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let windows = vec![
        make_window("2024-01", Selection::First),
        make_window("2024-07", Selection::First),
    ];
    let window_urls = vec![vec![u1.to_string()], vec![]];
    let opts = make_default_opts("where(isfinite(t2_b1), t2_b1, t1_b1)");

    let comp = composite_temporal_windows_raster(
        &ctx,
        &opts,
        &windows,
        &window_urls,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        || TilerError::NotFound("empty".into()),
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .expect("union mode composite succeeds when one window is empty");

    for &v in &comp.selected.values {
        assert!((v - 42.0).abs() < 1e-4, "expected fallback 42.0, got {v}");
    }
}

#[tokio::test]
async fn composite_temporal_windows_raster_validation_and_error_handling() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    let u1 = "mem://bitemp/err_1b_t1.tif";
    let u2 = "mem://bitemp/err_1b_t2.tif";
    store.insert(u1, make_const_wgs84_cog(4, 4, bbox, &[10.0], None));
    store.insert(u2, make_const_wgs84_cog(4, 4, bbox, &[20.0], None));
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let windows_first = vec![
        make_window("2024-01", Selection::First),
        make_window("2024-07", Selection::First),
    ];
    let urls = vec![vec![u1.to_string()], vec![u2.to_string()]];

    // 1. quality_expr without QualityHigh/QualityLow -> BadRequest
    let mut opts_q = make_default_opts("t2_b1 - t1_b1");
    opts_q.quality_expr = Some("b1");
    let err = composite_temporal_windows_raster(
        &ctx,
        &opts_q,
        &windows_first,
        &urls,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        || TilerError::NotFound("empty".into()),
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // 2. bidx out of range -> BadRequest
    let mut opts_bidx = make_default_opts("t2_b1 - t1_b1");
    opts_bidx.bidx = &[3];
    let err = composite_temporal_windows_raster(
        &ctx,
        &opts_bidx,
        &windows_first,
        &urls,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        || TilerError::NotFound("empty".into()),
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // 3. LastBandHigh on 1-band dataset -> BadRequest
    let windows_last = vec![
        make_window("2024-01", Selection::LastBandHigh),
        make_window("2024-07", Selection::First),
    ];
    let opts_plain = make_default_opts("t2_b1 - t1_b1");
    let err = composite_temporal_windows_raster(
        &ctx,
        &opts_plain,
        &windows_last,
        &urls,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        || TilerError::NotFound("empty".into()),
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // 4. Tiny median buffer budget -> BadRequest
    let windows_med = vec![
        make_window("2024-01", Selection::Median),
        make_window("2024-07", Selection::Median),
    ];
    let mut opts_tiny = make_default_opts("t2_b1 - t1_b1");
    opts_tiny.max_median_buffer_bytes = 8;
    let err = composite_temporal_windows_raster(
        &ctx,
        &opts_tiny,
        &windows_med,
        &urls,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        || TilerError::NotFound("empty".into()),
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // 5. Missing scene skipped if another scene in the same window succeeds.
    let urls_with_missing = vec![
        vec!["mem://bitemp/does_not_exist.tif".into(), u1.to_string()],
        vec![u2.to_string()],
    ];
    let comp = composite_temporal_windows_raster(
        &ctx,
        &opts_plain,
        &windows_first,
        &urls_with_missing,
        bbox,
        &CrsModel::WGS84,
        4,
        4,
        None,
        || TilerError::NotFound("empty".into()),
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .expect("missing scene should be skipped when fallback succeeds");
    assert!((comp.selected.values[0] - 10.0).abs() < 1e-4);
    assert_eq!(
        comp.failed_assets,
        vec!["t1:mem://bitemp/does_not_exist.tif"]
    );

    // 6. All scenes in a window fail to open -> surfaces error.
    let urls_all_missing = vec![
        vec!["mem://bitemp/does_not_exist.tif".into()],
        vec![u2.to_string()],
    ];
    assert!(
        composite_temporal_windows_raster(
            &ctx,
            &opts_plain,
            &windows_first,
            &urls_all_missing,
            bbox,
            &CrsModel::WGS84,
            4,
            4,
            None,
            || TilerError::NotFound("empty".into()),
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
        .is_err()
    );
}

#[tokio::test]
async fn issue_3015_temporal_native_window_errors_and_tolerance() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    let good = "mem://bitemp/good.tif";
    store.insert(good, make_const_wgs84_cog(8, 8, bbox, &[25.0], None));
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);
    let windows = [
        make_window("2024-02", Selection::First),
        make_window("2024-08", Selection::First),
    ];
    let query = async |catalog: &TemporalTestCatalog, tolerate, quality_expr| {
        let mut opts = make_default_opts("t2_b1 - t1_b1");
        opts.quality_expr = quality_expr;
        opts.tolerate_asset_failure = tolerate;
        composite_temporal_for_bbox(
            &ctx,
            catalog,
            &windows,
            &opts,
            bbox,
            0,
            None,
            None,
            |_| ResampleMode::Nearest,
            |_, _| {},
        )
        .await
    };
    let empty = TemporalTestCatalog::new(vec![]);
    assert!(matches!(query(&empty, false, None).await,
        Err(TilerError::NotFound(msg)) if msg == "no matching scenes in temporal windows"));
    assert!(matches!(query(&empty, false, Some("b1")).await,
        Err(TilerError::BadRequest(msg)) if msg.contains("quality_expr")));
    let scene = |uri: &str, date: &str| TimedScene {
        uri: uri.into(),
        bbox_3857: wgs84_bbox_to_3857(bbox),
        ts_ns: ts_ns(date),
    };
    let catalog = TemporalTestCatalog::new(vec![
        scene("mem://bitemp/missing.tif", "2024-02-01T00:00:00Z"),
        scene(good, "2024-02-02T00:00:00Z"),
        scene(good, "2024-08-01T00:00:00Z"),
    ]);
    assert!(matches!(
        query(&catalog, false, None).await,
        Err(TilerError::Io(_))
    ));
    let (_, w, h) = query(&catalog, true, None).await.unwrap();
    assert_eq!((w, h), (8, 8));
}

#[tokio::test]
async fn compute_temporal_mask_and_global_stats_native_end_to_end() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let bbox_3857 = wgs84_bbox_to_3857(bbox);
    let store = MemoryByteStore::new();
    let u1 = "mem://bitemp/stats_t1.tif";
    let u2 = "mem://bitemp/stats_t2.tif";
    store.insert(u1, make_const_wgs84_cog(8, 8, bbox, &[25.0], None));
    store.insert(u2, make_const_wgs84_cog(8, 8, bbox, &[75.0], None));
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let cat = TemporalTestCatalog::new(vec![
        TimedScene {
            uri: u1.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-02-01T00:00:00Z"),
        },
        TimedScene {
            uri: u2.into(),
            bbox_3857,
            ts_ns: ts_ns("2024-08-01T00:00:00Z"),
        },
    ]);
    let windows = vec![
        make_window("2024-02", Selection::First),
        make_window("2024-08", Selection::First),
    ];
    let opts = make_default_opts("t2_b1 - t1_b1");
    let stats_opts = StatsOptions::default();

    // Empty polygon mask returns empty stats without querying catalog.
    let (empty_stats, empty_assets, _) = compute_temporal_mask_stats_native(
        &ctx,
        &UnsupportedDatetimeCatalog,
        &windows,
        &opts,
        &PolygonMask::empty(),
        bbox,
        8,
        Some(4),
        Some(4),
        &stats_opts,
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .expect("empty mask returns empty stats");
    assert!(empty_assets.is_empty());
    assert_eq!(empty_stats["b1"]["count"].as_u64().unwrap(), 0);

    // Non-empty polygon mask computes zonal difference stats.
    let mask = square_mask(-10.0, 40.0, -9.0, 41.0);
    let (mask_stats, mask_assets, _) = compute_temporal_mask_stats_native(
        &ctx,
        &cat,
        &windows,
        &opts,
        &mask,
        bbox,
        8,
        Some(4),
        Some(4),
        &stats_opts,
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .expect("mask stats succeed");
    assert_eq!(mask_assets, vec![format!("t1:{u1}"), format!("t2:{u2}")]);
    assert!((mask_stats["b1"]["mean"].as_f64().unwrap() - 50.0).abs() < 1e-4);
    assert_eq!(mask_stats["b1"]["min"].as_f64().unwrap(), 50.0);
    assert_eq!(mask_stats["b1"]["max"].as_f64().unwrap(), 50.0);

    // Global stats over multi-part expression.
    let opts_multi = make_default_opts("t2_b1 - t1_b1; t2_b1 + t1_b1");
    let (global_stats, global_assets, _) = compute_temporal_global_stats_native(
        &ctx,
        &cat,
        &windows,
        &opts_multi,
        bbox,
        8,
        Some(4),
        Some(4),
        &stats_opts,
        |_| ResampleMode::Nearest,
        |_, _| {},
    )
    .await
    .expect("global stats succeed");
    assert_eq!(global_assets, vec![format!("t1:{u1}"), format!("t2:{u2}")]);
    assert!((global_stats["b1"]["mean"].as_f64().unwrap() - 50.0).abs() < 1e-4);
    assert!((global_stats["b2"]["mean"].as_f64().unwrap() - 100.0).abs() < 1e-4);
}

fn f64_le_bytes(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn raster_window_acc_admission_and_independent_limits() {
    let pixels = 2;
    let two_scene_held = Fold::<f64>::held_bytes(Selection::Median, 2, 2, pixels);
    let limits = WindowByteLimits {
        working: 1024 * 1024,
        held: two_scene_held,
    };
    let mut acc = RasterWindowAcc::new(Selection::Median, None, pixels, limits);
    let mut used = Vec::new();

    let s1 = f64_le_bytes(&[1.0, 2.0, 3.0, 4.0]); // 2 bands x 2 px
    let wrong_w = f64_le_bytes(&[9.0, 9.0]); // 1 band x 2 px
    assert!(
        !acc.push(&s1, 0.0, false)
            .unwrap()
            .record(&mut used, 0, "s1")
    );
    assert!(
        !acc.push(&wrong_w, 0.0, false)
            .unwrap()
            .record(&mut used, 0, "s_bad")
    );
    assert!(
        !acc.push(&s1, 0.0, false)
            .unwrap()
            .record(&mut used, 0, "s2")
    );
    assert!(matches!(
        acc.push(&s1, 0.0, false),
        Err(TilerError::BadRequest(_))
    ));
    assert_eq!(used, vec!["t1:s1", "t1:s2"]);

    let tight_work = WindowByteLimits {
        working: 0,
        held: 1024 * 1024,
    };
    let acc_pre = RasterWindowAcc::new(Selection::Mean, None, pixels, tight_work);
    assert!(matches!(
        acc_pre.check_planned_bands(2),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn temporal_window_missing_leading_epoch_infers_output_width() {
    // Raster: t1 empty, t2 LastBandHigh on 3 raw bands -> 2 output bands.
    let limits = WindowByteLimits {
        working: 1024 * 1024,
        held: 1024 * 1024,
    };
    let mut r_acc = RasterWindowAcc::new(Selection::LastBandHigh, None, 1, limits);
    r_acc
        .push(&f64_le_bytes(&[10.0, 20.0, 5.0]), 0.0, false)
        .unwrap();
    r_acc
        .push(&f64_le_bytes(&[30.0, 40.0, 9.0]), 0.0, false)
        .unwrap();
    let t2_sel = r_acc.finish().expect("t2 finished");
    assert_eq!(t2_sel.bands, 2);

    let (sel, _) = eval_temporal_window_planes(
        vec![
            None,
            Some(Selected {
                bands: t2_sel.bands,
                values: t2_sel.values.clone(),
            }),
        ],
        1,
        "where(isfinite(t1_b2), t1_b2, t2_b2); t2_b1",
        None,
        || TilerError::Empty,
    )
    .unwrap();
    assert_eq!(sel.values, vec![40.0, 30.0]);
    assert!(matches!(
        eval_temporal_window_planes(
            vec![None, Some(t2_sel)],
            1,
            "where(isfinite(t1_b3), t1_b3, t2_b1)",
            None,
            || TilerError::Empty,
        ),
        Err(TilerError::BadRequest(_))
    ));

    // Point: same width-changing selection + Intersection all-null -> NoContent.
    let mut p_acc = PointWindowAcc::new(Selection::LastBandHigh, None);
    p_acc.push(&[10.0, 20.0, 5.0], false, 0.0).unwrap();
    p_acc.push(&[30.0, 40.0, 9.0], false, 0.0).unwrap();
    let t2_pt = p_acc.finish().expect("t2 point finished");
    assert_eq!(t2_pt, vec![30.0, 40.0]);

    let (vals, _, _) = eval_temporal_window_point(
        vec![None, Some(t2_pt.clone())],
        "where(isfinite(t1_b2), t1_b2, t2_b2); t2_b1",
        None,
        EpochFootprintMode::Union,
    )
    .unwrap();
    assert_eq!(vals, vec![Value::from(40.0), Value::from(30.0)]);
    assert!(matches!(
        eval_temporal_window_point(
            vec![None, Some(t2_pt.clone())],
            "where(isfinite(t1_b3), t1_b3, t2_b1)",
            None,
            EpochFootprintMode::Union,
        ),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        eval_temporal_window_point(
            vec![None, Some(t2_pt)],
            "t2_b1 - t1_b1",
            None,
            EpochFootprintMode::Intersection,
        ),
        Err(TilerError::Empty)
    ));
}

#[test]
fn scene_error_tracker_temporal_window_precedence() {
    let bad = vec!["bad.tif".to_string()];
    let oob = vec!["oob.tif".to_string()];
    let ok = vec!["ok.tif".to_string()];

    // Unreadable scene + OOB observation still returns recorded error (!rendered_any).
    let mut t1 = SceneErrorTracker::default();
    t1.record_open_error(&bad, TilerError::NotFound("404".into()), true, false)
        .unwrap();
    assert!(
        t1.observe_render::<()>(Err(TilerError::NotFound("oob".into())), &oob, true)
            .unwrap()
            .is_none()
    );
    let mut failed = Vec::new();
    assert!(matches!(
        t1.finish_temporal_window(1, &mut failed),
        Err(TilerError::NotFound(_))
    ));
    assert!(failed.is_empty());

    // Unreadable scene + successful render commits window and prefixes failed label.
    let mut t2 = SceneErrorTracker::default();
    t2.record_open_error(&bad, TilerError::NotFound("404".into()), true, false)
        .unwrap();
    assert!(t2.observe_render(Ok(()), &ok, true).unwrap().is_some());
    t2.finish_temporal_window(1, &mut failed).unwrap();
    assert_eq!(failed, vec!["t2:bad.tif"]);
}

#[test]
fn all_nodata_scene_does_not_poison_last_band_score_incumbent() {
    for (method, worse, better) in [
        (Selection::LastBandLow, 5.0, 2.0),
        (Selection::LastBandHigh, -5.0, -2.0),
    ] {
        let mut acc = PointWindowAcc::new(method, None);
        acc.push(&[f64::NAN, f64::NAN], false, 0.0).unwrap();
        acc.push(&[10.0, worse], false, 0.0).unwrap();
        acc.push(&[20.0, better], false, 0.0).unwrap();
        assert_eq!(acc.finish(), Some(vec![20.0]), "method={method:?}");
    }
}
