use super::*;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::DemAlgorithm;
use cogzilla_raster::SpeckleAlgorithm;

use crate::stac::{StacAssetMeta, StacItem};

fn make_f32_cog(
    bands: usize,
    w: u32,
    h: u32,
    bbox: [f64; 4],
    epsg: u16,
    pixel_fn: impl Fn(usize, u32, u32) -> f32,
) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .epsg(epsg)
        .build_f32_fn(bands, pixel_fn)
}

fn make_stac_item(id: &str, bbox: Option<[f64; 4]>, asset_names: &[&str]) -> Arc<StacItem> {
    let mut assets = BTreeMap::new();
    for &name in asset_names {
        assets.insert(
            name.to_string(),
            StacAssetMeta::cog(format!("mem://stac_server_ops_item_{id}_{name}.tif")),
        );
    }
    Arc::new(StacItem {
        id: id.to_string(),
        bbox,
        geometry: None,
        assets,
        cube_data_variables: Vec::new(),
        renders: BTreeMap::new(),
        item_rpc: None,
        rpc_sidecar_href: None,
    })
}

fn rect_polygon(min_lon: f64, min_lat: f64, max_lon: f64, max_lat: f64) -> (PolygonMask, [f64; 4]) {
    PolygonMask::from_geojson(&json!({
        "type": "Polygon",
        "coordinates": [[
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat]
        ]]
    }))
    .expect("valid polygon geojson")
}

#[test]
fn is_single_band_fast_stats_classifies_styles() {
    let single = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    assert!(is_single_band_fast_stats(&single));

    let dem = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };
    assert!(is_single_band_fast_stats(&dem));

    let expr = RenderStyle::ExprVm {
        prog: ExprProgram::compile("b1 + 1").expect("compile"),
        rescale: (0.0, 1.0),
        colormap: ColormapName::Grayscale,
    };
    assert!(is_single_band_fast_stats(&expr));

    let speckle = RenderStyle::Speckle {
        bands_1based: vec![1],
        algorithm: SpeckleAlgorithm::Lee {
            window: 3,
            looks: 1.0,
            to_db: false,
        },
        post: None,
        rescale_min: [0.0; 3],
        rescale_max: [1.0; 3],
        colormap: ColormapName::Grayscale,
    };
    assert!(is_single_band_fast_stats(&speckle));

    let rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    assert!(!is_single_band_fast_stats(&rgb));
}

#[tokio::test]
async fn query_cog_point_json_in_bounds_oob_nan_and_nodata() {
    let store = MemoryByteStore::new();
    let uri = "mem://stac_server_ops_point_basic.tif";
    store.insert(
        uri,
        make_f32_cog(2, 8, 8, [-10.0, 40.0, -9.0, 41.0], 4326, |b, _x, _y| {
            if b == 0 { 42.0 } else { 100.0 }
        }),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.expect("open cog");
    let ortho = OrthoOptions::default();

    // In-bounds hit
    let pt = query_cog_point_json(&ctx, &cog, -9.5, 40.5, false, None, &ortho)
        .await
        .expect("in-bounds point");
    assert_eq!(pt["coordinates"], json!([-9.5, 40.5]));
    assert_eq!(pt["values"], json!([42.0, 100.0]));
    assert_eq!(pt["band_names"].as_array().map(Vec::len), Some(2));

    // Out-of-bounds returns NotFound
    let err = query_cog_point_json(&ctx, &cog, 20.0, 20.0, false, None, &ortho)
        .await
        .expect_err("oob should fail");
    assert!(matches!(err, TilerError::OutOfBounds(_)), "got {err:?}");

    // Non-finite longitude returns NotFound via normalize_geographic_lon
    let err_nan = query_cog_point_json(&ctx, &cog, f64::NAN, 40.5, false, None, &ortho)
        .await
        .expect_err("NaN lon should fail");
    assert!(
        matches!(err_nan, TilerError::OutOfBounds(_)),
        "got {err_nan:?}"
    );

    // nodata_override masks matching value to null
    let masked = query_cog_point_json(&ctx, &cog, -9.5, 40.5, false, Some(42.0), &ortho)
        .await
        .expect("nodata point");
    assert_eq!(masked["values"], json!([null, 100.0]));
}

#[tokio::test]
async fn fanout_stac_point_queries_preserves_order_and_footprint_modes() {
    let store = MemoryByteStore::new();
    let uri_a = "mem://stac_server_ops_fanout_pt_a.tif";
    let uri_b = "mem://stac_server_ops_fanout_pt_b.tif";
    store.insert(
        uri_a,
        make_f32_cog(1, 8, 8, [0.0, 0.0, 1.0, 1.0], 4326, |_, _, _| 11.0),
    );
    store.insert(
        uri_b,
        make_f32_cog(1, 8, 8, [0.5, 0.0, 1.5, 1.0], 4326, |_, _, _| 22.0),
    );
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let cog_a = ctx.open_cog(uri_a).await.expect("open a");
    let cog_b = ctx.open_cog(uri_b).await.expect("open b");
    let ortho = OrthoOptions::default();

    // Overlap point (0.75, 0.5) hits both in order [a, b]
    let both = fanout_stac_point_queries(
        &ctx,
        vec![
            NativeStacAsset::Cog(Arc::clone(&cog_a)),
            NativeStacAsset::Cog(Arc::clone(&cog_b)),
        ],
        (0.75, 0.5),
        (0.75, 0.5),
        false,
        None,
        &ortho,
        None,
    )
    .await
    .expect("both hit");
    assert_eq!(both.len(), 2);
    assert_eq!(both[0].as_ref().unwrap()["values"], json!([11.0]));
    assert_eq!(both[1].as_ref().unwrap()["values"], json!([22.0]));

    // Point (0.25, 0.5) hits only asset A:
    // Union tolerates missing asset B and returns [Some, None]
    let union_res = fanout_stac_point_queries(
        &ctx,
        vec![
            NativeStacAsset::Cog(Arc::clone(&cog_a)),
            NativeStacAsset::Cog(Arc::clone(&cog_b)),
        ],
        (0.25, 0.5),
        (0.25, 0.5),
        false,
        None,
        &ortho,
        Some(EpochFootprintMode::Union),
    )
    .await
    .expect("union tolerates partial miss");
    assert!(union_res[0].is_some());
    assert!(union_res[1].is_none());

    let single = fanout_stac_point_queries(
        &ctx,
        vec![
            NativeStacAsset::Cog(cog_a.clone()),
            NativeStacAsset::Cog(cog_b.clone()),
        ],
        (25000., 50000.),
        (0.25, 0.5),
        false,
        None,
        &ortho,
        None,
    )
    .await
    .unwrap();
    assert_eq!(single[0], union_res[0]);
    assert_eq!(
        single[1].as_ref().unwrap(),
        &serde_json::json!({
            "coordinates": [0.25, 0.5],
            "values": [null],
            "band_names": ["b1"],
            "band_descriptions": ["b1"],
        })
    );

    // Intersection fails on partial miss
    let inter_err = fanout_stac_point_queries(
        &ctx,
        vec![
            NativeStacAsset::Cog(Arc::clone(&cog_a)),
            NativeStacAsset::Cog(Arc::clone(&cog_b)),
        ],
        (0.25, 0.5),
        (0.25, 0.5),
        false,
        None,
        &ortho,
        Some(EpochFootprintMode::Intersection),
    )
    .await
    .expect_err("intersection rejects partial miss");
    assert!(matches!(inter_err, TilerError::OutOfBounds(_)));

    // Union fails when NO asset covers the point
    let all_miss = fanout_stac_point_queries(
        &ctx,
        vec![NativeStacAsset::Cog(cog_a), NativeStacAsset::Cog(cog_b)],
        (5.0, 5.0),
        (5.0, 5.0),
        false,
        None,
        &ortho,
        Some(EpochFootprintMode::Union),
    )
    .await
    .expect_err("union rejects total miss");
    assert!(matches!(all_miss, TilerError::OutOfBounds(_)));
}

#[test]
fn statistics_footprints_tolerate_roundoff_but_not_a_shift() {
    let bounds = [700000., 4249920., 700080., 4250000.];
    let mut other: [f64; 4] = bounds;
    other[2] = other[2].next_up();
    assert!(same_footprint(bounds, other));
    other[2] += 0.001;
    assert!(!same_footprint(bounds, other));
}

#[tokio::test]
async fn shared_grid_statistics_preserve_partial_asset_coverage() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://a.tif",
        make_f32_cog(1, 8, 8, [0., 0., 8., 8.], 4326, |_, _, _| 3.),
    );
    store.insert(
        "mem://b.tif",
        make_f32_cog(1, 4, 4, [4., 0., 12., 8.], 4326, |_, _, _| 7.),
    );
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let assets = vec![
        NativeStacAsset::Cog(ctx.open_cog("mem://a.tif").await.unwrap()),
        NativeStacAsset::Cog(ctx.open_cog("mem://b.tif").await.unwrap()),
    ];
    let plan = |assets: &[_]| {
        crate::stac::statistics::summary_native_grid(
            &ctx,
            assets,
            false,
            EpochFootprintMode::Union,
            None,
            &OrthoOptions::default(),
        )
        .unwrap()
    };
    let grid = plan(&assets);
    let reversed = plan(&[assets[1].clone(), assets[0].clone()]);
    assert_eq!(grid.bounds(), [0., 0., 12., 8.]);
    assert_eq!((grid.width, grid.height), (12, 8));
    assert_eq!(grid, reversed);
    let result = fanout_per_asset_stats_native(
        &ctx,
        assets,
        Some(&grid),
        &[(None, None), (None, None)],
        &StatsOptions::default(),
        1024,
        None,
        false,
        false,
        None,
        None,
        true,
    )
    .await
    .unwrap();
    for (entry, mean) in result.into_iter().zip([3., 7.]) {
        let stats = &entry.unwrap().1["b1"];
        assert_eq!(stats["count"].as_f64(), Some(64.));
        assert_eq!(stats["masked_pixels"].as_f64(), Some(32.));
        assert_eq!(stats["mean"].as_f64(), Some(mean));
    }
}

#[tokio::test]
async fn native_statistics_keep_empty_windows_masked_across_bands() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://bottom.tif",
        make_f32_cog(2, 8, 8, [0., 0., 8., 8.], 3857, |b, _, _| 3. + b as f32),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog("mem://bottom.tif").await.unwrap();
    let grid =
        cogzilla_tms::GeoBox::from_bbox([0., 0., 8., 4112.], CrsModel::WEB_MERCATOR, 8, 4112)
            .unwrap();
    let stats = crate::statistics::compute_cog_grid_statistics(
        &ctx,
        &cog,
        &grid,
        false,
        None,
        &StatsOptions::default(),
    )
    .await
    .unwrap();
    for (key, mean) in [("b1", 3.), ("b2", 4.)] {
        assert_eq!(stats[key]["mean"].as_f64(), Some(mean));
        assert_eq!(stats[key]["count"].as_f64(), Some(64.));
        assert_eq!(stats[key]["masked_pixels"].as_f64(), Some(4104. * 8.));
    }
}

#[tokio::test]
async fn fanout_per_asset_stats_native_handles_bidx_expr_and_spatial_rejection() {
    let store = MemoryByteStore::new();
    let uri_a = "mem://stac_server_ops_per_asset_a.tif";
    let uri_b = "mem://stac_server_ops_per_asset_b.tif";
    store.insert(
        uri_a,
        make_f32_cog(2, 8, 8, [0.0, 0.0, 1.0, 1.0], 4326, |b, _, _| {
            if b == 0 { 10.0 } else { 30.0 }
        }),
    );
    store.insert(
        uri_b,
        make_f32_cog(1, 8, 8, [0.0, 0.0, 1.0, 1.0], 4326, |_, _, _| 5.0),
    );
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let cog_a = ctx.open_cog(uri_a).await.expect("open a");
    let cog_b = ctx.open_cog(uri_b).await.expect("open b");
    let opts = StatsOptions::default();

    // Asset A selects band 2; Asset B evaluates expression b1 * 4
    let res = fanout_per_asset_stats_native(
        &ctx,
        vec![
            NativeStacAsset::Cog(Arc::clone(&cog_a)),
            NativeStacAsset::Cog(Arc::clone(&cog_b)),
        ],
        None,
        &[(None, Some(vec![2])), (Some("b1 * 4".into()), None)],
        &opts,
        64,
        None,
        false,
        false,
        None,
        None,
        true,
    )
    .await
    .expect("per-asset stats");
    assert_eq!(res.len(), 2);
    let (nb_a, st_a) = res[0].as_ref().expect("asset a stats");
    assert_eq!(*nb_a, 2);
    assert_eq!(st_a["b2"]["mean"].as_f64(), Some(30.0));
    let (nb_b, st_b) = res[1].as_ref().expect("asset b stats");
    assert_eq!(*nb_b, 1);
    assert_eq!(st_b["b1"]["mean"].as_f64(), Some(20.0));

    // Spatial operator rejected when reject_spatial_own_expr = true
    let spatial_err = fanout_per_asset_stats_native(
        &ctx,
        vec![NativeStacAsset::Cog(Arc::clone(&cog_b))],
        None,
        &[(Some("focal_mean(b1, 3)".into()), None)],
        &opts,
        64,
        None,
        false,
        false,
        None,
        None,
        true,
    )
    .await
    .expect_err("spatial expr should be rejected");
    assert!(
        matches!(spatial_err, TilerError::BadRequest(_)),
        "got {spatial_err:?}"
    );

    // Syntax error rejected with BadRequest
    let syntax_err = fanout_per_asset_stats_native(
        &ctx,
        vec![NativeStacAsset::Cog(cog_b)],
        None,
        &[(Some("b1 + *".into()), None)],
        &opts,
        64,
        None,
        false,
        false,
        None,
        None,
        false,
    )
    .await
    .expect_err("invalid expr should fail");
    assert!(matches!(syntax_err, TilerError::BadRequest(_)));
}

#[tokio::test]
async fn asset_and_epoch_tile_intersection_checks() {
    let store = MemoryByteStore::new();
    let uri_1 = "mem://stac_server_ops_tile_check_1.tif";
    let uri_2 = "mem://stac_server_ops_tile_check_2.tif";
    store.insert(
        uri_1,
        make_f32_cog(1, 8, 8, [0.0, 0.0, 2.0, 2.0], 4326, |_, _, _| 1.0),
    );
    store.insert(
        uri_2,
        make_f32_cog(1, 8, 8, [1.5, 0.0, 3.5, 2.0], 4326, |_, _, _| 2.0),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let a1 = NativeStacAsset::Cog(ctx.open_cog(uri_1).await.expect("open 1"));
    let a2 = NativeStacAsset::Cog(ctx.open_cog(uri_2).await.expect("open 2"));
    let ortho = OrthoOptions::default();

    let hit_only_1 = StacTileCheck {
        dst_crs: &CrsModel::WGS84,
        tile_bbox: [0.1, 0.1, 0.5, 0.5],
        ortho: &ortho,
    };
    let hit_both = StacTileCheck {
        dst_crs: &CrsModel::WGS84,
        tile_bbox: [1.6, 0.1, 1.9, 0.9],
        ortho: &ortho,
    };
    let hit_none = StacTileCheck {
        dst_crs: &CrsModel::WGS84,
        tile_bbox: [10.0, 10.0, 11.0, 11.0],
        ortho: &ortho,
    };

    assert!(asset_intersects_tile_native(&ctx, &a1, &hit_only_1).unwrap());
    assert!(!asset_intersects_tile_native(&ctx, &a2, &hit_only_1).unwrap());

    let assets = [a1, a2];
    let slot_epochs = [1usize, 2usize];
    let refs = [1usize, 2usize];

    assert!(
        check_epochs_intersect_tile_native(
            &ctx,
            &assets,
            &slot_epochs,
            &refs,
            EpochFootprintMode::Union,
            &hit_only_1
        )
        .unwrap()
    );
    assert!(
        !check_epochs_intersect_tile_native(
            &ctx,
            &assets,
            &slot_epochs,
            &refs,
            EpochFootprintMode::Intersection,
            &hit_only_1
        )
        .unwrap()
    );
    assert!(
        check_epochs_intersect_tile_native(
            &ctx,
            &assets,
            &slot_epochs,
            &refs,
            EpochFootprintMode::Intersection,
            &hit_both
        )
        .unwrap()
    );
    assert!(
        !check_epochs_intersect_tile_native(
            &ctx,
            &assets,
            &slot_epochs,
            &refs,
            EpochFootprintMode::Union,
            &hit_none
        )
        .unwrap()
    );
    // Empty referenced_epochs cannot satisfy Intersection
    assert!(
        !check_epochs_intersect_tile_native(
            &ctx,
            &assets,
            &slot_epochs,
            &[],
            EpochFootprintMode::Intersection,
            &hit_both
        )
        .unwrap()
    );
}

#[tokio::test]
async fn eval_compiled_expr_stats_native_fast_and_general_paths() {
    let store = MemoryByteStore::new();
    let uri_a = "mem://stac_server_ops_expr_stats_a.tif";
    let uri_b = "mem://stac_server_ops_expr_stats_b.tif";
    let bbox = [0.0, 0.0, 1.0, 1.0];
    store.insert(uri_a, make_f32_cog(1, 8, 8, bbox, 4326, |_, _, _| 10.0));
    store.insert(uri_b, make_f32_cog(1, 8, 8, bbox, 4326, |_, _, _| 30.0));
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let assets = [
        NativeStacAsset::Cog(ctx.open_cog(uri_a).await.expect("open a")),
        NativeStacAsset::Cog(ctx.open_cog(uri_b).await.expect("open b")),
    ];
    let stats_opts = StatsOptions::default();

    let plan = |multi, dst| {
        crate::stac::statistics::summary_native_grid(
            &ctx,
            &assets,
            multi,
            EpochFootprintMode::Intersection,
            dst,
            &OrthoOptions::default(),
        )
    };
    let grid = plan(false, None);
    assert!(
        grid.is_none(),
        "same-grid expressions must use native preview"
    );
    assert!(plan(true, None).is_some());
    assert!(plan(false, Some(&CrsModel::WEB_MERCATOR)).is_some());

    // Fast native-preview path (native_preview=true, slot_bands=None)
    let compiled_fast = vec![
        (
            "sum".to_string(),
            ExprProgram::compile("b1 + b2").expect("compile"),
        ),
        (
            "diff".to_string(),
            ExprProgram::compile("b2 - b1").expect("compile"),
        ),
    ];
    let fast = eval_compiled_expr_stats_native(
        &ctx,
        &assets,
        None,
        compiled_fast,
        bbox,
        &CrsModel::WGS84,
        grid.is_none(),
        8,
        8,
        ResampleMode::Nearest,
        None,
        false,
        &stats_opts,
        |_| {},
    )
    .await
    .expect("fast expr stats");
    assert_eq!(fast["b1"]["mean"].as_f64(), Some(40.0));
    assert_eq!(fast["b2"]["mean"].as_f64(), Some(20.0));

    // General path (native_preview=false, explicit slot_bands)
    let compiled_gen = vec![(
        "scaled".to_string(),
        ExprProgram::compile("b1 * 3 + b2").expect("compile"),
    )];
    let general = eval_compiled_expr_stats_native(
        &ctx,
        &assets,
        Some(&[1, 1]),
        compiled_gen,
        bbox,
        &CrsModel::WGS84,
        false,
        8,
        8,
        ResampleMode::Nearest,
        None,
        false,
        &stats_opts,
        |_| {},
    )
    .await
    .expect("general expr stats");
    assert_eq!(general["b1"]["mean"].as_f64(), Some(60.0));
}

#[tokio::test]
async fn eval_post_dem_polygon_stats_native_empty_fast_and_fallback() {
    let store = MemoryByteStore::new();
    let uri = "mem://stac_server_ops_dem_poly.tif";
    let bbox = [0.0, 0.0, 1.0, 1.0];
    // Linear ramp along x so slope is strictly positive and deterministic
    store.insert(
        uri,
        make_f32_cog(1, 16, 16, bbox, 4326, |_, x, y| {
            (x as f32) * 100.0 + (y as f32) * 50.0
        }),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.expect("open dem");
    let assets = [NativeStacAsset::Cog(Arc::clone(&cog))];
    let cogs = [Arc::clone(&cog)];
    let style = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };
    let stats_opts = StatsOptions::default();
    let ortho = OrthoOptions::default();

    // 1. Empty polygon mask returns empty stats map
    let empty_mask = PolygonMask::empty();
    let empty_res = eval_post_dem_polygon_stats_native(
        &ctx,
        &assets,
        &PostDemPolygonStatsParams {
            cogs_opt: Some(&cogs),
            dem_slots: None,
            bands: &style,
            alg_name: "slope",
            mask: &empty_mask,
            poly_bbox: bbox,
            max_size: 32,
            width: Some(8),
            height: Some(8),
            resample: ResampleMode::Nearest,
            nodata: None,
            unscale: false,
            stats_opts: &stats_opts,
            ortho: &ortho,
        },
    )
    .await
    .expect("empty mask");
    assert_eq!(empty_res["b1"]["count"].as_u64(), Some(0));

    // 2. Fast path (cogs_opt = Some, dem_slots = None, single-band Dem)
    let (mask, poly_bbox) = rect_polygon(0.2, 0.2, 0.8, 0.8);
    let fast_res = eval_post_dem_polygon_stats_native(
        &ctx,
        &assets,
        &PostDemPolygonStatsParams {
            cogs_opt: Some(&cogs),
            dem_slots: None,
            bands: &style,
            alg_name: "slope",
            mask: &mask,
            poly_bbox,
            max_size: 32,
            width: Some(12),
            height: Some(12),
            resample: ResampleMode::Nearest,
            nodata: None,
            unscale: false,
            stats_opts: &stats_opts,
            ortho: &ortho,
        },
    )
    .await
    .expect("fast dem poly stats");
    assert!(fast_res["b1"]["count"].as_u64().unwrap_or(0) > 0);
    assert!(fast_res["b1"]["mean"].as_f64().unwrap_or(0.0) > 0.0);

    // 3. Fallback path (cogs_opt = None, explicit dem_slots)
    let fallback_res = eval_post_dem_polygon_stats_native(
        &ctx,
        &assets,
        &PostDemPolygonStatsParams {
            cogs_opt: None,
            dem_slots: Some(&[1]),
            bands: &style,
            alg_name: "slope",
            mask: &mask,
            poly_bbox,
            max_size: 32,
            width: Some(12),
            height: Some(12),
            resample: ResampleMode::Nearest,
            nodata: None,
            unscale: false,
            stats_opts: &stats_opts,
            ortho: &ortho,
        },
    )
    .await
    .expect("fallback dem poly stats");
    assert!(fallback_res["b1"]["count"].as_u64().unwrap_or(0) > 0);
}

#[tokio::test]
async fn eval_post_expr_polygon_stats_native_empty_exact_and_explicit_dims() {
    let store = MemoryByteStore::new();
    let uri_a = "mem://stac_server_ops_expr_poly_a.tif";
    let uri_b = "mem://stac_server_ops_expr_poly_b.tif";
    let bbox = [0.0, 0.0, 1.0, 1.0];
    store.insert(uri_a, make_f32_cog(1, 16, 16, bbox, 4326, |_, _, _| 10.0));
    store.insert(uri_b, make_f32_cog(1, 16, 16, bbox, 4326, |_, _, _| 5.0));
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog_a = ctx.open_cog(uri_a).await.expect("open a");
    let cog_b = ctx.open_cog(uri_b).await.expect("open b");
    let assets = [
        NativeStacAsset::Cog(Arc::clone(&cog_a)),
        NativeStacAsset::Cog(Arc::clone(&cog_b)),
    ];
    let cogs = [cog_a, cog_b];
    let stats_opts = StatsOptions::default();
    let ortho = OrthoOptions::default();

    // 1. Empty polygon mask returns empty_expr_stats_map
    let empty_mask = PolygonMask::empty();
    let empty_res = eval_post_expr_polygon_stats_native(
        &ctx,
        &assets,
        vec![("b1 + b2".into(), ExprProgram::compile("b1 + b2").unwrap())],
        &PostExprPolygonStatsParams {
            cogs_opt: Some(&cogs),
            slots: None,
            mask: &empty_mask,
            poly_bbox: bbox,
            dst_crs: None,
            coord_crs: None,
            max_size: 32,
            width: None,
            height: None,
            resample: ResampleMode::Nearest,
            nodata: None,
            unscale: false,
            stats_opts: &stats_opts,
            ortho: &ortho,
        },
        |_| {},
    )
    .await
    .expect("empty expr poly");
    assert_eq!(empty_res["b1"]["count"].as_u64(), Some(0));

    // 2. Native-grid exact path (width=None, height=None, cogs_opt=Some)
    let (mask, poly_bbox) = rect_polygon(0.25, 0.25, 0.75, 0.75);
    let exact_res = eval_post_expr_polygon_stats_native(
        &ctx,
        &assets,
        vec![("b1 + b2".into(), ExprProgram::compile("b1 + b2").unwrap())],
        &PostExprPolygonStatsParams {
            cogs_opt: Some(&cogs),
            slots: None,
            mask: &mask,
            poly_bbox,
            dst_crs: None,
            coord_crs: None,
            max_size: 32,
            width: None,
            height: None,
            resample: ResampleMode::Nearest,
            nodata: None,
            unscale: false,
            stats_opts: &stats_opts,
            ortho: &ortho,
        },
        |_| {},
    )
    .await
    .expect("exact expr poly");
    assert!(exact_res["b1"]["count"].as_f64().unwrap_or(0.0) > 0.0);
    assert!((exact_res["b1"]["mean"].as_f64().unwrap() - 15.0).abs() < 1e-6);

    // 3. Explicit width/height fallback path with dst_crs = Geographic
    let grid_res = eval_post_expr_polygon_stats_native(
        &ctx,
        &assets,
        vec![("b1 - b2".into(), ExprProgram::compile("b1 - b2").unwrap())],
        &PostExprPolygonStatsParams {
            cogs_opt: Some(&cogs),
            slots: Some(&[1, 1]),
            mask: &mask,
            poly_bbox,
            dst_crs: Some(&CrsModel::WGS84),
            coord_crs: None,
            max_size: 32,
            width: Some(8),
            height: Some(8),
            resample: ResampleMode::Nearest,
            nodata: None,
            unscale: false,
            stats_opts: &stats_opts,
            ortho: &ortho,
        },
        |_| {},
    )
    .await
    .expect("explicit grid expr poly");
    assert!(grid_res["b1"]["count"].as_f64().unwrap_or(0.0) > 0.0);
    assert!((grid_res["b1"]["mean"].as_f64().unwrap() - 5.0).abs() < 1e-6);
}

#[tokio::test]
async fn union_native_assets_bounds_and_compute_epochs_wgs84_bounds() {
    let store = MemoryByteStore::new();
    let uri_1 = "mem://stac_server_ops_bounds_1.tif";
    let uri_2 = "mem://stac_server_ops_bounds_2.tif";
    store.insert(
        uri_1,
        make_f32_cog(1, 8, 8, [0.0, 10.0, 2.0, 12.0], 4326, |_, _, _| 1.0),
    );
    store.insert(
        uri_2,
        make_f32_cog(1, 8, 8, [1.0, 11.0, 4.0, 15.0], 4326, |_, _, _| 2.0),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let a1 = NativeStacAsset::Cog(ctx.open_cog(uri_1).await.expect("open 1"));
    let a2 = NativeStacAsset::Cog(ctx.open_cog(uri_2).await.expect("open 2"));
    let ortho = OrthoOptions::default();

    // Empty slice fails
    let empty_assets: [NativeStacAsset<MemoryByteStore>; 0] = [];
    assert!(matches!(
        union_native_assets_bounds(&ctx, &empty_assets, &ortho),
        Err(TilerError::BadRequest(_))
    ));

    // Union of two assets
    let u = union_native_assets_bounds(&ctx, &[a1.clone(), a2.clone()], &ortho).expect("union");
    assert_eq!(u, [0.0, 10.0, 4.0, 15.0]);

    // compute_epochs_wgs84_bounds_native: empty items fails
    let empty_err = compute_epochs_wgs84_bounds_native(
        &ctx,
        &[],
        None,
        &[],
        &[],
        &[],
        None,
        &[],
        &ortho,
        |_, _| async { Ok(vec![]) },
    )
    .await
    .expect_err("empty items");
    assert!(matches!(empty_err, TilerError::BadRequest(_)));

    // Single item with top-level bbox does NOT invoke resolver
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_c = Arc::clone(&calls);
    let item_with_bbox = make_stac_item("single", Some([-5.0, 20.0, -4.0, 21.0]), &["red"]);
    let b_single = compute_epochs_wgs84_bounds_native(
        &ctx,
        &[item_with_bbox],
        None,
        &[],
        &[],
        &[],
        None,
        &[],
        &ortho,
        move |_, _| {
            let c = Arc::clone(&calls_c);
            async move {
                c.fetch_add(1, Ordering::SeqCst);
                Ok(vec![])
            }
        },
    )
    .await
    .expect("single bbox");
    assert_eq!(b_single, [-5.0, 20.0, -4.0, 21.0]);
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    // Single item without bbox resolves lazily
    let item_no_bbox = make_stac_item("lazy", None, &["red"]);
    let a1_c = a1.clone();
    let b_lazy = compute_epochs_wgs84_bounds_native(
        &ctx,
        &[item_no_bbox],
        None,
        &[],
        &[],
        &[],
        None,
        &[],
        &ortho,
        move |_, names| {
            let asset = a1_c.clone();
            async move {
                assert_eq!(names, vec!["red".to_string()]);
                Ok(vec![asset])
            }
        },
    )
    .await
    .expect("lazy single");
    assert_eq!(b_lazy, [0.0, 10.0, 2.0, 12.0]);

    // Multi-epoch: Intersection vs Union, with epoch 2 falling back to pre_resolved
    let ep1 = make_stac_item("ep1", Some([0.0, 10.0, 2.0, 12.0]), &["red"]);
    let ep2 = make_stac_item("ep2", None, &["red"]);
    let pre_assets = [a1.clone(), a2.clone()];
    let slot_epochs = [1usize, 2usize];
    let refs = [1usize, 2usize];

    let inter = compute_epochs_wgs84_bounds_native(
        &ctx,
        &[Arc::clone(&ep1), Arc::clone(&ep2)],
        Some((
            &pre_assets,
            &slot_epochs,
            &refs,
            EpochFootprintMode::Intersection,
        )),
        &[],
        &[],
        &[],
        None,
        &[],
        &ortho,
        |_, _| async { Ok(vec![]) },
    )
    .await
    .expect("multi-epoch intersection");
    assert_eq!(inter, [1.0, 11.0, 2.0, 12.0]);

    let uni = compute_epochs_wgs84_bounds_native(
        &ctx,
        &[ep1, ep2],
        Some((&pre_assets, &slot_epochs, &refs, EpochFootprintMode::Union)),
        &[],
        &[],
        &[],
        None,
        &[],
        &ortho,
        |_, _| async { Ok(vec![]) },
    )
    .await
    .expect("multi-epoch union");
    assert_eq!(uni, [0.0, 10.0, 4.0, 15.0]);
}

#[tokio::test]
async fn strict_vs_preview_bounds_union_error_and_partial_success() {
    let store = MemoryByteStore::new();
    let good_uri = "mem://stac_server_ops_bounds_good.tif";
    let bad_uri = "mem://stac_server_ops_bounds_bad_crs.tif";
    store.insert(
        good_uri,
        make_f32_cog(1, 8, 8, [2.0, 10.0, 5.0, 14.0], 4326, |_, _, _| 1.0),
    );
    // Unsupported EPSG forces `wgs84_bounds_with_ortho` to return `Err`.
    store.insert(
        bad_uri,
        make_f32_cog(1, 8, 8, [0.0, 0.0, 1.0, 1.0], 65535, |_, _, _| 1.0),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let good = NativeStacAsset::Cog(ctx.open_cog(good_uri).await.expect("open good"));
    let bad = NativeStacAsset::Cog(ctx.open_cog(bad_uri).await.expect("open bad"));
    let ortho = OrthoOptions::default();

    // Strict union propagates the first asset error.
    assert!(union_native_assets_bounds(&ctx, &[bad.clone(), good.clone()], &ortho).is_err());

    // Preview union skips individual asset errors and returns the union of remaining assets.
    assert_eq!(
        crate::stac::tile_helpers::union_assets_wgs84_bounds(&ctx, &[bad, good]),
        Some([2.0, 10.0, 5.0, 14.0])
    );
    let empty_assets: [NativeStacAsset<MemoryByteStore>; 0] = [];
    assert_eq!(
        crate::stac::tile_helpers::union_assets_wgs84_bounds(&ctx, &empty_assets),
        None
    );

    let mut non_finite = BoundsUnionAccumulator::new();
    non_finite.include([f64::INFINITY, 0.0, 1.0, 1.0]);
    assert_eq!(non_finite.finish(), None);
    let calls = AtomicUsize::new(0);
    let prog = ExprProgram::compile("b1 + 1").expect("compile");
    let _ = build_expr_stats_style(prog.clone(), false, &|_| {
        calls.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let _ = build_expr_stats_style(prog, true, &|_| {
        calls.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn semicolon_cog_stac_statistics_and_points_share_input_mask() {
    let store = MemoryByteStore::new();
    let uri = "mem://semicolon.tif";
    let bbox = [0., 0., 2., 2.];
    store.insert(
        uri,
        cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 2)
            .bounds(bbox)
            .epsg(4326)
            .nodata(Some(0.))
            .build_typed_f64(
                cogzilla_raster::SampleType::Uint16,
                2,
                &[0., 0., 4., 6., 10., 20., 30., 40.],
            ),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.unwrap();
    let compiled: Vec<_> = ["b1", "b2"]
        .into_iter()
        .map(|s| (s.to_string(), ExprProgram::compile(s).unwrap()))
        .collect();
    let opts = StatsOptions {
        expressions: Some(ExprProgram::unwrap_all(compiled.clone())),
        ..Default::default()
    };
    let stats =
        crate::statistics::compute_statistics_with_options(&ctx, &cog, 0, None, false, None, &opts)
            .await
            .unwrap();
    let check = |s: Value| {
        for (key, mean) in [("b1", 5.), ("b2", 35.)] {
            assert_eq!(s[key]["count"].as_f64(), Some(2.), "{s}");
            assert_eq!(s[key]["mean"].as_f64(), Some(mean));
        }
    };
    check(stats);
    for native in [true, false] {
        let asset = NativeStacAsset::Cog(cog.clone());
        let assets = if native {
            vec![asset]
        } else {
            vec![asset.clone(), asset]
        };
        check(
            eval_compiled_expr_stats_native(
                &ctx,
                &assets,
                (!native).then_some(&[1, 2][..]),
                compiled.clone(),
                bbox,
                &CrsModel::WGS84,
                native,
                2,
                2,
                ResampleMode::Nearest,
                None,
                false,
                &StatsOptions::default(),
                |_| {},
            )
            .await
            .unwrap(),
        );
    }
    for (lat, expected) in [(1.5, json!([null, null])), (0.5, json!([4.0, 30.0]))] {
        let mut pt =
            query_cog_point_json(&ctx, &cog, 0.5, lat, false, None, &OrthoOptions::default())
                .await
                .unwrap();
        let stac = crate::stac::server_helpers::assemble_multi_epoch_stac_point(
            &[None],
            &[2],
            vec![Some(pt.clone())],
            &["b1".into(), "b2".into()],
            Some("b1;b2"),
            false,
            &[],
            (0.5, lat),
        )
        .unwrap();
        crate::stac::server_helpers::apply_point_filters(&mut pt, Some("b1;b2"), &[]).unwrap();
        assert_eq!(pt["values"], expected);
        assert_eq!(stac["values"], expected);
    }
}
