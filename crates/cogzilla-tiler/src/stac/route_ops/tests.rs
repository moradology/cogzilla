use super::*;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, DemAlgorithm};

use cogzilla_tiff::RpcCoeffs;

use serde_json::json;

use crate::stac::{
    AssetSpec, BoundedStacCache, MAX_STAC_EPOCHS, StacAssetMeta, StacItem,
    native_assets::NativeResolvedAssets, plan_multi_epoch_stac,
};

#[test]
fn preview_zero_max_size_keeps_native_grid_and_explicit_dimensions() {
    assert_eq!(preview_scaled_dims(2048, 8, 0, None, None), (2048, 8));
    assert_eq!(preview_scaled_dims(8192, 512, 0, None, None), (4096, 256));
    assert_eq!(preview_scaled_dims(20, 10, 0, Some(6), None), (6, 3));
    assert_eq!(preview_scaled_dims(20, 10, 0, None, Some(4)), (8, 4));
}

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

fn make_stac_item(
    id: &str,
    bbox: Option<[f64; 4]>,
    geometry: Option<Value>,
    asset_names: &[&str],
) -> Arc<StacItem> {
    let mut assets = BTreeMap::new();
    for &name in asset_names {
        assets.insert(
            name.to_string(),
            StacAssetMeta::cog(format!("mem://route_ops_{id}_{name}.tif")),
        );
    }
    Arc::new(StacItem {
        id: id.to_string(),
        bbox,
        geometry,
        assets,
        cube_data_variables: Vec::new(),
        renders: BTreeMap::new(),
        item_rpc: None,
        rpc_sidecar_href: None,
    })
}

fn sample_rpc() -> RpcCoeffs {
    let mut line_num_coeff = [0.0; 20];
    let mut line_den_coeff = [0.0; 20];
    let mut samp_num_coeff = [0.0; 20];
    let mut samp_den_coeff = [0.0; 20];
    line_den_coeff[0] = 1.0;
    samp_den_coeff[0] = 1.0;
    line_num_coeff[1] = -1.0;
    samp_num_coeff[2] = 1.0;
    RpcCoeffs {
        err_bias: 0.0,
        err_rand: 0.0,
        line_off: 4.0,
        samp_off: 4.0,
        lat_off: 40.5,
        long_off: -9.5,
        height_off: 100.0,
        line_scale: 4.0,
        samp_scale: 4.0,
        lat_scale: 0.5,
        long_scale: 0.5,
        height_scale: 500.0,
        line_num_coeff,
        line_den_coeff,
        samp_num_coeff,
        samp_den_coeff,
        pixel_is_area: true,
    }
}

fn clone_cog_with_index(
    base: &OpenedCog,
    id: u64,
    mutate: impl FnOnce(&mut cogzilla_tiff::CogIndex),
) -> Arc<OpenedCog> {
    let mut idx = (*base.index).clone();
    mutate(&mut idx);
    Arc::new(OpenedCog::from_index(
        id,
        format!("{}_mut_{id}", base.uri),
        idx,
    ))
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

// -------------------------------------------------------------------------
// choose_stac_preview_plan
// -------------------------------------------------------------------------

#[tokio::test]
async fn choose_stac_preview_plan_explicit_dst_crs_and_dims() {
    let store = MemoryByteStore::new();
    let uri = "mem://preview_dst_crs.tif";
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    store.insert(uri, make_f32_cog(1, 32, 16, bbox, 4326, |_, _, _| 1.0));
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.expect("open cog");
    let asset = NativeStacAsset::Cog(cog);
    let assets = vec![asset.clone()];
    let ortho = OrthoOptions::default();

    // Without explicit_dims: invokes resolve_dst_dims with reprojected bbox.
    let called = AtomicBool::new(false);
    let dst = (CrsModel::WEB_MERCATOR, 3857u16);
    let plan = choose_stac_preview_plan(
        &ctx,
        &assets,
        &asset,
        bbox,
        false,
        EpochFootprintMode::Intersection,
        Some(&dst),
        None,
        512,
        None,
        None,
        "image/png",
        &ortho,
        |crs, dst_bbox| {
            called.store(true, Ordering::SeqCst);
            assert_eq!(*crs, CrsModel::WEB_MERCATOR);
            assert!(dst_bbox[0] < -1_000_000.0 && dst_bbox[2] > dst_bbox[0]);
            (128, 96)
        },
    )
    .expect("plan with dst_crs");
    assert!(called.load(Ordering::SeqCst));
    assert!(!plan.native_preview);
    assert!(plan.use_primary_resample);
    assert!(!plan.use_default_ortho);
    assert_eq!(plan.out_epsg, 3857);
    assert_eq!((plan.out_w, plan.out_h), (128, 96));
    assert_eq!(plan.render_bbox, plan.out_bbox);

    // With explicit_dims: skips resolve_dst_dims and uses explicit dimensions.
    let plan_explicit = choose_stac_preview_plan(
        &ctx,
        &assets,
        &asset,
        bbox,
        false,
        EpochFootprintMode::Intersection,
        Some(&dst),
        Some((64, 48)),
        512,
        None,
        None,
        "image/png",
        &ortho,
        |_, _| panic!("resolve_dst_dims should not be called when explicit_dims is Some"),
    )
    .expect("plan with explicit dims");
    assert_eq!((plan_explicit.out_w, plan_explicit.out_h), (64, 48));
    assert_eq!(plan_explicit.out_epsg, 3857);
    assert!(!plan_explicit.native_preview);
}

#[tokio::test]
async fn shared_grid_uses_native_footprints_and_finest_spacing_per_axis() {
    let store = MemoryByteStore::new();
    // Neither asset alone supplies both finest axes (10 x 10 m).
    for (uri, w, h, x) in [
        ("mem://a.tif", 8, 4, 700000.),
        ("mem://b.tif", 4, 8, 700040.),
    ] {
        store.insert(
            uri,
            make_f32_cog(
                1,
                w,
                h,
                [x, 4249920., x + 80., 4250000.],
                32614,
                |_, _, _| 1.,
            ),
        );
    }
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let mut assets = [
        NativeStacAsset::Cog(ctx.open_cog("mem://a.tif").await.unwrap()),
        NativeStacAsset::Cog(ctx.open_cog("mem://b.tif").await.unwrap()),
    ];
    for _ in 0..2 {
        for (mode, left, right, width) in [
            (EpochFootprintMode::Union, 700000., 700120., 12),
            (EpochFootprintMode::Intersection, 700040., 700080., 4),
        ] {
            let grid = shared_native_grid(&ctx, &assets, mode, &OrthoOptions::default()).unwrap();
            assert_eq!(grid.crs, CrsModel::from_epsg(32614).unwrap());
            assert_eq!(grid.bounds(), [left, 4249920., right, 4250000.]);
            assert_eq!((grid.width, grid.height), (width, 8));
            assert_eq!(
                shared_grid_window_dims(
                    &grid,
                    &grid.crs,
                    grid.bounds_wgs84(),
                    [700040., 4249930., 700070., 4249990.],
                    1024,
                    None,
                    None
                ),
                (3, 6)
            );
        }
        assets.reverse();
    }
}

#[tokio::test]
async fn choose_stac_preview_plan_multi_epoch_projected_geographic_and_same_grid() {
    let store = MemoryByteStore::new();
    let uri_proj = "mem://preview_me_proj.tif";
    let proj_bbox = [0.0, 0.0, 100_000.0, 50_000.0];
    store.insert(
        uri_proj,
        make_f32_cog(1, 32, 16, proj_bbox, 3857, |_, _, _| 1.0),
    );
    let uri_geo_a = "mem://preview_me_geo_a.tif";
    let uri_geo_b = "mem://preview_me_geo_b.tif";
    let geo_bbox = [-10.0, 40.0, -8.0, 41.0];
    store.insert(
        uri_geo_a,
        make_f32_cog(1, 32, 16, geo_bbox, 4326, |_, _, _| 1.0),
    );
    store.insert(
        uri_geo_b,
        make_f32_cog(1, 16, 16, geo_bbox, 4326, |_, _, _| 2.0),
    );

    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog_proj = ctx.open_cog(uri_proj).await.expect("open proj");
    let cog_geo_a = ctx.open_cog(uri_geo_a).await.expect("open geo a");
    let cog_geo_b = ctx.open_cog(uri_geo_b).await.expect("open geo b");
    let ortho = OrthoOptions::default();

    // Multi-epoch with Union on projected EPSG:3857 COG preserves projected CRS.
    let asset_proj = NativeStacAsset::Cog(cog_proj);
    let wgs_bbox = mercator_bbox_to_wgs84(proj_bbox);
    let plan_union = choose_stac_preview_plan(
        &ctx,
        &[asset_proj.clone(), asset_proj.clone()],
        &asset_proj,
        wgs_bbox,
        true,
        EpochFootprintMode::Union,
        None,
        None,
        256,
        None,
        None,
        "image/png",
        &ortho,
        |_, _| unreachable!(),
    )
    .expect("multi-epoch union projected");
    assert!(!plan_union.native_preview);
    assert!(plan_union.use_primary_resample);
    assert!(plan_union.use_default_ortho);
    assert_eq!(plan_union.out_epsg, 3857);
    assert!(matches!(plan_union.dst_crs, CrsModel::WEB_MERCATOR));
    assert_eq!(plan_union.render_bbox, plan_union.out_bbox);
    assert_eq!((plan_union.out_w, plan_union.out_h), (32, 16));
    assert_eq!(plan_union.out_bbox, proj_bbox);

    // An explicit width may still upsample the shared geographic grid.
    let asset_ga = NativeStacAsset::Cog(cog_geo_a);
    let asset_gb = NativeStacAsset::Cog(cog_geo_b);
    let plan_mismatch = choose_stac_preview_plan(
        &ctx,
        &[asset_ga.clone(), asset_gb],
        &asset_ga,
        geo_bbox,
        true,
        EpochFootprintMode::Intersection,
        None,
        None,
        200,
        Some(100),
        None,
        "image/png",
        &ortho,
        |_, _| unreachable!(),
    )
    .expect("multi-epoch mismatched grids");
    assert!(!plan_mismatch.native_preview);
    assert!(plan_mismatch.use_primary_resample);
    assert!(plan_mismatch.use_default_ortho);
    assert_eq!(plan_mismatch.out_epsg, 4326);
    assert!(matches!(plan_mismatch.dst_crs, CrsModel::WGS84));
    assert_eq!((plan_mismatch.out_w, plan_mismatch.out_h), (100, 50));

    // Multi-epoch with identical COG grids and Intersection skips the multi-epoch branch
    // and uses native_preview = true.
    let plan_same_grid = choose_stac_preview_plan(
        &ctx,
        &[asset_ga.clone(), asset_ga.clone()],
        &asset_ga,
        geo_bbox,
        true,
        EpochFootprintMode::Intersection,
        None,
        None,
        256,
        None,
        None,
        "image/png",
        &ortho,
        |_, _| unreachable!(),
    )
    .expect("multi-epoch same grid intersection");
    assert!(plan_same_grid.native_preview);
    assert!(!plan_same_grid.use_primary_resample);
    assert!(!plan_same_grid.use_default_ortho);
}

#[tokio::test]
async fn choose_stac_preview_plan_geotiff_missing_epsg_and_rpc() {
    let store = MemoryByteStore::new();
    let uri = "mem://preview_rpc_epsg.tif";
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    store.insert(uri, make_f32_cog(1, 8, 8, bbox, 4326, |_, _, _| 1.0));
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let base_cog = ctx.open_cog(uri).await.expect("open cog");
    let ortho_default = OrthoOptions::default();

    // 1. GeoTIFF output when nat_epsg is None (projected_cs_type == 32767) falls back to WGS84.
    let no_epsg_cog = clone_cog_with_index(&base_cog, 99_001, |idx| {
        idx.geo_keys.projected_cs_type = Some(32767);
    });
    let no_epsg_asset = NativeStacAsset::Cog(no_epsg_cog);
    let plan_no_epsg = choose_stac_preview_plan(
        &ctx,
        std::slice::from_ref(&no_epsg_asset),
        &no_epsg_asset,
        bbox,
        false,
        EpochFootprintMode::Intersection,
        None,
        None,
        256,
        None,
        None,
        GEOTIFF_CONTENT_TYPE,
        &ortho_default,
        |_, _| unreachable!(),
    )
    .expect("geotiff without epsg");
    assert!(!plan_no_epsg.native_preview);
    assert!(plan_no_epsg.use_primary_resample);
    assert_eq!(plan_no_epsg.out_epsg, 4326);
    assert!(matches!(plan_no_epsg.dst_crs, CrsModel::WGS84));
    assert_eq!(plan_no_epsg.render_bbox, bbox);
    assert_eq!(plan_no_epsg.out_bbox, bbox);

    // 2. RPC-active COG with GeoTIFF content type forces Geographic resample.
    let rpc_cog = clone_cog_with_index(&base_cog, 99_002, |idx| {
        idx.rpc = Some(Box::new(sample_rpc()));
        idx.georef = cogzilla_tiff::Georef::RpcOnly;
    });
    let rpc_asset = NativeStacAsset::Cog(rpc_cog);
    let plan_rpc_tif = choose_stac_preview_plan(
        &ctx,
        std::slice::from_ref(&rpc_asset),
        &rpc_asset,
        bbox,
        false,
        EpochFootprintMode::Intersection,
        None,
        None,
        256,
        None,
        None,
        GEOTIFF_CONTENT_TYPE,
        &ortho_default,
        |_, _| unreachable!(),
    )
    .expect("rpc geotiff");
    assert!(!plan_rpc_tif.native_preview);
    assert!(plan_rpc_tif.use_primary_resample);
    assert_eq!(plan_rpc_tif.out_epsg, 4326);

    // 3. RPC-active COG with PNG + explicitly requested ortho forces Geographic resample.
    let ortho_explicit = OrthoOptions {
        rpc_override: Some(true),
        ..OrthoOptions::default()
    };
    let plan_rpc_png = choose_stac_preview_plan(
        &ctx,
        std::slice::from_ref(&rpc_asset),
        &rpc_asset,
        bbox,
        false,
        EpochFootprintMode::Intersection,
        None,
        None,
        256,
        None,
        None,
        "image/png",
        &ortho_explicit,
        |_, _| unreachable!(),
    )
    .expect("rpc png with explicit ortho");
    assert!(!plan_rpc_png.native_preview);
    assert!(plan_rpc_png.use_primary_resample);
    assert_eq!(plan_rpc_png.out_epsg, 4326);

    // 4. Non-RPC COG with explicit rpc_override=Some(true) returns BadRequest.
    let base_asset = NativeStacAsset::Cog(base_cog);
    let err = choose_stac_preview_plan(
        &ctx,
        std::slice::from_ref(&base_asset),
        &base_asset,
        bbox,
        false,
        EpochFootprintMode::Intersection,
        None,
        None,
        256,
        None,
        None,
        "image/png",
        &ortho_explicit,
        |_, _| unreachable!(),
    )
    .expect_err("rpc=true on non-rpc cog must fail");
    assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
}

#[tokio::test]
async fn choose_stac_preview_plan_non_north_up_geotiff_and_default_native() {
    let store = MemoryByteStore::new();
    let uri = "mem://preview_orient.tif";
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    store.insert(uri, make_f32_cog(1, 16, 8, bbox, 4326, |_, _, _| 1.0));
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let base_cog = ctx.open_cog(uri).await.expect("open cog");
    let ortho = OrthoOptions::default();

    // South-up (positive e) COG with GeoTIFF content type takes the non-north-up branch.
    let south_up_cog = clone_cog_with_index(&base_cog, 99_003, |idx| {
        let mut ifds = idx.ifds.to_vec();
        ifds[0].pixel_to_crs.e = ifds[0].pixel_to_crs.e.abs();
        idx.ifds = Arc::from(ifds);
    });
    let south_up_asset = NativeStacAsset::Cog(south_up_cog);
    let plan_south_tif = choose_stac_preview_plan(
        &ctx,
        std::slice::from_ref(&south_up_asset),
        &south_up_asset,
        bbox,
        false,
        EpochFootprintMode::Intersection,
        None,
        None,
        256,
        None,
        None,
        GEOTIFF_CONTENT_TYPE,
        &ortho,
        |_, _| unreachable!(),
    )
    .expect("south-up geotiff");
    assert!(!plan_south_tif.native_preview);
    assert!(!plan_south_tif.use_primary_resample);
    assert!(!plan_south_tif.use_default_ortho);
    assert_eq!(plan_south_tif.render_bbox, plan_south_tif.out_bbox);
    assert_eq!(plan_south_tif.out_epsg, 4326);

    // Same south-up COG with PNG content type still uses native_preview = true.
    let plan_south_png = choose_stac_preview_plan(
        &ctx,
        std::slice::from_ref(&south_up_asset),
        &south_up_asset,
        bbox,
        false,
        EpochFootprintMode::Intersection,
        None,
        None,
        256,
        None,
        None,
        "image/png",
        &ortho,
        |_, _| unreachable!(),
    )
    .expect("south-up png");
    assert!(plan_south_png.native_preview);

    // Normal north-up COG with GeoTIFF or PNG uses native_preview = true and scales dims.
    let base_asset = NativeStacAsset::Cog(base_cog);
    let plan_native = choose_stac_preview_plan(
        &ctx,
        std::slice::from_ref(&base_asset),
        &base_asset,
        bbox,
        false,
        EpochFootprintMode::Intersection,
        None,
        None,
        8,
        None,
        None,
        GEOTIFF_CONTENT_TYPE,
        &ortho,
        |_, _| unreachable!(),
    )
    .expect("north-up geotiff native preview");
    assert!(plan_native.native_preview);
    assert!(!plan_native.use_primary_resample);
    assert!(!plan_native.use_default_ortho);
    assert_eq!((plan_native.out_w, plan_native.out_h), (8, 4));
    assert_eq!(plan_native.out_epsg, 4326);
}

// -------------------------------------------------------------------------
// check_stac_tile_bounds_native
// -------------------------------------------------------------------------

#[tokio::test]
async fn check_stac_tile_bounds_native_in_and_out_of_bounds() {
    let store = MemoryByteStore::new();
    let uri = "mem://tile_bounds_basic.tif";
    // Covers lon [0, 10], lat [10, 20] (NE hemisphere).
    store.insert(
        uri,
        make_f32_cog(1, 8, 8, [0.0, 10.0, 10.0, 20.0], 4326, |_, _, _| 1.0),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.expect("open cog");
    let assets = vec![NativeStacAsset::Cog(cog)];
    let ortho = OrthoOptions::default();

    // Zoom 1, x=1, y=0 is the NE quadrant [0..180, 0..85.05] -> intersects.
    check_stac_tile_bounds_native(
        &ctx,
        &assets,
        true,
        &[1],
        &[1],
        EpochFootprintMode::Intersection,
        "WebMercatorQuad",
        TileCoord::new(1, 1, 0),
        0.0,
        256,
        &ortho,
    )
    .expect("NE quadrant intersects");

    // Zoom 1, x=0, y=1 is the SW quadrant [-180..0, -85.05..0] -> disjoint.
    let err = check_stac_tile_bounds_native(
        &ctx,
        &assets,
        true,
        &[1],
        &[1],
        EpochFootprintMode::Intersection,
        "WebMercatorQuad",
        TileCoord::new(1, 0, 1),
        0.0,
        256,
        &ortho,
    )
    .expect_err("SW quadrant must be NotFound");
    assert!(
        matches!(err, TilerError::OutOfBounds(ref msg) if msg.contains("is outside dataset bounds")),
        "got {err:?}"
    );
}

#[tokio::test]
async fn check_stac_tile_bounds_native_non_cog_tms_and_matrix_validation() {
    let store = MemoryByteStore::new();
    let uri = "mem://tile_bounds_non_cog.tif";
    store.insert(
        uri,
        make_f32_cog(1, 8, 8, [0.0, 10.0, 10.0, 20.0], 4326, |_, _, _| 1.0),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.expect("open cog");
    let assets = vec![NativeStacAsset::Cog(cog)];
    let ortho = OrthoOptions::default();

    // Unknown TMS with all_cog = false -> BadRequest.
    let err_tms = check_stac_tile_bounds_native(
        &ctx,
        &assets,
        false,
        &[1],
        &[1],
        EpochFootprintMode::Intersection,
        "NonExistentTMS",
        TileCoord::new(1, 0, 0),
        0.0,
        256,
        &ortho,
    )
    .expect_err("unknown TMS should fail");
    assert!(
        matches!(err_tms, TilerError::BadRequest(ref msg) if msg.contains("unsupported TMS")),
        "got {err_tms:?}"
    );

    // Out-of-matrix coordinate with all_cog = false -> NotFound.
    let err_oob = check_stac_tile_bounds_native(
        &ctx,
        &assets,
        false,
        &[1],
        &[1],
        EpochFootprintMode::Intersection,
        "WebMercatorQuad",
        TileCoord::new(1, 99, 0),
        0.0,
        256,
        &ortho,
    )
    .expect_err("out-of-matrix tile should fail");
    assert!(
        matches!(err_oob, TilerError::OutOfBounds(ref msg) if msg.contains("outside WebMercatorQuad matrix")),
        "got {err_oob:?}"
    );
}

#[tokio::test]
async fn check_stac_tile_bounds_native_multi_epoch_union_vs_intersection() {
    let store = MemoryByteStore::new();
    let uri1 = "mem://tile_bounds_e1.tif";
    let uri2 = "mem://tile_bounds_e2.tif";
    // Epoch 1 covers NW + NE northern band [-90..90, 10..40]; Epoch 2 covers only NE [10..90, 10..40].
    store.insert(
        uri1,
        make_f32_cog(1, 8, 8, [-90.0, 10.0, 90.0, 40.0], 4326, |_, _, _| 1.0),
    );
    store.insert(
        uri2,
        make_f32_cog(1, 8, 8, [10.0, 10.0, 90.0, 40.0], 4326, |_, _, _| 2.0),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog1 = ctx.open_cog(uri1).await.expect("open e1");
    let cog2 = ctx.open_cog(uri2).await.expect("open e2");
    let assets = vec![NativeStacAsset::Cog(cog1), NativeStacAsset::Cog(cog2)];
    let ortho = OrthoOptions::default();

    // NW quadrant (z=1, x=0, y=0) intersects Epoch 1 only.
    check_stac_tile_bounds_native(
        &ctx,
        &assets,
        true,
        &[1, 2],
        &[1, 2],
        EpochFootprintMode::Union,
        "WebMercatorQuad",
        TileCoord::new(1, 0, 0),
        0.0,
        256,
        &ortho,
    )
    .expect("NW quadrant intersects Union");

    let err_inter = check_stac_tile_bounds_native(
        &ctx,
        &assets,
        true,
        &[1, 2],
        &[1, 2],
        EpochFootprintMode::Intersection,
        "WebMercatorQuad",
        TileCoord::new(1, 0, 0),
        0.0,
        256,
        &ortho,
    )
    .expect_err("NW quadrant must fail Intersection");
    assert!(matches!(err_inter, TilerError::OutOfBounds(_)));

    // NE quadrant (z=1, x=1, y=0) intersects both epochs.
    check_stac_tile_bounds_native(
        &ctx,
        &assets,
        true,
        &[1, 2],
        &[1, 2],
        EpochFootprintMode::Intersection,
        "WebMercatorQuad",
        TileCoord::new(1, 1, 0),
        0.0,
        256,
        &ortho,
    )
    .expect("NE quadrant intersects Intersection");
}

// -------------------------------------------------------------------------
// resolve_stac_header_assets
// -------------------------------------------------------------------------

#[test]
fn resolve_stac_header_assets_pgstac_override_single_and_multi_epoch() {
    let cache = BoundedStacCache::new(16);
    let item1 = make_stac_item(
        "item-1",
        Some([-10.0, 40.0, -9.0, 41.0]),
        None,
        &["red", "nir"],
    );
    let item2 = make_stac_item(
        "item-2",
        Some([-10.0, 40.0, -9.0, 41.0]),
        None,
        &["red", "nir"],
    );

    // 1. pgstac_item takes precedence over cache/urls.
    let pg_res = resolve_stac_header_assets(
        &cache,
        Some(&item1),
        &[],
        &["red".to_string()],
        &[],
        &[],
        &[],
        None,
    );
    assert_eq!(pg_res, Some(vec!["red".to_string()]));

    // pgstac_item with empty assets and no expression returns None.
    let pg_missing =
        resolve_stac_header_assets(&cache, Some(&item1), &[], &[], &[], &[], &[], None);
    assert_eq!(pg_missing, None);

    // 2. Empty urls and no pgstac_item -> None.
    assert_eq!(
        resolve_stac_header_assets(&cache, None, &[], &["red".to_string()], &[], &[], &[], None),
        None
    );

    // 3. Single uncached URL -> None.
    let u1 = "https://example.com/item1.json".to_string();
    let u2 = "https://example.com/item2.json".to_string();
    assert_eq!(
        resolve_stac_header_assets(
            &cache,
            None,
            std::slice::from_ref(&u1),
            &["red".to_string()],
            &[],
            &[],
            &[],
            None,
        ),
        None
    );

    // Insert u1 into cache -> single URL resolves both explicit assets and expression refs.
    cache.insert(u1.clone(), Arc::clone(&item1));
    let single_res = resolve_stac_header_assets(
        &cache,
        None,
        std::slice::from_ref(&u1),
        &[],
        &[],
        &[],
        &[],
        Some("(nir - red) / (nir + red)"),
    );
    assert_eq!(single_res, Some(vec!["nir".to_string(), "red".to_string()]));

    // 4. Multi-epoch with partial cache miss (only u1 cached) -> None.
    let specs = vec![AssetSpec::named("t1_red"), AssetSpec::named("t2_red")];
    assert_eq!(
        resolve_stac_header_assets(
            &cache,
            None,
            &[u1.clone(), u2.clone()],
            &[],
            &specs,
            &[],
            &[],
            None,
        ),
        None
    );

    // Insert u2 into cache -> multi-epoch resolves qualified names.
    cache.insert(u2.clone(), Arc::clone(&item2));
    let multi_res = resolve_stac_header_assets(
        &cache,
        None,
        &[u1.clone(), u2.clone()],
        &[],
        &specs,
        &[],
        &[],
        None,
    );
    assert_eq!(
        multi_res,
        Some(vec!["t1:red".to_string(), "t2:red".to_string()])
    );

    // Multi-epoch with invalid asset name -> None.
    let bad_specs = vec![AssetSpec::named("t1_missing")];
    assert_eq!(
        resolve_stac_header_assets(&cache, None, &[u1, u2], &[], &bad_specs, &[], &[], None,),
        None
    );
}

// -------------------------------------------------------------------------
// finalize_multi_epoch_render
// -------------------------------------------------------------------------

#[tokio::test]
async fn finalize_multi_epoch_render_error_paths() {
    let store = MemoryByteStore::new();
    let uri = "mem://fin_err.tif";
    store.insert(
        uri,
        make_f32_cog(1, 8, 8, [-10.0, 40.0, -9.0, 41.0], 4326, |_, _, _| 1.0),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.expect("open cog");
    let item1 = make_stac_item("e1", None, None, &["red"]);
    let item2 = make_stac_item("e2", None, None, &["red"]);

    // Asset count mismatch between plan.selections (2) and resolved (1) -> BadRequest.
    let specs = vec![AssetSpec::named("t1_red"), AssetSpec::named("t2_red")];
    let plan = plan_multi_epoch_stac(
        &[Arc::clone(&item1), Arc::clone(&item2)],
        &specs,
        &[],
        None,
        &[],
    )
    .expect("plan");
    let raw_mismatch = ResolvedMultiEpoch {
        items: vec![item1, item2],
        resolved: NativeResolvedAssets::AllCog(vec![cog]),
        plan,
    };
    let err_mismatch = finalize_multi_epoch_render(raw_mismatch, None, false)
        .expect_err("asset count mismatch must fail");
    assert!(
        matches!(err_mismatch, TilerError::BadRequest(ref msg) if msg.contains("mismatch")),
        "got {err_mismatch:?}"
    );
}

#[tokio::test]
async fn finalize_multi_epoch_render_expr_rewriting_asset_as_band_and_clear_bidx() {
    let store = MemoryByteStore::new();
    let uri1 = "mem://fin_2band_a.tif";
    let uri2 = "mem://fin_2band_b.tif";
    store.insert(
        uri1,
        make_f32_cog(2, 8, 8, [-10.0, 40.0, -9.0, 41.0], 4326, |b, _, _| {
            (b + 1) as f32
        }),
    );
    store.insert(
        uri2,
        make_f32_cog(2, 8, 8, [-10.0, 40.0, -9.0, 41.0], 4326, |b, _, _| {
            (b + 10) as f32
        }),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog1 = ctx.open_cog(uri1).await.expect("open cog1");
    let cog2 = ctx.open_cog(uri2).await.expect("open cog2");
    let item1 = make_stac_item("e1", None, None, &["rgb"]);
    let item2 = make_stac_item("e2", None, None, &["rgb"]);

    // Case A: Multi-epoch expression rewriting sets rewritten_expr and clears_global_bidx().
    let expr = "t2_rgb_b2 - t1_rgb_b1";
    let plan_expr = plan_multi_epoch_stac(
        &[Arc::clone(&item1), Arc::clone(&item2)],
        &[],
        &[],
        Some(expr),
        &[],
    )
    .expect("plan expr");
    let raw_expr = ResolvedMultiEpoch {
        items: vec![Arc::clone(&item1), Arc::clone(&item2)],
        resolved: NativeResolvedAssets::AllCog(vec![Arc::clone(&cog1), Arc::clone(&cog2)]),
        plan: plan_expr,
    };
    let exp_expr = finalize_multi_epoch_render(raw_expr, Some(expr), false).expect("finalize expr");
    assert!(
        exp_expr.clears_global_bidx(),
        "rewritten expression must clear global bidx"
    );
    assert!(exp_expr.rewritten_expr.is_some());
    assert_eq!(exp_expr.assets.len(), 4);
    assert_eq!(exp_expr.slot_bands, Some(vec![1, 2, 1, 2]));
    assert_eq!(exp_expr.slot_epochs, vec![1, 1, 2, 2]);
    assert_eq!(exp_expr.slot_descriptions.as_ref().map(Vec::len), Some(4));

    // Case B1: asset_as_band = true on multiband assets returns BadRequest.
    let specs = vec![AssetSpec::named("t1_rgb"), AssetSpec::named("t2_rgb")];
    let plan_aab_err = plan_multi_epoch_stac(
        &[Arc::clone(&item1), Arc::clone(&item2)],
        &specs,
        &[],
        None,
        &[],
    )
    .expect("plan aab err");
    let raw_aab_err = ResolvedMultiEpoch {
        items: vec![Arc::clone(&item1), Arc::clone(&item2)],
        resolved: NativeResolvedAssets::AllCog(vec![Arc::clone(&cog1), Arc::clone(&cog2)]),
        plan: plan_aab_err,
    };
    let err_aab = finalize_multi_epoch_render(raw_aab_err, None, true)
        .expect_err("asset_as_band on multiband assets must fail");
    assert!(
        matches!(err_aab, TilerError::BadRequest(ref m) if m.contains("asset_as_band")),
        "got {err_aab:?}"
    );

    // Case B2: asset_as_band = true on single-band assets -> 1 slot per asset, clears_global_bidx = false.
    let uri_1b = "mem://fin_1band.tif";
    let store_1b = MemoryByteStore::new();
    store_1b.insert(
        uri_1b,
        make_f32_cog(1, 8, 8, [-10.0, 40.0, -9.0, 41.0], 4326, |_, _, _| 5.0),
    );
    let ctx_1b = TilerContext::new(store_1b, 4 * 1024 * 1024);
    let cog_1b = ctx_1b.open_cog(uri_1b).await.expect("open 1b");
    let plan_aab = plan_multi_epoch_stac(
        &[Arc::clone(&item1), Arc::clone(&item2)],
        &specs,
        &[],
        None,
        &[],
    )
    .expect("plan aab");
    let raw_aab = ResolvedMultiEpoch {
        items: vec![Arc::clone(&item1), Arc::clone(&item2)],
        resolved: NativeResolvedAssets::AllCog(vec![Arc::clone(&cog_1b), cog_1b]),
        plan: plan_aab,
    };
    let exp_aab = finalize_multi_epoch_render(raw_aab, None, true).expect("finalize asset_as_band");
    assert!(!exp_aab.clears_global_bidx());
    assert!(exp_aab.rewritten_expr.is_none());
    assert_eq!(exp_aab.assets.len(), 2);
    assert_eq!(exp_aab.slot_epochs, vec![1, 2]);
    assert_eq!(exp_aab.footprint_mode, EpochFootprintMode::Intersection);

    // Case C: No expression, explicit per-asset bidx -> clears_global_bidx = true and selection_opts preserved.
    let specs_bidx = vec![
        AssetSpec {
            name: "t1_rgb".to_string(),
            bands: Some(vec![2]),
            ..Default::default()
        },
        AssetSpec::named("t2_rgb"),
    ];
    let plan_bidx = plan_multi_epoch_stac(
        &[Arc::clone(&item1), Arc::clone(&item2)],
        &specs_bidx,
        &[],
        None,
        &[],
    )
    .expect("plan explicit bidx");
    let raw_bidx = ResolvedMultiEpoch {
        items: vec![Arc::clone(&item1), Arc::clone(&item2)],
        resolved: NativeResolvedAssets::AllCog(vec![Arc::clone(&cog1), Arc::clone(&cog2)]),
        plan: plan_bidx,
    };
    let exp_bidx =
        finalize_multi_epoch_render(raw_bidx, None, false).expect("finalize explicit bidx");
    assert!(
        exp_bidx.clears_global_bidx(),
        "explicit_bidx must clear global bidx"
    );
    assert!(exp_bidx.rewritten_expr.is_none());
    assert_eq!(exp_bidx.selection_opts[0], (None, Some(vec![2])));
    assert_eq!(exp_bidx.selection_opts[1], (None, None));
    assert_eq!(exp_bidx.slot_bands, Some(vec![2, 1, 2]));
    assert_eq!(exp_bidx.slot_epochs, vec![1, 2, 2]);

    // Case D: Single-epoch plan works cleanly through finalize_multi_epoch_render.
    let single_spec = vec![AssetSpec::named("t1_rgb")];
    let plan_single =
        plan_multi_epoch_stac(std::slice::from_ref(&item1), &single_spec, &[], None, &[])
            .expect("single-epoch plan");
    let raw_single = ResolvedMultiEpoch {
        items: vec![item1],
        resolved: NativeResolvedAssets::AllCog(vec![cog1]),
        plan: plan_single,
    };
    let exp_single =
        finalize_multi_epoch_render(raw_single, None, false).expect("finalize single epoch");
    assert!(!exp_single.clears_global_bidx());
    assert_eq!(exp_single.assets.len(), 2);
    assert_eq!(exp_single.slot_bands, Some(vec![1, 2]));
    assert_eq!(exp_single.slot_epochs, vec![1, 1]);
}

// -------------------------------------------------------------------------
// Pure & offline helpers
// -------------------------------------------------------------------------

#[test]
fn assemble_asset_statistics_map_filters_and_skips_none() {
    let stats_a = json!({"b1": {"min": 1.0}, "b2": {"min": 2.0}});
    let stats_b = json!({"b1": {"min": 10.0}, "b2": {"min": 20.0}});
    let stats_c = json!({"b1": {"min": 100.0}, "b2": {"min": 200.0}});
    let names = vec![
        "a".to_string(),
        "skipped".to_string(),
        "b".to_string(),
        "c".to_string(),
    ];
    let ordered = vec![
        Some((0, stats_a)),
        None,
        Some((2, stats_b)),
        Some((3, stats_c)),
    ];
    let entry_opts = vec![
        (None, Some(vec![2])), // explicit entry_opt takes precedence over fallback
        (None, None),
        (None, None), // uses fallback_sel -> [1]
        (None, None), // fallback_sel returns None -> keeps all bands
    ];
    let fallback_bands: &[u16] = &[1];
    let out = assemble_asset_statistics_map(names, ordered, &entry_opts, |name| {
        if name == "a" || name == "b" {
            Some(fallback_bands)
        } else {
            None
        }
    });
    let obj = out.as_object().expect("object");
    assert!(!obj.contains_key("skipped"));
    assert_eq!(obj["a"], json!({"b2": {"min": 2.0}}));
    assert_eq!(obj["b"], json!({"b1": {"min": 10.0}}));
    assert_eq!(
        obj["c"],
        json!({"b1": {"min": 100.0}, "b2": {"min": 200.0}})
    );
}

#[test]
fn describe_multi_epoch_expr_parts_substitutes_band_tokens() {
    let stack = vec!["t1:red_b1".to_string(), "t2:red_b1".to_string()];
    let parts = describe_multi_epoch_expr_parts("b2 - b1; b1 + b9", &stack);
    assert_eq!(
        parts,
        vec![
            ("t2:red_b1 - t1:red_b1".to_string(), "b2 - b1".to_string()),
            ("t1:red_b1 + b9".to_string(), "b1 + b9".to_string()),
        ]
    );
}

#[test]
fn mercator_bbox_to_wgs84_converts_and_normalizes() {
    let origin = mercator_bbox_to_wgs84([0.0, 0.0, 0.0, 0.0]);
    assert!(origin.iter().all(|v| v.abs() < 1e-9));

    // Inverted bounds still produce sorted [min_lon, min_lat, max_lon, max_lat].
    let half_world = 20_037_508.342789244;
    let norm = mercator_bbox_to_wgs84([half_world / 2.0, half_world / 2.0, 0.0, 0.0]);
    assert!((norm[0] - 0.0).abs() < 1e-6);
    assert!((norm[1] - 0.0).abs() < 1e-6);
    assert!((norm[2] - 90.0).abs() < 1e-4);
    assert!(norm[3] > 60.0 && norm[3] < 70.0);
}

#[test]
fn build_stac_info_geojson_single_and_multi_epoch_fallbacks() {
    let custom_geom = json!({"type": "Point", "coordinates": [1.0, 2.0]});
    let item_geom = make_stac_item(
        "g",
        Some([0.0, 0.0, 1.0, 1.0]),
        Some(custom_geom.clone()),
        &[],
    );
    let item_bbox = make_stac_item("b", Some([10.0, 20.0, 30.0, 40.0]), None, &[]);
    let item_none = make_stac_item("n", None, None, &[]);

    let mut props = serde_json::Map::new();
    props.insert("id".to_string(), json!("test"));

    // Single item with explicit geometry uses it verbatim.
    let gj1 = build_stac_info_geojson(&[item_geom], props.clone(), None);
    assert_eq!(gj1["type"], "Feature");
    assert_eq!(gj1["geometry"], custom_geom);
    assert_eq!(gj1["properties"]["id"], "test");

    // Single item without geometry falls back to item.bbox polygon.
    let gj2 = build_stac_info_geojson(std::slice::from_ref(&item_bbox), props.clone(), None);
    assert_eq!(gj2["geometry"]["type"], "Polygon");
    assert_eq!(gj2["geometry"]["coordinates"][0][0], json!([10.0, 20.0]));

    // Single item without geometry or bbox falls back to world bounds.
    let gj3 = build_stac_info_geojson(std::slice::from_ref(&item_none), props.clone(), None);
    assert_eq!(gj3["geometry"]["coordinates"][0][0], json!([-180.0, -90.0]));

    // Multi-epoch uses multi_epoch_bounds when provided, else world bounds.
    let gj_multi = build_stac_info_geojson(
        &[Arc::clone(&item_bbox), Arc::clone(&item_none)],
        props.clone(),
        Some([1.0, 2.0, 3.0, 4.0]),
    );
    assert_eq!(gj_multi["geometry"]["coordinates"][0][0], json!([1.0, 2.0]));

    let gj_multi_world = build_stac_info_geojson(&[item_bbox, item_none], props, None);
    assert_eq!(
        gj_multi_world["geometry"]["coordinates"][0][0],
        json!([-180.0, -90.0])
    );
}

#[tokio::test]
async fn load_stac_urls_cached_validates_count_and_caches() {
    let cache = BoundedStacCache::new(8);
    let store = MemoryByteStore::new();

    // Empty urls -> BadRequest.
    let err_empty = load_stac_urls_cached(&cache, &store, &[])
        .await
        .expect_err("empty urls must fail");
    assert!(
        matches!(err_empty, TilerError::BadRequest(ref m) if m.contains("missing required 'url'")),
        "got {err_empty:?}"
    );

    // Exceeding MAX_STAC_EPOCHS -> BadRequest.
    let too_many: Vec<String> = (0..=MAX_STAC_EPOCHS)
        .map(|i| format!("https://example.com/item_{i}.json"))
        .collect();
    let err_many = load_stac_urls_cached(&cache, &store, &too_many)
        .await
        .expect_err("too many urls must fail");
    assert!(
        matches!(err_many, TilerError::BadRequest(ref m) if m.contains("too many STAC items")),
        "got {err_many:?}"
    );

    // Valid 2 URLs load from store and populate cache.
    let u1 = "https://example.com/load_1.json".to_string();
    let u2 = "https://example.com/load_2.json".to_string();
    store.insert(
        &u1,
        json!({"type": "Feature", "id": "load-1", "assets": {}})
            .to_string()
            .into_bytes(),
    );
    store.insert(
        &u2,
        json!({"type": "Feature", "id": "load-2", "assets": {}})
            .to_string()
            .into_bytes(),
    );
    let items = load_stac_urls_cached(&cache, &store, &[u1.clone(), u2.clone()])
        .await
        .expect("load 2 items");
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].id, "load-1");
    assert_eq!(items[1].id, "load-2");
    assert!(cache.contains_key(&u1));
    assert!(cache.contains_key(&u2));
}

#[tokio::test]
async fn stac_all_tms_zoom_entries_overrides_and_clamps() {
    let store = MemoryByteStore::new();
    let uri = "mem://tms_zooms.tif";
    store.insert(
        uri,
        make_f32_cog(1, 16, 16, [-10.0, 40.0, -9.0, 41.0], 4326, |_, _, _| 1.0),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.expect("open cog");
    let asset = NativeStacAsset::Cog(cog);
    let ortho = OrthoOptions::default();

    let defaults =
        stac_all_tms_zoom_entries(&ctx, &asset, &ortho, None, None).expect("default zoom entries");
    assert_eq!(defaults.len(), cogzilla_tms::ALL_TMS.len());
    for (entry, tms) in defaults.iter().zip(cogzilla_tms::ALL_TMS.iter()) {
        assert_eq!(entry.0, tms.id);
        assert!(entry.2 >= entry.1);
    }

    // Explicit minzoom > maxzoom clamps maxzoom to minzoom.
    let clamped = stac_all_tms_zoom_entries(&ctx, &asset, &ortho, Some(12), Some(5))
        .expect("clamped zoom entries");
    assert!(
        clamped
            .iter()
            .all(|&(_, zmin, zmax)| zmin == 12 && zmax == 12)
    );
}

#[cfg(feature = "mosaic")]
#[test]
fn parse_temporal_windows_native_validation_and_defaults() {
    use cogzilla_kernel::pixel_selection::Selection;

    // Percentile rescale rejected.
    let err_pct = parse_temporal_windows_native(
        true,
        true,
        vec![("2024-01-01/2024-01-31".into(), None)],
        Selection::First,
    )
    .expect_err("percentile rescale should fail");
    assert!(
        matches!(err_pct, TilerError::BadRequest(ref m) if m.contains("rescale=auto")),
        "got {err_pct:?}"
    );

    // Missing expression rejected.
    let err_expr = parse_temporal_windows_native(
        false,
        false,
        vec![("2024-01-01/2024-01-31".into(), None)],
        Selection::First,
    )
    .expect_err("missing expr should fail");
    assert!(
        matches!(err_expr, TilerError::BadRequest(ref m) if m.contains("requires 'expression'")),
        "got {err_expr:?}"
    );

    // Valid windows inherit default_selection when None and preserve explicit Selection.
    let parsed = parse_temporal_windows_native(
        false,
        true,
        vec![
            ("2024-01-01T00:00:00Z/2024-01-31T23:59:59Z".into(), None),
            (
                "2024-06-01T00:00:00Z/2024-06-30T23:59:59Z".into(),
                Some(Selection::Median),
            ),
        ],
        Selection::First,
    )
    .expect("valid temporal windows");
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].selection, Selection::First);
    assert_eq!(parsed[1].selection, Selection::Median);

    // Invalid datetime string propagates error.
    let err_dt = parse_temporal_windows_native(
        false,
        true,
        vec![("not-a-datetime".into(), None)],
        Selection::First,
    )
    .expect_err("invalid datetime should fail");
    assert!(matches!(err_dt, TilerError::Catalog(_)), "got {err_dt:?}");
}

#[tokio::test]
async fn eval_stac_post_polygon_stats_native_dispatches_dem_expr_and_fanout() {
    let store = MemoryByteStore::new();
    let uri = "mem://post_poly_stats.tif";
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    store.insert(
        uri,
        make_f32_cog(1, 16, 16, bbox, 4326, |_, x, y| (x + y + 1) as f32),
    );
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let cog = ctx.open_cog(uri).await.expect("open cog");
    let assets = vec![NativeStacAsset::Cog(Arc::clone(&cog))];
    let cogs = vec![Arc::clone(&cog)];
    let (mask, poly_bbox) = rect_polygon(-9.8, 40.2, -9.2, 40.8);
    let mask = Arc::new(mask);
    let stats_opts = StatsOptions::default();
    let ortho = OrthoOptions::default();

    // 1. DEM dispatch path.
    let dem_style = RenderStyle::Dem {
        band_1based: 1,
        algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
        rescale: (0.0, 90.0),
        colormap: ColormapName::Grayscale,
        math: None,
    };
    let dem_val = eval_stac_post_polygon_stats_native(
        &ctx,
        &assets,
        Some(&cogs),
        &["dem".into()],
        &[(None, None)],
        None,
        None,
        None,
        Some(&dem_style),
        "slope",
        Arc::clone(&mask),
        poly_bbox,
        None,
        None,
        64,
        None,
        None,
        ResampleMode::Nearest,
        None,
        false,
        false,
        false,
        &[],
        &stats_opts,
        &ortho,
        |_| {},
    )
    .await
    .expect("dem polygon stats");
    assert!(dem_val.is_object(), "expected JSON object, got {dem_val}");

    // 2. Compiled expression dispatch path.
    let prog = ExprProgram::compile("b1 * 2").expect("compile expr");
    let expr_val = eval_stac_post_polygon_stats_native(
        &ctx,
        &assets,
        Some(&cogs),
        &["red".into()],
        &[(None, None)],
        None,
        None,
        Some(vec![("b1 * 2".into(), prog)]),
        None,
        "",
        Arc::clone(&mask),
        poly_bbox,
        None,
        None,
        64,
        None,
        None,
        ResampleMode::Nearest,
        None,
        false,
        false,
        false,
        &[],
        &stats_opts,
        &ortho,
        |_| {},
    )
    .await
    .expect("expr polygon stats");
    assert_eq!(expr_val["b1"]["description"], "b1 * 2", "got {expr_val}");

    // 3. Per-asset fanout + merge path.
    let fanout_val = eval_stac_post_polygon_stats_native(
        &ctx,
        &assets,
        Some(&cogs),
        &["red".into()],
        &[(None, None)],
        None,
        None,
        None,
        None,
        "",
        mask,
        poly_bbox,
        None,
        None,
        64,
        None,
        None,
        ResampleMode::Nearest,
        None,
        false,
        false,
        false,
        &[],
        &stats_opts,
        &ortho,
        |_| {},
    )
    .await
    .expect("fanout polygon stats");
    assert!(
        fanout_val.as_object().is_some_and(|m| !m.is_empty()),
        "got {fanout_val}"
    );
}
