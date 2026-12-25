use super::*;
use cogzilla_io::MemoryByteStore;
use cogzilla_tiff::RpcCoeffs;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample, GeoTiffWriteOptions};

/// Build a well-conditioned linear RPC00B model mapping lon in [10.0, 12.0], lat in [44.0, 46.0]
/// onto a 100x100 image (samp in [0, 100], line in [0, 100]) with height_off = 250.0m.
fn sample_rpc() -> RpcCoeffs {
    // RPC00B basis is [1, L, P, H, ...]: index 1 = L (normalized lon), index 2 = P (normalized lat).
    // samp = samp_off + samp_scale * L, line = line_off + line_scale * (-P).
    crate::test_support::linear_rpc([2, 1], 50.0, [11.0, 45.0], 1.0, 250.0)
}

fn make_f32_dem_tif(width: u32, height: u32, bbox: [f64; 4], vals: &[f32]) -> bytes::Bytes {
    GeoTiffBuilder::new(width, height)
        .bounds(bbox)
        .nodata(Some(f64::NAN))
        .options(GeoTiffWriteOptions {
            tile_size: Some(16),
            ..GeoTiffWriteOptions::default()
        })
        .build_raw(1, GeoTiffSample::F32, GeoTiffLayout::Chunky, |buf| {
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        })
        .into()
}

fn make_u8_scene_tif(width: u32, height: u32, overviews: bool) -> bytes::Bytes {
    GeoTiffBuilder::new(width, height)
        .bounds([10.0, 44.0, 12.0, 46.0])
        .options(GeoTiffWriteOptions {
            tile_size: Some(16),
            overviews,
            ..GeoTiffWriteOptions::default()
        })
        .build_raw(1, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
            for r in 0..height {
                for c in 0..width {
                    buf.extend_from_slice(&[((r * 13 + c) % 251) as u8]);
                }
            }
        })
        .into()
}

#[test]
fn ortho_options_is_explicitly_requested_truth_table() {
    assert!(!OrthoOptions::default().is_explicitly_requested());
    assert!(
        !OrthoOptions {
            rpc_override: Some(false),
            rpc_height_offset: 25.0,
            ..OrthoOptions::default()
        }
        .is_explicitly_requested()
    );
    assert!(
        OrthoOptions {
            rpc_override: Some(true),
            ..OrthoOptions::default()
        }
        .is_explicitly_requested()
    );
    assert!(
        OrthoOptions {
            rpc_height: Some(100.0),
            ..OrthoOptions::default()
        }
        .is_explicitly_requested()
    );
    assert!(
        OrthoOptions {
            dem_url: Some("mem://dem.tif".into()),
            ..OrthoOptions::default()
        }
        .is_explicitly_requested()
    );
}

#[test]
fn target_deg_res_wgs84_bounds_and_dst_xy_helpers() {
    // Geographic target resolution clamps to >= 1e-9.
    let (rx, ry) = target_deg_res_for_bbox(&CrsModel::WGS84, [0.0, 0.0, 10.0, 5.0], 100, 50);
    assert!((rx - 0.1).abs() < 1e-12);
    assert!((ry - 0.1).abs() < 1e-12);
    let (rx_tiny, ry_tiny) =
        target_deg_res_for_bbox(&CrsModel::WGS84, [0.0, 0.0, 0.0, 0.0], 10, 10);
    assert_eq!((rx_tiny, ry_tiny), (1e-9, 1e-9));

    // WebMercator target resolution and WGS84 envelope.
    let m_bbox = [-111_319.49, -111_325.14, 111_319.49, 111_325.14];
    let (mrx, mry) = target_deg_res_for_bbox(&CrsModel::WEB_MERCATOR, m_bbox, 200, 200);
    assert!(mrx > 0.005 && mrx < 0.02);
    assert!(mry > 0.005 && mry < 0.02);

    let wgs = wgs84_bounds_for_dst_bbox(&CrsModel::WEB_MERCATOR, m_bbox);
    assert!((wgs[0] - (-1.0)).abs() < 0.01);
    assert!((wgs[2] - 1.0).abs() < 0.01);
    assert!((wgs[1] - (-1.0)).abs() < 0.01);
    assert!((wgs[3] - 1.0).abs() < 0.01);

    // Geographic passthrough and non-finite fallback.
    assert_eq!(
        wgs84_bounds_for_dst_bbox(&CrsModel::WGS84, [1.0, 2.0, 3.0, 4.0]),
        [1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        wgs84_bounds_for_dst_bbox(&CrsModel::WEB_MERCATOR, [f64::NAN, 0.0, 1.0, 1.0]),
        [-180.0, -90.0, 180.0, 90.0]
    );
    assert_eq!(
        target_deg_res_for_bbox(&CrsModel::WEB_MERCATOR, [f64::NAN, 0.0, 1.0, 1.0], 10, 10),
        (1e-5, 1e-5)
    );

    // dst_xy_to_lonlat_deg wraps geographic longitudes > 180 / < -180.
    assert_eq!(
        dst_xy_to_lonlat_deg(&CrsModel::WGS84, 190.0, 10.0),
        (-170.0, 10.0)
    );
    assert_eq!(
        dst_xy_to_lonlat_deg(&CrsModel::WGS84, -190.0, -10.0),
        (170.0, -10.0)
    );
    assert_eq!(
        dst_xy_to_lonlat_deg(&CrsModel::WGS84, 15.0, 45.0),
        (15.0, 45.0)
    );
    let (lon0, lat0) = dst_xy_to_lonlat_deg(&CrsModel::WEB_MERCATOR, 0.0, 0.0);
    assert!(lon0.abs() < 1e-9 && lat0.abs() < 1e-9);
}

#[test]
fn tile_box_intersects_rpc_handles_overlap_disjoint_and_enclosing_tile() {
    let model = RpcModel::new(sample_rpc()).expect("valid rpc model");
    // Directly overlapping Geographic bbox.
    assert!(tile_box_intersects_rpc(
        &model,
        100,
        100,
        250.0,
        &CrsModel::WGS84,
        [10.5, 44.5, 11.5, 45.5],
    ));
    // Completely disjoint Geographic bbox.
    assert!(!tile_box_intersects_rpc(
        &model,
        100,
        100,
        250.0,
        &CrsModel::WGS84,
        [-50.0, -20.0, -40.0, -10.0],
    ));
    // Huge coarse Geographic tile completely enclosing the small RPC scene
    // (exercises the image corners/center inverse-projection branch).
    assert!(tile_box_intersects_rpc(
        &model,
        100,
        100,
        250.0,
        &CrsModel::WGS84,
        [-180.0, -85.0, 180.0, 85.0],
    ));
    // Overlapping WebMercator tile around (11.0, 45.0).
    let (mx0, my0) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(10.5, 44.5);
    let (mx1, my1) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(11.5, 45.5);
    assert!(tile_box_intersects_rpc(
        &model,
        100,
        100,
        250.0,
        &CrsModel::WEB_MERCATOR,
        [mx0, my0, mx1, my1],
    ));
}

#[test]
fn unknown_terrain_defers_base_height_rejection() {
    let mut rpc = sample_rpc();
    (rpc.long_off, rpc.lat_off, rpc.height_off) = (0., 0., 0.);
    (rpc.samp_off, rpc.line_off) = (0., 0.);
    (rpc.long_scale, rpc.lat_scale, rpc.height_scale) = (1., 1., 100.);
    (rpc.samp_scale, rpc.line_scale) = (100., 100.);
    rpc.samp_num_coeff[3] = -1.;
    rpc.line_num_coeff[2] = 1.;
    let model = RpcModel::new(rpc).unwrap();
    let bbox = [1.4, 0.4, 1.6, 0.6];
    assert_eq!(model.forward_lonlat_h(1.5, 0.5, 100.), (50., 50.));
    assert!(!tile_box_intersects_rpc(
        &model,
        100,
        100,
        0.,
        &CrsModel::WGS84,
        bbox
    ));
    assert!(tile_box_intersects_rpc(
        &model,
        100,
        100,
        None,
        &CrsModel::WGS84,
        bbox
    ));
}

#[tokio::test]
async fn gcp_dem_lookup_and_grid_registration_use_polynomial() {
    let gcps: Vec<_> = [0., 2., 4.]
        .into_iter()
        .flat_map(|row: f64| {
            [0., 4., 8.]
                .map(move |col| [col, row, 0., col + 0.75 * (row - 2.).powi(2) - 2., row, 0.])
        })
        .collect();
    let store = MemoryByteStore::new();
    let samples: Vec<_> = (0..45).map(|i| 100. * (i % 9) as f32).collect();
    store.insert(
        "mem://gcp",
        cogzilla_tiff::fixture::RawTiffBuilder::new(9, 5)
            .gcps_4326(&gcps)
            .pixels_f32(&samples)
            .build(),
    );
    let ctx = TilerContext::new(store, 1024 * 1024);
    let dem =
        prefetch_dem_for_wgs84_bounds(&ctx, "mem://gcp", [2.6, 2.4, 2.8, 2.6], (0.1, 0.1), 0.)
            .await
            .unwrap();
    assert!((dem.sample_lonlat(2.6875, 2.5).unwrap() - 400.).abs() < 1e-7);
    let poly = ctx.open_cog("mem://gcp").await.unwrap();
    let mut affine = (*poly.index).clone();
    Arc::make_mut(&mut affine.ifds)[0].gcp_poly = None;
    assert_eq!(affine.ifds[0].crs_to_pixel_pt(2.6875, 2.5).0.floor(), 2.);
    assert_eq!(
        poly.index.ifds[0].crs_to_pixel_pt(2.6875, 2.5).0.floor(),
        4.
    );
    let cogs = [
        Arc::new(OpenedCog::from_index(7103, poly.uri.clone(), affine)),
        poly,
    ];
    assert!(!crate::bbox::cogs_share_base_grid(&cogs));
    assert!(crate::bbox::validate_multi_cog_grid(&cogs, 0).is_err());
}

#[test]
fn prefetched_dem_empty_and_debug() {
    let empty = PrefetchedDem::empty();
    assert!(!empty.may_have_subcell_relief());
    assert_eq!(empty.sample_lonlat(10.0, 45.0), None);
    assert_eq!(empty.sample_lonlat(f64::NAN, 45.0), None);
    let dbg = format!("{empty:?}");
    assert!(dbg.contains("PrefetchedDem"));
    assert!(dbg.contains("tile_count: 0"));
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn resolve_cog_rpc_and_select_rpc_ifd_cover_all_modes() {
    let store = MemoryByteStore::new();
    store.insert("mem://scene.tif", make_u8_scene_tif(64, 64, true));
    let ctx = TilerContext::new(store.clone(), 1024 * 1024);
    let geo_only = ctx.open_cog("mem://scene.tif").await.unwrap();

    // 1. GeoTransform-only COG (no RPC).
    assert!(
        resolve_cog_rpc(&geo_only, &OrthoOptions::default())
            .unwrap()
            .is_none()
    );
    assert!(
        resolve_cog_rpc(
            &geo_only,
            &OrthoOptions {
                rpc_override: Some(false),
                ..OrthoOptions::default()
            }
        )
        .unwrap()
        .is_none()
    );
    assert!(matches!(
        resolve_cog_rpc(
            &geo_only,
            &OrthoOptions {
                rpc_override: Some(true),
                ..OrthoOptions::default()
            }
        ),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        resolve_cog_rpc(
            &geo_only,
            &OrthoOptions {
                rpc_height: Some(100.0),
                ..OrthoOptions::default()
            }
        ),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        resolve_cog_rpc(
            &geo_only,
            &OrthoOptions {
                dem_url: Some("mem://dem.tif".into()),
                ..OrthoOptions::default()
            }
        ),
        Err(TilerError::BadRequest(_))
    ));

    // 2. Dual GeoTransform + RPC COG.
    let dual = store.with_rpc(&geo_only, sample_rpc());
    let pair = [Arc::clone(&geo_only), Arc::clone(&dual)];
    assert!(!crate::bbox::cogs_share_base_grid(&pair));
    assert!(crate::bbox::validate_multi_cog_grid(&pair, 0).is_err());
    assert!(
        resolve_cog_rpc(&dual, &OrthoOptions::default())
            .unwrap()
            .is_none()
    );
    let forced = resolve_cog_rpc(
        &dual,
        &OrthoOptions {
            rpc_override: Some(true),
            ..OrthoOptions::default()
        },
    )
    .unwrap()
    .expect("rpc active");
    assert_eq!(forced.base_height, 250.0);

    let with_height = resolve_cog_rpc(
        &dual,
        &OrthoOptions {
            rpc_height: Some(777.0),
            ..OrthoOptions::default()
        },
    )
    .unwrap()
    .expect("rpc active via height");
    assert_eq!(with_height.base_height, 777.0);

    // select_rpc_ifd on dual multi-IFD COG.
    assert!(dual.index.ifds.len() >= 2);
    let (rx0, ry0) = forced.model.nominal_deg_per_px();
    assert_eq!(
        select_rpc_ifd(&dual.index, &forced.model, rx0 * 0.5, ry0 * 0.5, true),
        0
    );
    assert!(select_rpc_ifd(&dual.index, &forced.model, rx0 * 2.5, ry0 * 2.5, true) >= 1);
    assert_eq!(
        select_rpc_ifd(&dual.index, &forced.model, f64::NAN, 1.0, true),
        dual.index.ifds.len() - 1
    );
    assert_eq!(
        select_rpc_ifd(&dual.index, &forced.model, -1.0, 1.0, true),
        dual.index.ifds.len() - 1
    );

    // 3. RPC-only COG (has_geo_transform = false).
    let mut rpc_only_index = (*dual.index).clone();
    rpc_only_index.georef = cogzilla_tiff::Georef::RpcOnly;
    let rpc_only = OpenedCog::from_index(9001, "mem://rpc_only.tif", rpc_only_index);
    let auto_rpc = resolve_cog_rpc(&rpc_only, &OrthoOptions::default())
        .unwrap()
        .expect("rpc-only activates automatically");
    assert_eq!(auto_rpc.base_height, 250.0);
    assert!(matches!(
        resolve_cog_rpc(
            &rpc_only,
            &OrthoOptions {
                rpc_override: Some(false),
                ..OrthoOptions::default()
            }
        ),
        Err(TilerError::BadRequest(_))
    ));
    let _ = select_rpc_ifd(&rpc_only.index, &auto_rpc.model, rx0, ry0, true);

    // 4. Degenerate/singular RPC coefficients return BadRequest.
    let mut bad_rpc = sample_rpc();
    bad_rpc.line_num_coeff = [0.0; 20];
    bad_rpc.samp_num_coeff = [0.0; 20];
    let mut bad_index = (*geo_only.index).clone();
    bad_index.rpc = Some(Box::new(bad_rpc));
    let bad_cog = OpenedCog::from_index(9002, "mem://bad_rpc.tif", bad_index);
    assert!(matches!(
        resolve_cog_rpc(
            &bad_cog,
            &OrthoOptions {
                rpc_override: Some(true),
                ..OrthoOptions::default()
            }
        ),
        Err(TilerError::BadRequest(_))
    ));
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn bounds_and_zoom_ranges_with_ortho_cover_geotransform_and_rpc() {
    let store = MemoryByteStore::new();
    store.insert("mem://scene.tif", make_u8_scene_tif(100, 100, false));
    let ctx = TilerContext::new(store.clone(), 1024 * 1024);
    let cog = ctx.open_cog("mem://scene.tif").await.unwrap();
    let dual = store.with_rpc(&cog, sample_rpc());

    let geo_bounds = cog_wgs84_bounds_with_ortho(&ctx, &dual, &OrthoOptions::default()).unwrap();
    assert!((geo_bounds[0] - 10.0).abs() < 1e-6);
    assert!((geo_bounds[2] - 12.0).abs() < 1e-6);

    let rpc_opts = OrthoOptions {
        rpc_override: Some(true),
        ..OrthoOptions::default()
    };
    let rpc_bounds = cog_wgs84_bounds_with_ortho(&ctx, &dual, &rpc_opts).unwrap();
    assert!((rpc_bounds[0] - 10.0).abs() < 0.05);
    assert!((rpc_bounds[2] - 12.0).abs() < 0.05);
    assert!((rpc_bounds[1] - 44.0).abs() < 0.05);
    assert!((rpc_bounds[3] - 46.0).abs() < 0.05);

    let (zmin_geo, zmax_geo) =
        cog_web_mercator_zoom_range_with_ortho(&ctx, &dual, &OrthoOptions::default()).unwrap();
    assert!(zmin_geo <= zmax_geo);
    let (zmin_rpc, zmax_rpc) =
        cog_web_mercator_zoom_range_with_ortho(&ctx, &dual, &rpc_opts).unwrap();
    assert!(zmin_rpc <= zmax_rpc);

    let (cmin_rpc, cmax_rpc) =
        cog_tms_zoom_range_with_ortho(&ctx, &dual, "WorldCRS84Quad", &rpc_opts).unwrap();
    assert!(cmin_rpc <= cmax_rpc);
    let (wmin_rpc, wmax_rpc) =
        cog_tms_zoom_range_with_ortho(&ctx, &dual, "WebMercatorQuad", &rpc_opts).unwrap();
    assert_eq!((wmin_rpc, wmax_rpc), (zmin_rpc, zmax_rpc));

    let (cmin_geo, cmax_geo) =
        cog_tms_zoom_range_with_ortho(&ctx, &dual, "WorldCRS84Quad", &OrthoOptions::default())
            .unwrap();
    assert!(cmin_geo <= cmax_geo);
    let (unk_min, unk_max) =
        cog_tms_zoom_range_with_ortho(&ctx, &dual, "UnknownTms", &OrthoOptions::default()).unwrap();
    assert_eq!((unk_min, unk_max), (zmin_geo, zmax_geo));
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn prefetch_dem_bounds_and_points_bilinear_sampling_and_edge_cases() {
    let store = MemoryByteStore::new();
    // 16x16 DEM over lon [0.0, 16.0], lat [0.0, 16.0] (1 deg/pixel).
    // Row 0 is top (lat 15.5), col 0 is left (lon 0.5).
    // Value = 100.0 + col * 10.0 + row * 100.0, with one NaN pixel at (col=15, row=15).
    let mut vals = vec![0.0f32; 16 * 16];
    for r in 0..16 {
        for c in 0..16 {
            vals[r * 16 + c] = if r == 15 && c == 15 {
                f32::NAN
            } else {
                100.0 + (c as f32) * 10.0 + (r as f32) * 100.0
            };
        }
    }
    store.insert(
        "mem://dem.tif",
        make_f32_dem_tif(16, 16, [0.0, 0.0, 16.0, 16.0], &vals),
    );
    let ctx = TilerContext::new(store, 1024 * 1024);

    let dem = prefetch_dem_for_wgs84_bounds(
        &ctx,
        "mem://dem.tif",
        [1.0, 1.0, 15.0, 15.0],
        (1.0, 1.0),
        12.5, // height_offset N
    )
    .await
    .unwrap();

    // Exact pixel center (col=2, row=3) -> lon=2.5, lat=16.0 - 3.5 = 12.5
    // Raw elevation = 100 + 20 + 300 = 420.0, plus height_offset 12.5 = 432.5.
    let h_center = dem.sample_lonlat(2.5, 12.5).expect("center sample");
    assert!((h_center - 432.5).abs() < 1e-4, "got {h_center}");

    // Midpoint between (col=2,row=3)=420, (3,3)=430, (2,4)=520, (3,4)=530 -> avg 475 + 12.5 = 487.5.
    let h_mid = dem.sample_lonlat(3.0, 12.0).expect("midpoint sample");
    assert!((h_mid - 487.5).abs() < 1e-4, "got {h_mid}");

    // Out-of-bounds and NaN coordinates return None.
    assert_eq!(dem.sample_lonlat(-1.0, 8.0), None);
    assert_eq!(dem.sample_lonlat(8.0, 20.0), None);
    assert_eq!(dem.sample_lonlat(f64::NAN, 8.0), None);

    // Inverted or disjoint bounds return empty DEM.
    let inv = prefetch_dem_for_wgs84_bounds(
        &ctx,
        "mem://dem.tif",
        [10.0, 0.0, 5.0, 5.0],
        (1.0, 1.0),
        0.0,
    )
    .await
    .unwrap();
    assert_eq!(inv.sample_lonlat(2.5, 12.5), None);

    let disjoint = prefetch_dem_for_wgs84_bounds(
        &ctx,
        "mem://dem.tif",
        [50.0, 50.0, 60.0, 60.0],
        (1.0, 1.0),
        0.0,
    )
    .await
    .unwrap();
    assert_eq!(disjoint.sample_lonlat(55.0, 55.0), None);

    // prefetch_dem_for_points: valid points vs all-NaN points.
    let dem_pts = prefetch_dem_for_points(&ctx, "mem://dem.tif", &[(2.5, 12.5)], 5.0)
        .await
        .unwrap();
    let h_pt = dem_pts.sample_lonlat(2.5, 12.5).expect("point sample");
    assert!((h_pt - 425.0).abs() < 1e-4, "got {h_pt}");

    let dem_nan =
        prefetch_dem_for_points(&ctx, "mem://dem.tif", &[(f64::NAN, 12.5), (2.5, 95.0)], 0.0)
            .await
            .unwrap();
    assert_eq!(dem_nan.sample_lonlat(2.5, 12.5), None);
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn rpc_ortho_render_preserves_asymmetric_pixel_orientation() {
    use crate::exact_f64::{ExactF64RenderRequest, render_exact_f64_array_with_ortho};
    use cogzilla_kernel::ResampleMode;
    use cogzilla_raster::SampleType;

    // 100x100 asymmetric scene where pixel (row, col) has unique value `row * 1000 + col`.
    let mut vals = Vec::with_capacity(100 * 100);
    for r in 0..100u32 {
        for c in 0..100u32 {
            vals.push((r * 1000 + c) as f32);
        }
    }
    let store = MemoryByteStore::new();
    store.insert(
        "mem://asym_rpc.tif",
        make_f32_dem_tif(100, 100, [10.0, 44.0, 12.0, 46.0], &vals),
    );
    let ctx = TilerContext::new(store.clone(), 1024 * 1024);
    let base_cog = ctx.open_cog("mem://asym_rpc.tif").await.unwrap();
    let mut rpc_only_index = (*base_cog.index).clone();
    rpc_only_index.georef = cogzilla_tiff::Georef::RpcOnly;
    rpc_only_index.rpc = Some(Box::new(sample_rpc()));
    let rpc_cog = OpenedCog::from_index(9010, base_cog.uri.clone(), rpc_only_index);

    let ortho = OrthoOptions::default();
    let raw = render_exact_f64_array_with_ortho(
        &ctx,
        &rpc_cog,
        &ExactF64RenderRequest {
            bbox: [10.0, 44.0, 12.0, 46.0],
            dst_crs: &CrsModel::WGS84,
            native_preview: false,
            width: 100,
            height: 100,
            poly_mask: None,
            bands_1based: &[1],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Float64,
            return_mask: false,
            as_raw_f64: true,
            allow_empty: false,
            ortho: &ortho,
        },
    )
    .await
    .unwrap();

    let rendered: Vec<f64> = raw
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(rendered.len(), 100 * 100);

    // Verify corners and asymmetric interior points: a lon/lat swap (transpose) or axis flip
    // would map (row=17, col=73) to a completely different value.
    let at = |row: usize, col: usize| rendered[row * 100 + col];
    assert_eq!(at(0, 0), 0.0, "NW corner");
    assert_eq!(at(0, 99), 99.0, "NE corner");
    assert_eq!(at(99, 0), 99_000.0, "SW corner");
    assert_eq!(at(99, 99), 99_099.0, "SE corner");
    assert_eq!(at(17, 73), 17_073.0, "asymmetric interior (row=17, col=73)");
    assert_eq!(at(73, 17), 73_017.0, "asymmetric interior (row=73, col=17)");
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn prefetch_dem_converts_scaled_feet_before_metric_height_offset() {
    let store = MemoryByteStore::new();
    // Geographic WGS84 with VerticalUnitsGeoKey = international feet.
    let keys = [
        1u16, 1, 1, 3, 1024, 0, 1, 2, 2048, 0, 1, 4326, 4099, 0, 1, 9002,
    ];
    let tif = cogzilla_tiff::fixture::RawTiffBuilder::new(16, 16)
        .scale_tiepoint([1., 1., 0.], vec![0., 0., 0., 0., 16., 0.])
        .extra_tag(34735, 3, keys.len() as u32, keys.into_iter().flat_map(u16::to_le_bytes).collect())
        .gdal_metadata(r#"<GDALMetadata><Item name="SCALE" role="scale" sample="0">2</Item><Item name="OFFSET" role="offset" sample="0">10</Item></GDALMetadata>"#)
        .pixels_f32(&[495.; 256])
        .build();
    store.insert("mem://feet.tif", tif);
    let ctx = TilerContext::new(store, 1024 * 1024);
    let dem = prefetch_dem_for_points(&ctx, "mem://feet.tif", &[(2.5, 12.5)], 5.0)
        .await
        .unwrap();
    let height = dem.sample_lonlat(2.5, 12.5).unwrap();
    // 495 * 2 + 10 = 1000 ft = 304.8 m.
    assert!((height - (304.8 + 5.0)).abs() < 1e-9, "got {height}");
}

/// #3189: at a fixed height the footprint ends at the outer pixel edges; with a DEM it may move.
#[test]
fn fixed_height_rpc_contact_is_outside_3189() {
    for pixel_is_area in [true, false] {
        let mut rpc = sample_rpc();
        rpc.pixel_is_area = pixel_is_area;
        let model = RpcModel::new(rpc).unwrap();
        let (samp, line) = model.corner_to_rpc_samp_line(0.0, 50.0);
        let (west, lat) = model.inverse_pixel_h(samp, line, 250.0);
        let hits = |west_offset: f64, height| {
            let east = west + west_offset;
            tile_box_intersects_rpc(
                &model,
                100,
                100,
                height,
                &CrsModel::WGS84,
                [east - 1e-4, lat - 5e-5, east, lat + 5e-5],
            )
        };
        assert!(!hits(0.0, Some(250.0)), "area={pixel_is_area} contact");
        assert!(!hits(-1e-3, Some(250.0)), "area={pixel_is_area} near miss");
        assert!(hits(5e-5, Some(250.0)), "area={pixel_is_area} overlap");
        assert!(hits(-1e-3, None), "area={pixel_is_area} DEM");
    }
}

/// #3189: a one-pixel strip, affine in lon/lat, crosses the box between lattice points and anchors.
#[test]
fn narrow_fixed_height_rpc_crossing_a_tile_is_covered_3189() {
    let model = RpcModel::new(sample_rpc()).unwrap();
    // One column of the 100 x 100 image: lon [10.0, 10.02], lat [44, 46].
    let hits = |west: f64| {
        let tb = [west, 45.2, west + 0.5, 45.4];
        tile_box_intersects_rpc(&model, 1, 100, 250.0, &CrsModel::WGS84, tb)
    };
    assert!(hits(10.0));
    assert!(!hits(10.02));
    assert!(!hits(9.5));
}
