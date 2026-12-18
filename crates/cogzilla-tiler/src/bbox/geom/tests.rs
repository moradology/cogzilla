use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
};
#[cfg(feature = "zonal")]
use cogzilla_zonal::PolygonMask;

use crate::bbox::coord_map::BboxCoordMap;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::ortho::OrthoOptions;

use super::{BboxGridGeomParams, build_bbox_grid_geom, is_separable_crs, select_ifd_for_bbox};

fn make_cog(
    w: u32,
    h: u32,
    bbox: [f64; 4],
    epsg: u16,
    tile_size: Option<u32>,
    overviews: bool,
) -> Vec<u8> {
    let mut raw = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for y in 0..h {
        for x in 0..w {
            let v = (y * w + x) as f32;
            raw.extend_from_slice(&v.to_le_bytes());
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
            bbox,
            epsg,
            return_mask: false,
            options: GeoTiffWriteOptions {
                tile_size,
                overviews,
                ..GeoTiffWriteOptions::default()
            },
        },
    )
    .to_vec()
}

async fn open_cog(
    key: &str,
    bytes: Vec<u8>,
) -> (TilerContext<MemoryByteStore>, Arc<cogzilla_io::OpenedCog>) {
    let store = MemoryByteStore::new();
    store.insert(key, bytes);
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(key).await.expect("open synthetic COG");
    (ctx, cog)
}

#[test]
fn is_separable_crs_classifies_cylindrical_and_projected_models() {
    assert!(is_separable_crs(wgs84_ref()));
    assert!(is_separable_crs(&CrsModel::WEB_MERCATOR));
    assert!(is_separable_crs(&CrsModel::WORLD_MERCATOR));
    let ease2 = CrsModel::from_epsg(6933).expect("EPSG:6933 CylindricalEqualArea");
    assert!(is_separable_crs(&ease2));

    let utm10n = CrsModel::from_epsg(32610).expect("EPSG:32610 UTM 10N");
    let polar = CrsModel::from_epsg(3413).expect("EPSG:3413 Polar Stereographic");
    let albers = CrsModel::from_epsg(5070).expect("EPSG:5070 Albers");
    assert!(!is_separable_crs(&utm10n));
    assert!(!is_separable_crs(&polar));
    assert!(!is_separable_crs(&albers));
}

#[tokio::test]
async fn metatile_overview_threshold_on_adjacent_reprojected_grids() {
    // The 2x UTM overview has 37 km pixels. A 20-degree tile near the
    // central meridian selects full resolution, while its eastern neighbor
    // crosses the overview threshold at the same destination pixel size.
    let bytes = make_cog(
        64,
        64,
        [0., 0., 1_184_000., 1_184_000.],
        32631,
        Some(16),
        true,
    );
    let (ctx, cog) = open_cog("mem://overview-threshold", bytes).await;
    let reader = crate::CogReader::from_opened(Arc::new(ctx), cog);
    let plan = crate::RenderPlan {
        format: crate::TilerOutputFormat::Raster(crate::OutputFormat::RawRgba),
        ..Default::default()
    };
    let overview = |left, right, width| {
        let grid =
            crate::GeoBox::from_bbox([left, -10., right, 10.], CrsModel::WGS84, width, 64).unwrap();
        reader.rgba_overview(&grid, &plan).unwrap()
    };
    assert_eq!(overview(-7., 13., 64), 0);
    assert_eq!(overview(13., 33., 64), 1);
    assert_eq!(overview(-7., 33., 128), 0);
}

#[tokio::test]
async fn select_ifd_for_bbox_overviews_native_preview_and_crs_variants() {
    let bytes = make_cog(64, 64, [0.0, 0.0, 64.0, 64.0], 4326, Some(16), true);
    let (ctx, cog) = open_cog("mem://geom_ov.tif", bytes).await;
    assert!(cog.index.ifds.len() >= 2, "expected overview IFDs");

    // Full resolution -> IFD 0
    let (crs, ifd_fine, dlx, dly, rx, ry) = select_ifd_for_bbox(
        &ctx,
        &cog,
        [0.0, 0.0, 64.0, 64.0],
        wgs84_ref(),
        false,
        64,
        64,
    )
    .expect("fine select_ifd");
    assert_eq!(crs, CrsModel::WGS84);
    assert_eq!(ifd_fine, 0);
    assert!((dlx - 1.0).abs() < 1e-9 && (dly - 1.0).abs() < 1e-9);
    assert!((rx - 1.0).abs() < 1e-6 && (ry - 1.0).abs() < 1e-6);

    // Coarse request -> selects overview IFD (> 0)
    let (_, ifd_coarse, _, _, c_rx, c_ry) = select_ifd_for_bbox(
        &ctx,
        &cog,
        [0.0, 0.0, 64.0, 64.0],
        wgs84_ref(),
        false,
        16,
        16,
    )
    .expect("coarse select_ifd");
    assert!(ifd_coarse > 0, "expected overview IFD, got {ifd_coarse}");
    assert!((c_rx - 4.0).abs() < 1e-6 && (c_ry - 4.0).abs() < 1e-6);

    // Native preview at 16x16 also picks overview and computes rx = 4.0
    let (_, np_ifd, _, _, np_rx, np_ry) = select_ifd_for_bbox(
        &ctx,
        &cog,
        [0.0, 0.0, 64.0, 64.0],
        wgs84_ref(),
        true,
        16,
        16,
    )
    .expect("native preview select_ifd");
    assert!(np_ifd > 0);
    assert!((np_rx - 4.0).abs() < 1e-6 && (np_ry - 4.0).abs() < 1e-6);

    // EPSG:3857 destination CRS
    let (x0, y0) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(10.0, 10.0);
    let (x1, y1) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(30.0, 30.0);
    let (_, _, _, _, m_rx, m_ry) = select_ifd_for_bbox(
        &ctx,
        &cog,
        [x0, y0, x1, y1],
        &CrsModel::WEB_MERCATOR,
        false,
        32,
        32,
    )
    .expect("3857 select_ifd");
    assert!(m_rx.is_finite() && m_rx > 0.0);
    assert!(m_ry.is_finite() && m_ry > 0.0);

    // Projected non-3857 destination CRS (UTM 31N covers 0..6°E)
    let utm31n = CrsModel::from_epsg(32631).expect("UTM 31N");
    let (ux0, uy0) = utm31n.from_lonlat_deg_raw(1.0, 10.0);
    let (ux1, uy1) = utm31n.from_lonlat_deg_raw(5.0, 14.0);
    let (_, _, _, _, u_rx, u_ry) =
        select_ifd_for_bbox(&ctx, &cog, [ux0, uy0, ux1, uy1], &utm31n, false, 16, 16)
            .expect("UTM dst select_ifd");
    assert!(u_rx.is_finite() && u_rx > 0.0);
    assert!(u_ry.is_finite() && u_ry > 0.0);
}

#[tokio::test]
async fn select_ifd_for_bbox_antimeridian_wrap_and_utm_out_of_domain_fallback() {
    // 1. Antimeridian wrap: bbox [175, -5, 185, 5] spans 10° across 180°
    let geo_bytes = make_cog(16, 16, [170.0, -10.0, 180.0, 10.0], 4326, None, false);
    let (ctx, geo_cog) = open_cog("mem://antimeridian.tif", geo_bytes).await;
    let (_, _, dlx, dly, rx, ry) = select_ifd_for_bbox(
        &ctx,
        &geo_cog,
        [175.0, -5.0, 185.0, 5.0],
        wgs84_ref(),
        false,
        10,
        10,
    )
    .expect("antimeridian select_ifd");
    assert!((dlx - 1.0).abs() < 1e-9 && (dly - 1.0).abs() < 1e-9);
    // Wrapped dx1 must be ~1.0° (NOT ~359°!)
    assert!(
        (rx - 1.0).abs() < 1e-4,
        "expected wrapped rx ~1.0, got {rx}"
    );
    assert!((ry - 1.0).abs() < 1e-4, "expected ry ~1.0, got {ry}");

    // 2. UTM 10N (~ -123° lon) queried with global bbox [-180, -60, 180, 60]:
    // center (0, 0) is >75° away from UTM 10N central meridian, forcing raster-center fallback.
    let utm_bytes = make_cog(
        32,
        32,
        [500_000.0, 4_100_000.0, 564_000.0, 4_164_000.0],
        32610,
        None,
        false,
    );
    let (u_ctx, utm_cog) = open_cog("mem://utm10_fallback.tif", utm_bytes).await;
    let (_, _, _, _, u_rx, u_ry) = select_ifd_for_bbox(
        &u_ctx,
        &utm_cog,
        [-180.0, -60.0, 180.0, 60.0],
        wgs84_ref(),
        false,
        64,
        32,
    )
    .expect("UTM out-of-domain center probe fallback");
    assert!(
        u_rx.is_finite() && u_rx > 0.0 && u_ry.is_finite() && u_ry > 0.0,
        "expected finite positive fallback resolution, got ({u_rx}, {u_ry})"
    );
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn build_bbox_grid_geom_native_preview_and_separable_masked_paths() {
    let bytes = make_cog(64, 64, [0.0, 0.0, 64.0, 64.0], 4326, Some(16), false);
    let (ctx, cog) = open_cog("mem://sep_geom.tif", bytes).await;
    let ortho = OrthoOptions::default();

    // 1. Native preview 32x32
    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = select_ifd_for_bbox(
        &ctx,
        &cog,
        [0.0, 0.0, 64.0, 64.0],
        wgs84_ref(),
        true,
        32,
        32,
    )
    .unwrap();
    let np = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox: [0.0, 0.0, 64.0, 64.0],
            dst_affine: None,
            dst_crs: wgs84_ref(),
            native_preview: true,
            w: 32,
            h: 32,
            dlx,
            dly,
            target_rx,
            target_ry,
            poly_mask: None,
            resample: ResampleMode::Nearest,
            halo_out_px: 0,
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await
    .expect("native preview geom");
    assert!((np.footprint_sx - 2.0).abs() < 1e-5);
    assert!((np.footprint_sy - 2.0).abs() < 1e-5);
    match &np.coord_map {
        BboxCoordMap::Separable { u_cols, v_rows } => {
            assert_eq!(u_cols.len(), 32);
            assert_eq!(v_rows.len(), 32);
            assert!((u_cols[0] - 0.5).abs() < 1e-5);
            assert!((u_cols[31] - 62.5).abs() < 1e-5);
        }
        other => panic!("expected Separable for native preview, got {other:?}"),
    }

    // 2. Separable sub-bbox [16, 16, 48, 48] at 32x32 -> covers internal tiles 1..=2
    let sub_bbox = [16.0, 16.0, 48.0, 48.0];
    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) =
        select_ifd_for_bbox(&ctx, &cog, sub_bbox, wgs84_ref(), false, 32, 32).unwrap();
    let sep = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox: sub_bbox,
            dst_affine: None,
            dst_crs: wgs84_ref(),
            native_preview: false,
            w: 32,
            h: 32,
            dlx,
            dly,
            target_rx,
            target_ry,
            poly_mask: None,
            resample: ResampleMode::Nearest,
            halo_out_px: 0,
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await
    .expect("separable sub-bbox geom");
    assert!(matches!(sep.coord_map, BboxCoordMap::Separable { .. }));
    assert_eq!((sep.tx0, sep.tx1, sep.ty0, sep.ty1), (1, 2, 1, 2));
    assert_eq!((sep.grid_w, sep.grid_h), (2, 2));

    // 3. Separable with partial PolygonMask inside sub_bbox
    let (poly_in, _) = PolygonMask::from_geojson(&serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[20.0, 20.0], [30.0, 20.0], [30.0, 30.0], [20.0, 30.0], [20.0, 20.0]]]
    }))
    .expect("polygon mask");
    let masked = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox: sub_bbox,
            dst_affine: None,
            dst_crs: wgs84_ref(),
            native_preview: false,
            w: 32,
            h: 32,
            dlx,
            dly,
            target_rx,
            target_ry,
            poly_mask: Some(&poly_in),
            resample: ResampleMode::Nearest,
            halo_out_px: 0,
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await
    .expect("separable masked geom");
    assert!(matches!(
        masked.coord_map,
        BboxCoordMap::SeparableMasked { .. }
    ));
    // Pixel (9, 22) -> lon=25.5, lat=25.5 (inside [20..30, 20..30]); pixel (0, 0) -> lon=16.5, lat=47.5 (outside)
    let (u_in, v_in) = masked.coord_map.uv(9, 22, 32, 32);
    let (u_out, v_out) = masked.coord_map.uv(0, 0, 32, 32);
    assert!(
        u_in.is_finite() && v_in.is_finite(),
        "inside polygon should be finite"
    );
    assert!(
        u_out.is_nan() && v_out.is_nan(),
        "outside polygon should be NaN"
    );

    // 4. Disjoint PolygonMask inside an overlapping bbox -> empty_but_overlapping collapses tile range to (0,0,0,0)
    let (poly_disjoint, _) = PolygonMask::from_geojson(&serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
    }))
    .expect("disjoint polygon");
    let empty_masked = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox: sub_bbox,
            dst_affine: None,
            dst_crs: wgs84_ref(),
            native_preview: false,
            w: 32,
            h: 32,
            dlx,
            dly,
            target_rx,
            target_ry,
            poly_mask: Some(&poly_disjoint),
            resample: ResampleMode::Nearest,
            halo_out_px: 0,
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await
    .expect("disjoint mask inside overlapping bbox should not error");
    assert_eq!(
        (
            empty_masked.tx0,
            empty_masked.tx1,
            empty_masked.ty0,
            empty_masked.ty1
        ),
        (0, 0, 0, 0)
    );
}

#[tokio::test]
async fn build_bbox_grid_geom_non_separable_grid2d_and_out_of_bounds_error() {
    let utm_bytes = make_cog(
        32,
        32,
        [500_000.0, 4_100_000.0, 516_000.0, 4_116_000.0],
        32610,
        Some(16),
        false,
    );
    let (ctx, cog) = open_cog("mem://utm_grid2d.tif", utm_bytes).await;
    let ortho = OrthoOptions::default();

    // Compute WGS84 bounds of the UTM raster center
    let utm10 = CrsModel::from_epsg(32610).unwrap();
    let (lon0, lat0) = utm10.to_lonlat_deg_raw(504_000.0, 4_104_000.0);
    let (lon1, lat1) = utm10.to_lonlat_deg_raw(512_000.0, 4_112_000.0);
    let center_bbox = [
        lon0.min(lon1),
        lat0.min(lat1),
        lon0.max(lon1),
        lat0.max(lat1),
    ];

    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) =
        select_ifd_for_bbox(&ctx, &cog, center_bbox, wgs84_ref(), false, 16, 16)
            .expect("select_ifd for UTM");
    let geom = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox: center_bbox,
            dst_affine: None,
            dst_crs: wgs84_ref(),
            native_preview: false,
            w: 16,
            h: 16,
            dlx,
            dly,
            target_rx,
            target_ry,
            poly_mask: None,
            resample: ResampleMode::Bilinear,
            halo_out_px: 0,
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await
    .expect("UTM -> Geographic Grid2D geom");
    assert!(
        matches!(geom.coord_map, BboxCoordMap::Grid2D { .. }),
        "expected Grid2D for smooth UTM->Geo, got {:?}",
        geom.coord_map
    );
    let (cu, cv) = geom.coord_map.uv(8, 8, 16, 16);
    assert!(
        (cu - 16.0).abs() < 2.0 && (cv - 16.0).abs() < 2.0,
        "expected center UV near (16, 16), got ({cu}, {cv})"
    );

    // Request completely outside UTM raster bounds -> NotFound
    let oob_bbox = [10.0, 10.0, 20.0, 20.0];
    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) =
        select_ifd_for_bbox(&ctx, &cog, oob_bbox, wgs84_ref(), false, 8, 8)
            .expect("select_ifd OOB");
    let err = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox: oob_bbox,
            dst_affine: None,
            dst_crs: wgs84_ref(),
            native_preview: false,
            w: 8,
            h: 8,
            dlx,
            dly,
            target_rx,
            target_ry,
            poly_mask: None,
            resample: ResampleMode::Nearest,
            halo_out_px: 0,
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await
    .err()
    .expect("OOB bbox must fail with NotFound");
    assert!(
        matches!(&err, TilerError::OutOfBounds(m) if m.contains("outside dataset bounds")),
        "expected OutOfBounds outside dataset bounds, got {err:?}"
    );
}

#[tokio::test]
async fn build_bbox_grid_geom_resample_margins_halo_and_widened_kernel() {
    // 64x64 tiled COG with 16x16 internal tiles (4x4 tile grid) over [0, 0, 64, 64].
    // Tile (1, 1) spans source pixels u=[16..32), v=[16..32) -> lon=[16..32), lat=[32..48).
    let bytes = make_cog(64, 64, [0.0, 0.0, 64.0, 64.0], 4326, Some(16), false);
    let (ctx, cog) = open_cog("mem://margins_geom.tif", bytes).await;
    let ortho = OrthoOptions::default();

    // Interior of tile (1, 1) near its edges: [16.5, 32.5, 31.5, 47.5] at 15x15 (1:1 scale)
    let inner_bbox = [16.5, 32.5, 31.5, 47.5];
    let (crs, ifd_idx, dlx, dly, rx, ry) =
        select_ifd_for_bbox(&ctx, &cog, inner_bbox, wgs84_ref(), false, 15, 15).unwrap();

    let make_params = |resample, halo_out_px| BboxGridGeomParams {
        crs: &crs,
        ifd_idx,
        bbox: inner_bbox,
        dst_affine: None,
        dst_crs: wgs84_ref(),
        native_preview: false,
        w: 15,
        h: 15,
        dlx,
        dly,
        target_rx: rx,
        target_ry: ry,
        poly_mask: None,
        resample,
        halo_out_px,
        ortho: &ortho,
        rpc_ctx: None,
    };

    // Nearest without halo stays strictly inside tile (1, 1)
    let nearest = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        make_params(ResampleMode::Nearest, 0),
    )
    .await
    .unwrap();
    assert!(!nearest.widen_kernel);
    assert_eq!(
        (nearest.tx0, nearest.tx1, nearest.ty0, nearest.ty1),
        (1, 1, 1, 1)
    );

    // Lanczos margin (lo=2, hi=3) crosses boundaries into neighboring tiles 0..=2
    let lanczos = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        make_params(ResampleMode::Lanczos, 0),
    )
    .await
    .unwrap();
    assert_eq!(
        (lanczos.tx0, lanczos.tx1, lanczos.ty0, lanczos.ty1),
        (0, 2, 0, 2)
    );

    // Nearest with halo_out_px=2 also expands into neighboring tiles 0..=2
    let halo = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        make_params(ResampleMode::Nearest, 2),
    )
    .await
    .unwrap();
    assert_eq!((halo.tx0, halo.tx1, halo.ty0, halo.ty1), (0, 2, 0, 2));

    // 4x downscale over tile (1, 1) with Bilinear triggers kernel widening
    let tile_bbox = [16.0, 32.0, 32.0, 48.0];
    let (crs, ifd_idx, dlx, dly, rx, ry) =
        select_ifd_for_bbox(&ctx, &cog, tile_bbox, wgs84_ref(), false, 4, 4).unwrap();
    let widened = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox: tile_bbox,
            dst_affine: None,
            dst_crs: wgs84_ref(),
            native_preview: false,
            w: 4,
            h: 4,
            dlx,
            dly,
            target_rx: rx,
            target_ry: ry,
            poly_mask: None,
            resample: ResampleMode::Bilinear,
            halo_out_px: 0,
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await
    .unwrap();
    assert!(
        widened.widen_kernel,
        "4x Bilinear downscale should widen kernel"
    );
    assert!((widened.footprint_sx - 4.0).abs() < 1e-4);
    assert_eq!(
        (widened.tx0, widened.tx1, widened.ty0, widened.ty1),
        (0, 2, 0, 2)
    );

    // Footprint mode (Average) at 4x downscale uses exact footprint bounds without kernel widening
    let avg = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox: tile_bbox,
            dst_affine: None,
            dst_crs: wgs84_ref(),
            native_preview: false,
            w: 4,
            h: 4,
            dlx,
            dly,
            target_rx: rx,
            target_ry: ry,
            poly_mask: None,
            resample: ResampleMode::Average,
            halo_out_px: 0,
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await
    .unwrap();
    assert!(!avg.widen_kernel);
    assert_eq!((avg.tx0, avg.tx1, avg.ty0, avg.ty1), (1, 1, 1, 1));
}

fn wgs84_ref() -> &'static CrsModel {
    static W: std::sync::OnceLock<CrsModel> = std::sync::OnceLock::new();
    W.get_or_init(|| CrsModel::WGS84)
}

#[tokio::test]
async fn antimeridian_read_on_global_cog_splits_into_two_column_runs() {
    // Small real COG, then patched to look like a global 86,400 x 43,200 EPSG:4326 raster with
    // 512-px blocks (169 x 85 blocks) so only planning (not fetching) is exercised.
    let (ctx, cog) = open_cog(
        "mem://global.tif",
        make_cog(64, 64, [-180.0, -90.0, 180.0, 90.0], 4326, Some(16), false),
    )
    .await;
    let mut idx = (*cog.index).clone();
    let mut ifds = (*idx.ifds).to_vec();
    let ifd = &mut ifds[0];
    ifd.width = 86_400;
    ifd.height = 43_200;
    ifd.tile_width = 512;
    ifd.tile_height = 512;
    ifd.tiles_across = 86_400u32.div_ceil(512);
    ifd.tiles_down = 43_200u32.div_ceil(512);
    ifd.pixel_to_crs.a = 360.0 / 86_400.0;
    ifd.pixel_to_crs.c = -180.0;
    ifd.pixel_to_crs.e = -180.0 / 43_200.0;
    ifd.pixel_to_crs.f = 90.0;
    ifd.crs_to_pixel.a = 240.0;
    ifd.crs_to_pixel.c = 43_200.0;
    ifd.crs_to_pixel.e = -240.0;
    ifd.crs_to_pixel.f = 21_600.0;
    let tiles_across = ifd.tiles_across;
    idx.ifds = ifds.into();
    let cog = Arc::new(cogzilla_io::OpenedCog::from_index(
        777_001,
        "mem://global.tif",
        idx,
    ));

    let bbox = [179.0, -5.0, 181.0, 0.0];
    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) =
        select_ifd_for_bbox(&ctx, &cog, bbox, wgs84_ref(), false, 480, 1200).unwrap();
    let ortho = OrthoOptions::default();
    let geom = build_bbox_grid_geom(
        &ctx,
        &Default::default(),
        &cog,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox,
            dst_affine: None,
            dst_crs: wgs84_ref(),
            native_preview: false,
            w: 480,
            h: 1200,
            dlx,
            dly,
            target_rx,
            target_ry,
            poly_mask: None,
            resample: ResampleMode::Nearest,
            halo_out_px: 0,
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await
    .expect("antimeridian geom");

    // The single [tx0, tx1] rectangle spans the globe (500+ blocks, right at the 512 cap)...
    assert!(
        geom.grid_w * geom.grid_h > 500,
        "{}x{}",
        geom.grid_w,
        geom.grid_h
    );
    // ...but only the two edge runs are actually fetched.
    let (a, b) = geom.hole_cols.expect("hole between the two edge runs");
    assert_eq!((geom.tx0, geom.tx1), (0, tiles_across - 1));
    assert!(a > 0 && b < tiles_across - 1);
    let fetched = (geom.grid_w - (b - a + 1)) * geom.grid_h;
    assert!((4..=16).contains(&fetched), "fetched {fetched} blocks");
}

#[test]
fn antimeridian_hole_ignores_small_gaps_and_contiguous_reads() {
    let bounds = |u: f32| (u as u32, u as u32);
    // Two edge runs on a 100-column raster (tile width 1): gap of 98 > 50.
    assert_eq!(
        super::antimeridian_hole_iter(
            [0.0f32, 1.0, 98.0, 99.0].into_iter(),
            f32::is_finite,
            (0, 99),
            100,
            1,
            bounds
        ),
        Some((2, 97))
    );
    // Contiguous read: no hole.
    assert_eq!(
        super::antimeridian_hole_iter(
            [10.0f32, 11.0, 12.0].into_iter(),
            f32::is_finite,
            (10, 12),
            100,
            1,
            bounds
        ),
        None
    );
    // Gap not exceeding half the columns: no hole.
    assert_eq!(
        super::antimeridian_hole_iter(
            [0.0f32, 40.0].into_iter(),
            f32::is_finite,
            (0, 40),
            100,
            1,
            bounds
        ),
        None
    );
}

#[test]
fn tile_window_clamps_partial_holes_and_enforces_block_budget() {
    use crate::bbox::resolved_grid::TileWindow;
    let w = TileWindow::new(5, 0, 14, 1); // 10 x 2 = 20 blocks
    assert_eq!(w.grid_len(), 20);
    assert_eq!(w.fetched_len(None), 20);
    // Hole [0..=7] overlaps only [5..=7] (3 cols) inside [5..=14] -> 7 * 2 = 14 active blocks.
    assert_eq!(w.fetched_len(Some((0, 7))), 14);
    // Hole completely outside window -> all 20 blocks active.
    assert_eq!(w.fetched_len(Some((20, 30))), 20);
    assert!(w.check_budget(1, None, "").is_ok());

    let huge = TileWindow::new(0, 0, 99, 99); // 10,000 blocks > MAX_BLOCKS_PER_REQUEST
    assert!(huge.check_budget(1, None, "").is_err());
    // Multi-plane planar budget multiplies by plane count before allocating.
    let planar = TileWindow::new(0, 0, 15, 15); // 256 blocks
    assert!(planar.check_budget(1, None, "").is_ok());
    assert!(planar.check_budget(3, None, "").is_err());
}

#[test]
fn direct_grid_coord_f64_preserves_full_f64_precision() {
    // 0.5 * (10 / 3) - 0.5 = 7/6 is not exactly representable in f32; must keep full f64.
    let c = super::direct_grid_fractional_center_f64(0, 10, 3);
    let expected = 0.5_f64 * (10.0_f64 / 3.0_f64) - 0.5_f64;
    assert_eq!(c, expected);
    assert_ne!(c, (c as f32) as f64);
}

#[test]
fn antimeridian_gap_matches_bitmap_oracle_and_prunes_169x3_exact_window_3367() {
    // Reference bitmap oracle for N = 2..=10 across subwindows and covered-bit masks.
    for n in 2..=10u32 {
        for tx0 in 0..n {
            for tx1 in tx0..n {
                let width = tx1 - tx0 + 1;
                for mask in 1u32..(1u32 << width) {
                    let mut gap = super::AntimeridianGap::new(tx0, tx1);
                    let mut covered = vec![false; width as usize];
                    for bit in 0..width {
                        if (mask & (1 << bit)) != 0 {
                            covered[bit as usize] = true;
                            gap.cover(tx0 + bit, tx0 + bit);
                        }
                    }
                    let (mut best, mut start) = (None::<(u32, u32)>, None::<u32>);
                    for (i, &c) in covered.iter().chain(std::iter::once(&true)).enumerate() {
                        let t = tx0 + i as u32;
                        match (c, start) {
                            (false, None) => start = Some(t),
                            (true, Some(a)) => {
                                if best.is_none_or(|(x, y)| t - a > y - x + 1) {
                                    best = Some((a, t - 1));
                                }
                                start = None;
                            }
                            _ => {}
                        }
                    }
                    let expected = best.filter(|&(a, b)| b - a + 1 > n / 2);
                    assert_eq!(
                        gap.hole(n),
                        expected,
                        "mismatch for n={n}, window={tx0}..={tx1}, mask={mask:#b}"
                    );
                }
            }
        }
    }

    // Synthetic 169x3 antimeridian wrap using production `ResampleMode::Nearest.fetch_bounds`
    // with centers [0.0, 168.0] -> columns 0 and 168 covered -> 6 active blocks (12 for 2 planar).
    let u_cols = [0.0_f64, 168.0_f64];
    let hole =
        super::antimeridian_hole_iter(u_cols.into_iter(), f64::is_finite, (0, 168), 169, 1, |u| {
            ResampleMode::Nearest.fetch_bounds(u, u, 1.0, false, 0, 169)
        });
    assert_eq!(hole, Some((1, 167)));
    let w = crate::bbox::resolved_grid::TileWindow::new(0, 0, 168, 2);
    assert_eq!(w.grid_len(), 507);
    assert_eq!(w.fetched_len(hole), 6);
    assert_eq!(w.check_budget(1, hole, "").unwrap(), 6);
    assert_eq!(w.check_budget(2, hole, "").unwrap(), 12);

    // Physical-slot admission rejects a 100,000 x 256 sparse hole rectangle even though only 512
    // active blocks would be fetched.
    let sparse_bomb = crate::bbox::resolved_grid::TileWindow::new(0, 0, 99_999, 255);
    assert_eq!(sparse_bomb.fetched_len(Some((1, 99_998))), 512);
    assert!(sparse_bomb.check_budget(1, Some((1, 99_998)), "").is_err());
}

#[test]
fn exact_coords_axes_row_matches_dense_bit_for_bit_3367() {
    let u = vec![0.25_f64, 1.5, 2.75, 10.125];
    let v = vec![3.5_f64, 4.25, 5.75];
    let axes = super::ExactCoords::Axes {
        u: u.clone(),
        v: v.clone(),
    };
    let mut dense_u = Vec::with_capacity(u.len() * v.len());
    let mut dense_v = Vec::with_capacity(u.len() * v.len());
    for &vv in &v {
        dense_u.extend_from_slice(&u);
        dense_v.extend(std::iter::repeat_n(vv, u.len()));
    }
    let dense = super::ExactCoords::Dense {
        u: dense_u,
        v: dense_v,
    };
    for py in 0..v.len() {
        let ra = axes.row(py, u.len());
        let rd = dense.row(py, u.len());
        for px in 0..u.len() {
            assert_eq!(ra.u[px].to_bits(), rd.u[px].to_bits());
            assert_eq!(
                ra.v[px * ra.v_step].to_bits(),
                rd.v[px * rd.v_step].to_bits()
            );
        }
    }
}
