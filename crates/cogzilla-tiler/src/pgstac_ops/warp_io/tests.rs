use super::*;
use cogzilla_io::MemoryByteStore;
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
};
use cogzilla_zonal::PolygonMaskCrsExt;

fn lonlat_to_mercator_m(lon: f64, lat: f64) -> (f64, f64) {
    CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(lon, lat)
}

#[allow(clippy::too_many_arguments)]
fn make_cog(
    values: &[f64],
    bands: usize,
    w: u32,
    h: u32,
    kind: SampleType,
    nodata: Option<f64>,
    bbox: [f64; 4],
    epsg: u16,
) -> Vec<u8> {
    write_geotiff_typed_f64_with_nodata_and_options(
        values,
        bands,
        kind,
        nodata,
        GeoTiffGridSpec {
            width: w,
            height: h,
            bbox,
            epsg,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec()
}

#[tokio::test]
async fn warp_nearest_rejects_unrepresentable_nodata_and_handles_out_of_bounds() {
    let store = MemoryByteStore::new();
    let vals: Vec<f64> = (0..32).map(|i| f64::from(i % 200)).collect();
    store.insert(
        "mem://warp_io_u8_oob.tif",
        make_cog(
            &vals,
            2,
            4,
            4,
            SampleType::Uint8,
            None,
            [0.0, 0.0, 4.0, 4.0],
            4326,
        ),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = tiler.open_cog("mem://warp_io_u8_oob.tif").await.unwrap();
    let crs = tiler.get_or_build_crs(&cog).unwrap();

    // nodata = 300.0 cannot fit in UInt8 -> BadRequest.
    let err = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata: Some(300.0),
        },
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // Out-of-bounds returns all-NaN for requested bands and empty Vec for skipped bands.
    let planes = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [20.0, 20.0, 24.0, 24.0],
            mercator: false,
            size: (3, 2),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[2],
            every_pixel: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(planes.len(), 2);
    assert!(planes[0].is_empty());
    assert_eq!(planes[1].len(), 6);
    assert!(planes[1].iter().all(|v| v.is_nan()));
}

#[tokio::test]
async fn warp_nearest_direct_blocks_mercator_pool_only_and_nodata_override() {
    let store = MemoryByteStore::new();
    // 2-band 4x4 Float32 COG with own nodata = -999.0 (pixel 0 is NaN -> encoded as -999.0).
    // Band 1: [NaN, 1, 2, ..., 15]; Band 2: [100, 101, ..., 115]
    let mut vals = Vec::with_capacity(32);
    for i in 0..16 {
        vals.push(if i == 0 { f64::NAN } else { i as f64 });
    }
    for i in 0..16 {
        vals.push(100.0 + i as f64);
    }
    store.insert(
        "mem://warp_io_f32_2band.tif",
        make_cog(
            &vals,
            2,
            4,
            4,
            SampleType::Float32,
            Some(-999.0),
            [0.0, 0.0, 4.0, 4.0],
            4326,
        ),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = tiler.open_cog("mem://warp_io_f32_2band.tif").await.unwrap();
    let crs = tiler.get_or_build_crs(&cog).unwrap();

    // Direct path, pool=false, all bands, native nodata respected.
    let direct = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: true,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(direct.len(), 2);
    assert!(direct[0][0].is_nan());
    assert!((direct[0][1] - 1.0).abs() < 1e-5);
    assert!((direct[0][15] - 15.0).abs() < 1e-5);
    assert!((direct[1][0] - 100.0).abs() < 1e-5);

    // Blocks path with pool=true produces matching values.
    let blocks = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Blocks,
            unscale: false,
            pool: true,
            only: &[],
            every_pixel: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert!(blocks[0][0].is_nan());
    assert!((blocks[0][1] - 1.0).abs() < 1e-5);
    assert!((blocks[1][15] - 115.0).abs() < 1e-5);

    // Nodata override to 5.0: pixel with value 5.0 becomes NaN, while original -999.0 is restored!
    let overridden = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[1],
            every_pixel: false,
            nodata: Some(5.0),
        },
    )
    .await
    .unwrap();
    assert_eq!(overridden[0].len(), 16);
    assert!(overridden[1].is_empty());
    assert!((overridden[0][0] - (-999.0)).abs() < 1e-4);
    assert!(overridden[0][5].is_nan());
    assert!((overridden[0][6] - 6.0).abs() < 1e-5);

    // Web Mercator bounds covering [0, 0, 4, 4] deg.
    let (x0, y0) = lonlat_to_mercator_m(0.0, 0.0);
    let (x1, y1) = lonlat_to_mercator_m(4.0, 4.0);
    let merc = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [x0, y0, x1, y1],
            mercator: true,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[2],
            every_pixel: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert!(merc[0].is_empty());
    assert_eq!(merc[1].len(), 16);
    assert!(merc[1].iter().all(|v| (100.0..=115.0).contains(v)));
}

#[tokio::test]
async fn warp_nearest_f64_preserves_double_precision_and_handles_oob_and_nodata() {
    let store = MemoryByteStore::new();
    let base = 1_000_000_000.25_f64;
    let vals: Vec<f64> = (0..16).map(|i| base + f64::from(i)).collect();
    store.insert(
        "mem://warp_io_f64_prec.tif",
        make_cog(
            &vals,
            1,
            4,
            4,
            SampleType::Float64,
            None,
            [0.0, 0.0, 4.0, 4.0],
            4326,
        ),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = tiler.open_cog("mem://warp_io_f64_prec.tif").await.unwrap();
    let crs = tiler.get_or_build_crs(&cog).unwrap();

    let planes = warp_nearest_f64(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: true,
            nodata: Some(base + 3.0),
        },
    )
    .await
    .unwrap();
    assert_eq!(planes.len(), 1);
    assert!((planes[0][0] - base).abs() < 1e-9);
    assert!((planes[0][1] - (base + 1.0)).abs() < 1e-9);
    assert!(planes[0][3].is_nan());
    assert!((planes[0][15] - (base + 15.0)).abs() < 1e-9);

    // Out-of-bounds returns all-NaN f64 plane.
    let oob = warp_nearest_f64(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [50.0, 50.0, 54.0, 54.0],
            mercator: false,
            size: (2, 2),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(oob.len(), 1);
    assert_eq!(oob[0].len(), 4);
    assert!(oob[0].iter().all(|v| v.is_nan()));
}

#[tokio::test]
async fn resampled_planes_and_f64_support_wgs84_mercator_and_polygon_mask() {
    let store = MemoryByteStore::new();
    let base = 1_000_000_000.5_f64;
    let mut vals = Vec::with_capacity(32);
    for i in 0..16 {
        vals.push(base + f64::from(i));
    }
    for i in 0..16 {
        vals.push(10.0 + f64::from(i));
    }
    store.insert(
        "mem://warp_io_resampled_wgs84.tif",
        make_cog(
            &vals,
            2,
            4,
            4,
            SampleType::Float64,
            None,
            [0.0, 0.0, 4.0, 4.0],
            4326,
        ),
    );
    let (x0, y0) = lonlat_to_mercator_m(0.0, 0.0);
    let (x1, y1) = lonlat_to_mercator_m(4.0, 4.0);
    store.insert(
        "mem://warp_io_resampled_merc.tif",
        make_cog(
            &vals,
            2,
            4,
            4,
            SampleType::Float64,
            None,
            [x0, y0, x1, y1],
            3857,
        ),
    );

    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let cog_wgs = tiler
        .open_cog("mem://warp_io_resampled_wgs84.tif")
        .await
        .unwrap();
    let cog_merc = tiler
        .open_cog("mem://warp_io_resampled_merc.tif")
        .await
        .unwrap();

    // WGS84 f32 resampled_planes with Bilinear
    let p32 = resampled_planes(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog_wgs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            bands: &[2],
            shape: None,
            resample: ResampleMode::Bilinear,
            unscale: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(p32.len(), 1);
    assert_eq!(p32[0].len(), 16);
    assert!((p32[0][0] - 10.0).abs() < 1e-3);
    assert!((p32[0][15] - 25.0).abs() < 1e-3);

    // WGS84 with PolygonMask covering only the top-left quadrant [0, 2] x [2, 4]
    let poly = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0], [0.0, 2.0]]]
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&poly, None).unwrap();
    let masked = resampled_planes(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog_wgs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            bands: &[2],
            shape: Some(&mask),
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert!(masked[0][0].is_finite());
    assert!(masked[0][15].is_nan());

    // WGS84 f64 resampled_planes_f64 preserves double precision
    let p64 = resampled_planes_f64(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog_wgs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            bands: &[1, 2],
            shape: None,
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(p64.len(), 2);
    assert!((p64[0][0] - base).abs() < 1e-9);
    assert!((p64[1][15] - 25.0).abs() < 1e-9);

    // Mercator f32 and f64 resampled planes
    let m32 = resampled_planes(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog_merc,
            bounds: [x0, y0, x1, y1],
            mercator: true,
            size: (4, 4),
            bands: &[2],
            shape: None,
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(m32.len(), 1);
    assert!((m32[0][0] - 10.0).abs() < 1e-3);

    let m64 = resampled_planes_f64(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog_merc,
            bounds: [x0, y0, x1, y1],
            mercator: true,
            size: (4, 4),
            bands: &[1],
            shape: None,
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(m64.len(), 1);
    assert!((m64[0][0] - base).abs() < 1e-9);
}

fn with_scales_offsets(
    cog: &OpenedCog,
    new_id: u64,
    scales: Vec<f64>,
    offsets: Vec<f64>,
) -> Arc<OpenedCog> {
    let mut index = (*cog.index).clone();
    index.scales = scales.iter().map(|&v| v as f32).collect();
    index.offsets = offsets.iter().map(|&v| v as f32).collect();
    index.scales_f64 = scales;
    index.offsets_f64 = offsets;
    Arc::new(OpenedCog::from_index(new_id, cog.uri.clone(), index))
}

#[allow(clippy::too_many_arguments)]
fn make_planar_uncompressed_cog(
    id: u64,
    uri: &str,
    width: u32,
    height: u32,
    tile_width: u32,
    tile_height: u32,
    bands: u16,
    bbox: [f64; 4],
    tile_offsets: Vec<u64>,
    tile_byte_counts: Vec<u32>,
) -> Arc<OpenedCog> {
    use cogzilla_tiff::PlanarConfig;
    use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
    let ifd = IfdMetaBuilder::new(width, height)
        .tile_size(tile_width, tile_height)
        .bands(bands)
        .planar(PlanarConfig::Planar)
        .bbox(bbox)
        .offsets_and_counts(tile_offsets, tile_byte_counts)
        .build();
    let index = CogIndexBuilder::from_ifd(ifd).epsg(4326).build();
    Arc::new(OpenedCog::from_index(id, uri, index))
}

#[tokio::test]
async fn warp_nearest_and_f64_unscale_with_and_without_nodata_override() {
    let store = MemoryByteStore::new();
    // 2-band 4x4 Float32 COG on [0, 0, 4, 4] with own nodata = -999.0.
    // Band 1: [NaN (-999), 1, 2, ..., 15]; Band 2: [10, 11, ..., 25].
    let mut vals = Vec::with_capacity(32);
    for i in 0..16 {
        vals.push(if i == 0 { f64::NAN } else { i as f64 });
    }
    for i in 0..16 {
        vals.push(10.0 + i as f64);
    }
    store.insert(
        "mem://warp_io_unscale.tif",
        make_cog(
            &vals,
            2,
            4,
            4,
            SampleType::Float32,
            Some(-999.0),
            [0.0, 0.0, 4.0, 4.0],
            4326,
        ),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let raw_cog = tiler.open_cog("mem://warp_io_unscale.tif").await.unwrap();
    let cog = with_scales_offsets(&raw_cog, 9001, vec![0.5, 2.0], vec![10.0, -5.0]);
    let crs = tiler.get_or_build_crs(&cog).unwrap();

    // 1. unscale=true, nodata=None -> post_nodata is None, scale/offset applied in BandSource.
    let p32 = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: true,
            pool: false,
            only: &[],
            every_pixel: true,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert!(p32[0][0].is_nan());
    assert!((p32[0][4] - (4.0 * 0.5 + 10.0)).abs() < 1e-4);
    assert!((p32[1][0] - (10.0 * 2.0 - 5.0)).abs() < 1e-4);

    // 2. nodata matching own nodata (-999.0) also takes the post_nodata=None path.
    let p64_same = warp_nearest_f64(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: true,
            pool: true,
            only: &[],
            every_pixel: true,
            nodata: Some(-999.0),
        },
    )
    .await
    .unwrap();
    assert!(p64_same[0][0].is_nan());
    assert!((p64_same[0][4] - 12.0).abs() < 1e-6);
    assert!((p64_same[1][0] - 15.0).abs() < 1e-6);

    // 3. Partial-overlap bounds [-1, 0, 3, 4] with unscale=true and nodata override = 2.0:
    //    - col 0 of output is OOB (x in [-1, 0], col < 0) -> must stay NaN (not restored to -999).
    //    - col 1, row 0 hits source (0, 0) which had own nodata -999 -> restored and unscaled: -999*0.5 + 10 = -489.5.
    //    - col 3, row 0 hits source (2, 0) which has raw value 2.0 -> masked to NaN.
    //    - col 2, row 0 hits source (1, 0) which has raw value 1.0 -> unscaled: 1*0.5 + 10 = 10.5.
    let p32_ovr = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [-1.0, 0.0, 3.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: true,
            pool: false,
            only: &[],
            every_pixel: true,
            nodata: Some(2.0),
        },
    )
    .await
    .unwrap();
    assert!(
        p32_ovr[0][0].is_nan(),
        "OOB pixel must remain NaN under post_nodata"
    );
    assert!(
        p32_ovr[1][0].is_nan(),
        "OOB pixel must remain NaN in band 2"
    );
    assert!((p32_ovr[0][1] - (-489.5)).abs() < 1e-3);
    assert!((p32_ovr[0][2] - 10.5).abs() < 1e-4);
    assert!(
        p32_ovr[0][3].is_nan(),
        "overridden nodata pixel must be NaN"
    );
    assert!((p32_ovr[1][1] - 15.0).abs() < 1e-4);

    let p64_ovr = warp_nearest_f64(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [-1.0, 0.0, 3.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: true,
            pool: true,
            only: &[],
            every_pixel: true,
            nodata: Some(2.0),
        },
    )
    .await
    .unwrap();
    assert!(p64_ovr[0][0].is_nan());
    assert!((p64_ovr[0][1] - (-489.5)).abs() < 1e-6);
    assert!((p64_ovr[0][2] - 10.5).abs() < 1e-6);
    assert!(p64_ovr[0][3].is_nan());
    assert!((p64_ovr[1][1] - 15.0).abs() < 1e-6);
}

#[tokio::test]
async fn warp_nearest_and_f64_planar_config_band_selection_and_working_bytes_limit() {
    let store = MemoryByteStore::new();
    // 3-band 4x4 Planar Uint8 COG stored as 3 separate 16-byte planes.
    let mut raw = Vec::with_capacity(48);
    raw.extend(0u8..16);
    raw.extend(100u8..116);
    raw.extend(200u8..216);
    store.insert("mem://warp_io_planar.tif", raw);

    let cog = make_planar_uncompressed_cog(
        9101,
        "mem://warp_io_planar.tif",
        4,
        4,
        4,
        4,
        3,
        [0.0, 0.0, 4.0, 4.0],
        vec![0, 16, 32],
        vec![16, 16, 16],
    );
    let tiler = TilerContext::new(store.clone(), 4 * 1024 * 1024);
    let crs = tiler.get_or_build_crs(&cog).unwrap();

    // All bands via warp_nearest
    let all32 = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: true,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(all32.len(), 3);
    assert_eq!(all32[0][5], 5.0);
    assert_eq!(all32[1][5], 105.0);
    assert_eq!(all32[2][5], 205.0);

    // Single band selection (`only: &[2]`) skips fetching planes 0 and 2.
    let only2_f32 = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[2],
            every_pixel: true,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert!(only2_f32[0].is_empty());
    assert_eq!(only2_f32[1][0], 100.0);
    assert_eq!(only2_f32[1][15], 115.0);
    assert!(only2_f32[2].is_empty());

    // f64 planar read with band selection
    let only3_f64 = warp_nearest_f64(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[3],
            every_pixel: true,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert!(only3_f64[0].is_empty());
    assert!(only3_f64[1].is_empty());
    assert_eq!(only3_f64[2][0], 200.0);
    assert_eq!(only3_f64[2][15], 215.0);

    // Planar working-bytes guard: 129 bands * 1024 * 1024 * 4 = 541_065_216 > MAX_WORKING_BYTES (512 MiB).
    let bands = 129u16;
    let huge_planar = make_planar_uncompressed_cog(
        9102,
        "mem://warp_io_planar_huge.tif",
        1024,
        1024,
        1024,
        1024,
        bands,
        [0.0, 0.0, 4.0, 4.0],
        vec![0; usize::from(bands)],
        vec![0; usize::from(bands)],
    );
    let err = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &huge_planar,
            crs: &crs,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (1024, 1024),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata: None,
        },
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&err, TilerError::BadRequest(msg) if msg.contains("bidx")),
        "expected BadRequest mentioning bidx, got {err:?}"
    );
}

#[tokio::test]
async fn warp_nearest_blocks_path_overviews_subsampling_upsampling_and_huge_grid_fallback() {
    let store = MemoryByteStore::new();
    // 64x64 tiled Float32 COG with 16x16 tiles and 2x overview pyramid (64x64 -> 32x32 -> 16x16).
    // Pixel value = row * 100 + col so spatial orientation is verifiable.
    let mut vals = Vec::with_capacity(64 * 64);
    for r in 0..64 {
        for c in 0..64 {
            vals.push((r * 100 + c) as f64);
        }
    }
    let bytes = write_geotiff_typed_f64_with_nodata_and_options(
        &vals,
        1,
        SampleType::Float32,
        None,
        GeoTiffGridSpec {
            width: 64,
            height: 64,
            bbox: [0.0, 0.0, 64.0, 64.0],
            epsg: 4326,
            return_mask: false,
            options: GeoTiffWriteOptions {
                tile_size: Some(16),
                overviews: true,
                ..GeoTiffWriteOptions::default()
            },
        },
    )
    .to_vec();
    store.insert("mem://warp_io_tiled_ovr.tif", bytes);
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = tiler.open_cog("mem://warp_io_tiled_ovr.tif").await.unwrap();
    assert!(cog.index.ifds.len() >= 2, "expected overview IFDs");
    let crs = tiler.get_or_build_crs(&cog).unwrap();

    // 1. Blocks path downsampling: size=(8, 8), native=(64, 64) -> selects overview (level > 0)
    //    and exercises reduced grid subsampling (grid_w != width, grid_h != height).
    let down = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 64.0, 64.0],
            mercator: false,
            size: (8, 8),
            native: (64, 64),
            path: WarpPath::Blocks,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(down[0].len(), 64);
    assert!(down[0].iter().all(|v| v.is_finite()));
    // Top-left value should be much smaller than bottom-right value.
    assert!(down[0][0] < 1000.0);
    assert!(down[0][63] > 5000.0);

    // 2. Blocks path upsampling: size=(16, 16), native=(8, 8) -> height > grid_h so
    //    consecutive output rows reuse cached `row_positions` (`grid_row == worked_row`).
    let up = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 64.0, 64.0],
            mercator: false,
            size: (16, 16),
            native: (8, 8),
            path: WarpPath::Blocks,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(up[0].len(), 256);
    assert!(up[0].iter().all(|v| v.is_finite()));
    assert_eq!(up[0][0], up[0][1]);
    assert_eq!(up[0][0], up[0][16]);

    // 3. Blocks path huge native grid fallback: grid.0 > 16 * MAX_PART_SIDE falls back to Direct grid.
    let fallback = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 64.0, 64.0],
            mercator: false,
            size: (4, 4),
            native: (1_000_000, 1_000_000),
            path: WarpPath::Blocks,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(fallback[0].len(), 16);
    assert!(fallback[0].iter().all(|v| v.is_finite()));

    // 4. Direct path across multiple tiles (4x4 tiles at full res).
    let direct = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &crs,
            bounds: [0.0, 0.0, 64.0, 64.0],
            mercator: false,
            size: (64, 64),
            native: (64, 64),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: true,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(direct[0].len(), 64 * 64);
    assert_eq!(direct[0][0], 0.0);
    assert_eq!(direct[0][63], 63.0);
    assert_eq!(direct[0][63 * 64 + 63], 6363.0);
}

#[tokio::test]
async fn warp_nearest_and_f64_mercator_fast_path_cross_crs_int32_precision_and_nan_nodata() {
    let store = MemoryByteStore::new();
    let (x0, y0) = lonlat_to_mercator_m(0.0, 0.0);
    let (x1, y1) = lonlat_to_mercator_m(4.0, 4.0);

    // Int32 COG in EPSG:3857 with values > 2^24 (exceeding f32 exact integer precision).
    let base_i32 = 100_000_001_f64;
    let i32_vals: Vec<f64> = (0..16).map(|i| base_i32 + f64::from(i)).collect();
    store.insert(
        "mem://warp_io_3857_i32.tif",
        make_cog(
            &i32_vals,
            1,
            4,
            4,
            SampleType::Int32,
            None,
            [x0, y0, x1, y1],
            3857,
        ),
    );

    // Float32 COG with own nodata = NaN.
    let nan_vals: Vec<f64> = (0..16)
        .map(|i| if i == 0 { f64::NAN } else { f64::from(i) })
        .collect();
    store.insert(
        "mem://warp_io_nan_nodata.tif",
        make_cog(
            &nan_vals,
            1,
            4,
            4,
            SampleType::Float32,
            Some(f64::NAN),
            [0.0, 0.0, 4.0, 4.0],
            4326,
        ),
    );

    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let cog_3857 = tiler.open_cog("mem://warp_io_3857_i32.tif").await.unwrap();
    let crs_3857 = tiler.get_or_build_crs(&cog_3857).unwrap();
    assert!(matches!(crs_3857, CrsModel::WEB_MERCATOR));

    // 1. EPSG:3857 + mercator=true fast path preserves exact Int32 values in f64.
    let fast = warp_nearest_f64(
        &tiler,
        &WarpNearestParams {
            cog: &cog_3857,
            crs: &crs_3857,
            bounds: [x0, y0, x1, y1],
            mercator: true,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: true,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(fast[0][0], base_i32);
    assert_eq!(fast[0][1], base_i32 + 1.0);
    assert_eq!(fast[0][15], base_i32 + 15.0);

    // 2. EPSG:3857 COG warped to WGS84 grid (mercator=false).
    let cross = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog_3857,
            crs: &crs_3857,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(cross[0].len(), 16);
    assert!(cross[0].iter().all(|v| v.is_finite()));

    // 3. warp_nearest_f64 rejects unrepresentable nodata for Int32.
    let err = warp_nearest_f64(
        &tiler,
        &WarpNearestParams {
            cog: &cog_3857,
            crs: &crs_3857,
            bounds: [x0, y0, x1, y1],
            mercator: true,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata: Some(1e15),
        },
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));

    // 4. Own nodata = NaN: nodata=Some(NaN) matches own; nodata=Some(5.0) keeps original NaN as NaN.
    let cog_nan = tiler
        .open_cog("mem://warp_io_nan_nodata.tif")
        .await
        .unwrap();
    let crs_4326 = tiler.get_or_build_crs(&cog_nan).unwrap();
    let same_nan = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog_nan,
            crs: &crs_4326,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: true,
            nodata: Some(f64::NAN),
        },
    )
    .await
    .unwrap();
    assert!(same_nan[0][0].is_nan());
    assert_eq!(same_nan[0][5], 5.0);

    let override_on_nan = warp_nearest_f64(
        &tiler,
        &WarpNearestParams {
            cog: &cog_nan,
            crs: &crs_4326,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: true,
            nodata: Some(5.0),
        },
    )
    .await
    .unwrap();
    assert!(override_on_nan[0][0].is_nan());
    assert!(override_on_nan[0][5].is_nan());
    assert_eq!(override_on_nan[0][6], 6.0);
}

#[tokio::test]
async fn resampled_planes_and_f64_unscale_nodata_mask_empty_bands_oob_and_errors() {
    let store = MemoryByteStore::new();
    let mut vals = Vec::with_capacity(32);
    for i in 0..16 {
        vals.push(f64::from(i));
    }
    for i in 0..16 {
        vals.push(10.0 + f64::from(i));
    }
    store.insert(
        "mem://warp_io_res_scaled.tif",
        make_cog(
            &vals,
            2,
            4,
            4,
            SampleType::Float64,
            None,
            [0.0, 0.0, 4.0, 4.0],
            4326,
        ),
    );
    let u8_vals: Vec<f64> = (0..16).map(f64::from).collect();
    store.insert(
        "mem://warp_io_res_u8.tif",
        make_cog(
            &u8_vals,
            1,
            4,
            4,
            SampleType::Uint8,
            None,
            [0.0, 0.0, 4.0, 4.0],
            4326,
        ),
    );

    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let raw_cog = tiler
        .open_cog("mem://warp_io_res_scaled.tif")
        .await
        .unwrap();
    let cog = with_scales_offsets(&raw_cog, 9201, vec![2.0, 0.5], vec![1.0, 100.0]);
    let cog_u8 = tiler.open_cog("mem://warp_io_res_u8.tif").await.unwrap();

    // 1. Empty bands slice returns empty Vec for both f32 and f64.
    let empty32 = resampled_planes(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            bands: &[],
            shape: None,
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert!(empty32.is_empty());

    let empty64 = resampled_planes_f64(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            bands: &[],
            shape: None,
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert!(empty64.is_empty());

    // 2. unscale=true + nodata override on resampled_planes and resampled_planes_f64.
    let u32_out = resampled_planes(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            bands: &[1, 2],
            shape: None,
            resample: ResampleMode::Nearest,
            unscale: true,
            nodata: Some(3.0),
        },
    )
    .await
    .unwrap();
    assert!((u32_out[0][0] - 1.0).abs() < 1e-4); // 0*2 + 1
    assert!(u32_out[0][3].is_nan()); // raw 3.0 masked as nodata
    assert!((u32_out[1][0] - 105.0).abs() < 1e-4); // 10*0.5 + 100

    let u64_out = resampled_planes_f64(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            bands: &[1, 2],
            shape: None,
            resample: ResampleMode::Nearest,
            unscale: true,
            nodata: Some(3.0),
        },
    )
    .await
    .unwrap();
    assert!((u64_out[0][0] - 1.0).abs() < 1e-9);
    assert!(u64_out[0][3].is_nan());
    assert!((u64_out[1][0] - 105.0).abs() < 1e-9);

    // 3. PolygonMask on resampled_planes_f64.
    let poly = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0], [0.0, 2.0]]]
    });
    let (mask, _) = PolygonMask::from_geojson_in_crs(&poly, None).unwrap();
    let masked64 = resampled_planes_f64(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            bands: &[2],
            shape: Some(&mask),
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert!(masked64[0][0].is_finite());
    assert!(masked64[0][15].is_nan());

    // 4. resampled_planes_f64 on Uint8 COG (covers f32->f64 fallback if renderer returns RawF32).
    let u8_f64 = resampled_planes_f64(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog_u8,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            bands: &[1],
            shape: None,
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(u8_f64[0].len(), 16);
    assert!((u8_f64[0][0] - 0.0).abs() < 1e-6);
    assert!((u8_f64[0][15] - 15.0).abs() < 1e-6);

    // 5. Out-of-bounds propagates TilerError::NotFound from the shared bbox renderer.
    let oob64 = resampled_planes_f64(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog,
            bounds: [40.0, 40.0, 44.0, 44.0],
            mercator: false,
            size: (3, 2),
            bands: &[1],
            shape: None,
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata: None,
        },
    )
    .await
    .unwrap_err();
    assert!(matches!(oob64, TilerError::OutOfBounds(_)));

    // 6. Invalid band index propagates error.
    let bad_band = resampled_planes(
        &tiler,
        &ResampledPlanesParams {
            cog: &cog,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            bands: &[99],
            shape: None,
            resample: ResampleMode::Nearest,
            unscale: false,
            nodata: None,
        },
    )
    .await;
    assert!(bad_band.is_err());
}

#[tokio::test]
async fn warp_nearest_wraps_to_the_source_longitude_interval() {
    let store = MemoryByteStore::new();
    let uri = "mem://dateline.tif";
    store.insert(
        uri,
        make_cog(
            &[42.0; 200],
            1,
            20,
            10,
            SampleType::Uint8,
            None,
            [170., -10., 190., 0.],
            4326,
        ),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = tiler.open_cog(uri).await.unwrap();
    let planes = warp_nearest(
        &tiler,
        &WarpNearestParams {
            cog: &cog,
            crs: &CrsModel::WGS84,
            bounds: [-180., -10., -170., 0.],
            mercator: false,
            size: (10, 10),
            native: (10, 10),
            path: WarpPath::Direct,
            unscale: false,
            pool: false,
            only: &[],
            every_pixel: false,
            nodata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(planes[0], vec![42.; 100]);
}
