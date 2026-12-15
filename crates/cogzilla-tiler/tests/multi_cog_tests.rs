//! Deterministic in-memory tests for `multi_cog` grid validation, band mapping,
//! expression compilation, error handling, and multi-band read/render round-trips (#1021).

use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode, SpectralExpr, f32_npy_shape};
use cogzilla_proj::CrsModel;
use cogzilla_raster::TileCoord;
use cogzilla_tiff::fixture::GeoTiffBuilder;
#[cfg(feature = "zonal")]
use cogzilla_tiler::DatasetStatsOpts;
#[cfg(feature = "expr-vm")]
use cogzilla_tiler::ExprProgram;
use cogzilla_tiler::{
    BandSelection, DatasetReader, MultiCogReader, PointOpts, ReadOpts, RenderPlan, RenderStyle,
    TileRequest, TilerContext, TilerError, TilerOutputFormat, cogs_share_base_grid,
    validate_multi_cog_grid,
};
use cogzilla_tms::GeoBox;

fn make_single_band_cog(vals: &[f32], w: u32, h: u32, bbox: [f64; 4], epsg: u16) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .epsg(epsg)
        .build_f32_planes(&[vals.to_vec()])
}

fn tile_covering_wgs84(lon: f64, lat: f64, z: u8) -> TileCoord {
    let n = (1u32 << z) as f64;
    let x = (((lon + 180.0) / 360.0) * n).floor() as u32;
    let lat_rad = lat.to_radians();
    let y = (((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0) * n)
        .floor() as u32;
    TileCoord::new(z, x, y)
}

#[tokio::test]
async fn validate_multi_cog_grid_accepts_coregistered_and_rejects_mismatched_grids() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert(
        "mem://a.tif",
        make_single_band_cog(&[1.0; 256], 16, 16, bbox, 4326),
    );
    store.insert(
        "mem://b.tif",
        make_single_band_cog(&[2.0; 256], 16, 16, bbox, 4326),
    );
    store.insert(
        "mem://small.tif",
        make_single_band_cog(&[3.0; 64], 8, 8, bbox, 4326),
    );
    store.insert(
        "mem://shifted.tif",
        make_single_band_cog(&[4.0; 256], 16, 16, [-9.5, 40.0, -8.5, 41.0], 4326),
    );
    store.insert(
        "mem://merc.tif",
        make_single_band_cog(
            &[5.0; 256],
            16,
            16,
            [-1_113_194.9, 4_865_942.3, -1_001_875.4, 5_012_341.7],
            3857,
        ),
    );

    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let a = ctx.open_cog("mem://a.tif").await.unwrap();
    let b = ctx.open_cog("mem://b.tif").await.unwrap();
    let small = ctx.open_cog("mem://small.tif").await.unwrap();
    let shifted = ctx.open_cog("mem://shifted.tif").await.unwrap();
    let merc = ctx.open_cog("mem://merc.tif").await.unwrap();

    // Co-registered pair succeeds
    assert!(validate_multi_cog_grid(&[a.clone(), b.clone()], 0).is_ok());
    assert!(cogs_share_base_grid(&[a.clone(), b]));

    // Mismatched dimensions
    assert!(validate_multi_cog_grid(&[a.clone(), small.clone()], 0).is_err());
    assert!(!cogs_share_base_grid(&[a.clone(), small]));

    // Mismatched affine / bounds
    assert!(validate_multi_cog_grid(&[a.clone(), shifted.clone()], 0).is_err());
    assert!(!cogs_share_base_grid(&[a.clone(), shifted]));

    // Mismatched CRS / geo keys
    assert!(validate_multi_cog_grid(&[a.clone(), merc.clone()], 0).is_err());
    assert!(!cogs_share_base_grid(&[a, merc]));
}

#[tokio::test]
async fn multi_cog_band_mapping_and_missing_band_error() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert(
        "mem://b1.tif",
        make_single_band_cog(&[10.0; 256], 16, 16, bbox, 4326),
    );
    store.insert(
        "mem://b2.tif",
        make_single_band_cog(&[20.0; 256], 16, 16, bbox, 4326),
    );
    store.insert(
        "mem://b3.tif",
        make_single_band_cog(&[30.0; 256], 16, 16, bbox, 4326),
    );

    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let cogs = vec![
        ctx.open_cog("mem://b1.tif").await.unwrap(),
        ctx.open_cog("mem://b2.tif").await.unwrap(),
        ctx.open_cog("mem://b3.tif").await.unwrap(),
    ];
    let reader = MultiCogReader::new(ctx, cogs);
    let geobox = GeoBox::from_bbox(bbox, CrsModel::WGS84, 8, 8).unwrap();

    // Reordered band mapping [3, 1]
    let buf = reader
        .read(
            &geobox,
            &ReadOpts {
                bands: BandSelection::Indices(vec![3, 1]),
                ..ReadOpts::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(buf.bands(), 2);
    assert!((buf.band_to_f32(0).unwrap()[0] - 30.0).abs() < 1e-3);
    assert!((buf.band_to_f32(1).unwrap()[0] - 10.0).abs() < 1e-3);

    // Out-of-range band index returns BadRequest
    let err = reader
        .read(
            &geobox,
            &ReadOpts {
                bands: BandSelection::Indices(vec![5]),
                ..ReadOpts::default()
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn multi_cog_expression_compilation_and_spectral_render_round_trip() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert(
        "mem://nir.tif",
        make_single_band_cog(&[0.8; 256], 16, 16, bbox, 4326),
    );
    store.insert(
        "mem://red.tif",
        make_single_band_cog(&[0.2; 256], 16, 16, bbox, 4326),
    );

    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let cogs = vec![
        ctx.open_cog("mem://nir.tif").await.unwrap(),
        ctx.open_cog("mem://red.tif").await.unwrap(),
    ];
    let reader = MultiCogReader::new(ctx.clone(), cogs.clone());
    let geobox = GeoBox::from_bbox(bbox, CrsModel::WGS84, 8, 8).unwrap();

    // Custom expression via ExprProgram::compile -> (b1 - b2) / (b1 + b2) = 0.6
    let prog = ExprProgram::compile("(b1-b2)/(b1+b2)").unwrap();
    let rendered = reader
        .render(
            &geobox,
            &RenderPlan::new(
                RenderStyle::ExprVm {
                    prog,
                    rescale: (-1.0, 1.0),
                    colormap: ColormapName::Grayscale,
                },
                TilerOutputFormat::Raster(OutputFormat::RawF32),
            ),
        )
        .await
        .unwrap();
    assert_eq!(rendered.bytes.len(), 8 * 8 * 4);
    let val = f32::from_le_bytes(rendered.bytes[0..4].try_into().unwrap());
    assert!((val - 0.6).abs() < 1e-3, "expected NDVI ~0.6, got {val}");

    // SpectralExpr::NormalizedDiff tile render on an interior XYZ tile
    let tile = tile_covering_wgs84(-9.5, 40.5, 10);
    let req = TileRequest {
        tile,
        tile_size: 256,
        bands: RenderStyle::Spectral {
            expr: SpectralExpr::NormalizedDiff,
            bands_1based: [1, 2, 0, 0],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Grayscale,
        },
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawF32,
        unscale: false,
    };
    let tile_bytes = reader.render_tile(&req).await.unwrap();
    assert_eq!(tile_bytes.len(), 256 * 256 * 4);
    let tile_val = f32::from_le_bytes(tile_bytes[0..4].try_into().unwrap());
    assert!(
        (tile_val - 0.6).abs() < 1e-3,
        "expected tile NDVI ~0.6, got {tile_val}"
    );

    // Invalid expression fails compilation cleanly
    assert!(ExprProgram::compile("b1 + * b2").is_err());
}

#[tokio::test]
async fn multi_cog_tile_render_formats_png_raw_f32_raw_f64_and_npy() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let store = MemoryByteStore::new();
    store.insert(
        "mem://r.tif",
        make_single_band_cog(&[50.0; 256], 16, 16, bbox, 4326),
    );
    store.insert(
        "mem://g.tif",
        make_single_band_cog(&[100.0; 256], 16, 16, bbox, 4326),
    );
    store.insert(
        "mem://b.tif",
        make_single_band_cog(&[150.0; 256], 16, 16, bbox, 4326),
    );

    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let cogs = vec![
        ctx.open_cog("mem://r.tif").await.unwrap(),
        ctx.open_cog("mem://g.tif").await.unwrap(),
        ctx.open_cog("mem://b.tif").await.unwrap(),
    ];
    let reader = MultiCogReader::new(ctx, cogs);
    let tile = tile_covering_wgs84(-9.5, 40.5, 10);

    // PNG RGB tile
    let png = reader
        .render_tile(&TileRequest {
            tile,
            tile_size: 256,
            bands: RenderStyle::Rgb {
                require_all_valid: false,
                bands_1based: [1, 2, 3],
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            },
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale: false,
        })
        .await
        .unwrap();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    #[cfg(feature = "deflate")]
    {
        let (pw, ph, rgba) =
            cogzilla_codec::png::decode_png_rgba(&png).expect("PNG tile should decode cleanly");
        assert_eq!((pw, ph), (256, 256), "unexpected PNG tile dimensions");
        assert_eq!(rgba.len(), 256 * 256 * 4);
        // R=50, G=100, B=150 rescaled linearly across [0, 255] -> exact RGBA [50, 100, 150, 255].
        for (idx, px) in rgba.chunks_exact(4).enumerate() {
            assert_eq!(px, [50, 100, 150, 255], "decoded PNG pixel {idx} mismatch");
        }
    }

    // RawF64 MultiBand tile (3 bands * 256*256 * 8 bytes)
    let raw_f64 = reader
        .render_tile(&TileRequest {
            tile,
            tile_size: 256,
            bands: RenderStyle::MultiBand {
                bands_1based: vec![1, 2, 3],
            },
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF64,
            unscale: false,
        })
        .await
        .unwrap();
    let plane_bytes = 256 * 256 * 8;
    assert_eq!(raw_f64.len(), 3 * plane_bytes);
    let b1 = f64::from_le_bytes(raw_f64[0..8].try_into().unwrap());
    let b2 = f64::from_le_bytes(raw_f64[plane_bytes..plane_bytes + 8].try_into().unwrap());
    let b3 = f64::from_le_bytes(
        raw_f64[2 * plane_bytes..2 * plane_bytes + 8]
            .try_into()
            .unwrap(),
    );
    assert!((b1 - 50.0).abs() < 1e-4);
    assert!((b2 - 100.0).abs() < 1e-4);
    assert!((b3 - 150.0).abs() < 1e-4);

    // Npy RGB tile (3 bands + mask plane = 4 planes in f32 NPY)
    let npy = reader
        .render_tile(&TileRequest {
            tile,
            tile_size: 256,
            bands: RenderStyle::Rgb {
                require_all_valid: false,
                bands_1based: [1, 2, 3],
                rescale_min: [0.0; 3],
                rescale_max: [255.0; 3],
            },
            resample: ResampleMode::Nearest,
            format: OutputFormat::Npy,
            unscale: false,
        })
        .await
        .unwrap();
    let (shape, _) = f32_npy_shape(&npy).expect("valid float32 npy");
    assert_eq!(shape[1], 256);
    assert_eq!(shape[2], 256);
    assert!(shape[0] == 3 || shape[0] == 4);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn multi_cog_reader_point_statistics_and_nodata_handling() {
    let bbox = [-10.0, 40.0, -9.0, 41.0];
    let mut b1_vals = vec![10.0f32; 256];
    // Mark first row as NaN nodata
    for v in &mut b1_vals[..16] {
        *v = f32::NAN;
    }
    let store = MemoryByteStore::new();
    store.insert(
        "mem://c1.tif",
        make_single_band_cog(&b1_vals, 16, 16, bbox, 4326),
    );
    store.insert(
        "mem://c2.tif",
        make_single_band_cog(&[40.0; 256], 16, 16, bbox, 4326),
    );

    let ctx = Arc::new(TilerContext::new(store, 8 * 1024 * 1024));
    let cogs = vec![
        ctx.open_cog("mem://c1.tif").await.unwrap(),
        ctx.open_cog("mem://c2.tif").await.unwrap(),
    ];
    let reader = MultiCogReader::new(ctx, cogs);

    // Point query inside bounds
    let pt = reader
        .point(-9.5, 40.5, &PointOpts::default())
        .await
        .unwrap();
    assert_eq!(pt.values.len(), 2);
    assert!((pt.values[0].unwrap() - 10.0).abs() < 1e-3);
    assert!((pt.values[1].unwrap() - 40.0).abs() < 1e-3);

    // Statistics exclude NaN pixels in b1 while keeping 100% valid in b2
    let stats = reader
        .statistics(&DatasetStatsOpts::default())
        .await
        .unwrap();
    assert!((stats.bands["b1"].mean.unwrap() - 10.0).abs() < 1e-3);
    assert!(stats.bands["b1"].valid_percent < 95.0);
    assert!((stats.bands["b2"].mean.unwrap() - 40.0).abs() < 1e-3);
    assert!(stats.bands["b2"].valid_percent > 99.0);
}
