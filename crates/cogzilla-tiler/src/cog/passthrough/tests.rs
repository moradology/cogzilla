use super::*;

use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, ResampleMode};
use cogzilla_proj::TileCoord;
use cogzilla_raster::Affine2D;
use cogzilla_tiff::CogIndex;

fn make_aligned_ifd(
    tile: TileCoord,
    compression: Compression,
    photometric: u16,
    tile_size: u32,
    tiles_across: u32,
    tiles_down: u32,
) -> IfdMeta {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
    let res_x = (max_x - min_x) / tile_size as f64;
    let res_y = (max_y - min_y) / tile_size as f64;
    // Anchor COG origin 1 tile west and 1 tile north so `tile` lands at `(tx=1, ty=1)`.
    let origin_x = min_x - (max_x - min_x);
    let origin_y = max_y + (max_y - min_y);
    cogzilla_tiff::fixture::IfdMetaBuilder::new(tile_size * tiles_across, tile_size * tiles_down)
        .tile_size(tile_size, tile_size)
        .bands(3)
        .compression(compression)
        .photometric(photometric)
        .pixel_to_crs(Affine2D {
            a: res_x,
            b: 0.0,
            c: origin_x,
            d: 0.0,
            e: -res_y,
            f: origin_y,
        })
        .build()
}

fn make_3857_cog_with(uri: &str, ifd: IfdMeta, mutate: impl FnOnce(&mut CogIndex)) -> OpenedCog {
    let mut index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd).build();
    mutate(&mut index);
    OpenedCog::from_index(42, uri, index)
}

fn make_3857_cog(uri: &str, ifd: IfdMeta) -> OpenedCog {
    make_3857_cog_with(uri, ifd, |_| {})
}

fn identity_rgb_style() -> RenderStyle {
    RenderStyle::Rgb {
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    }
}

#[test]
fn aligned_passthrough_tile_coord_rejects_every_ineligible_metadata_and_geometry_condition() {
    let tile = TileCoord {
        z: 10,
        x: 200,
        y: 350,
    };
    let style = identity_rgb_style();
    let base_ifd = make_aligned_ifd(tile, Compression::Jpeg, 6, 256, 3, 3);
    let base_req = TileDispatch {
        tile,
        tile_size: 256,
        style: &style,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::Jpeg { quality: 85 },
        unscale: false,
    };

    // Baseline valid match
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &base_ifd, None, base_req),
        Some((1, 1))
    );

    // Non-3857 CRS
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Geographic, &base_ifd, None, base_req),
        None
    );

    // unscale = true
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(
            &CrsModel::Epsg3857,
            &base_ifd,
            None,
            TileDispatch {
                unscale: true,
                ..base_req
            },
        ),
        None
    );

    // nodata set
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(
            &CrsModel::Epsg3857,
            &base_ifd,
            Some(0.0),
            base_req,
        ),
        None
    );

    // Stripped IFD
    let mut stripped = base_ifd.clone();
    stripped.is_stripped = true;
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &stripped, None, base_req),
        None
    );

    // Planar config
    let mut planar = base_ifd.clone();
    planar.planar_config = PlanarConfig::Planar;
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &planar, None, base_req),
        None
    );

    // Non-Uint8 sample type
    let mut u16_ifd = base_ifd.clone();
    u16_ifd.sample_type = SampleType::Uint16;
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &u16_ifd, None, base_req),
        None
    );

    // samples_per_pixel != 3
    let mut rgba_ifd = base_ifd.clone();
    rgba_ifd.samples_per_pixel = 4;
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &rgba_ifd, None, base_req),
        None
    );

    // Extra samples present
    let mut extra = base_ifd.clone();
    extra.extra_samples = vec![2];
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &extra, None, base_req),
        None
    );

    // Non-axis-aligned (rotated/sheared) affine
    let mut rotated = base_ifd.clone();
    rotated.crs_to_pixel.b = 0.05;
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &rotated, None, base_req),
        None
    );

    // Tile dimension mismatch (512 IFD queried as 256)
    let ifd_512 = make_aligned_ifd(tile, Compression::Jpeg, 6, 512, 3, 3);
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_512, None, base_req),
        None
    );
    // Same 512 IFD succeeds when queried as 512
    assert_eq!(
        aligned_passthrough_tile_coord::<512>(
            &CrsModel::Epsg3857,
            &ifd_512,
            None,
            TileDispatch {
                tile_size: 512,
                ..base_req
            },
        ),
        Some((1, 1))
    );

    // Non-RGB style rejected
    let single_style = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(
            &CrsModel::Epsg3857,
            &base_ifd,
            None,
            TileDispatch {
                style: &single_style,
                ..base_req
            },
        ),
        None
    );
}

#[test]
fn aligned_passthrough_codec_photometric_and_bounds_checks() {
    let tile = TileCoord {
        z: 10,
        x: 200,
        y: 350,
    };
    let style = identity_rgb_style();

    // TIFF RGB JPEG (photometric=2) must be rejected to avoid browser YCbCr corruption
    let rgb_jpeg = make_aligned_ifd(tile, Compression::Jpeg, 2, 256, 3, 3);
    let jpeg_req = TileDispatch {
        tile,
        tile_size: 256,
        style: &style,
        resample: ResampleMode::Nearest,
        format: OutputFormat::Jpeg { quality: 85 },
        unscale: false,
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &rgb_jpeg, None, jpeg_req),
        None
    );

    // WebP accepts both photometric=2 (RGB) and photometric=6 (YCbCr), rejects photometric=1
    let webp_req = TileDispatch {
        format: OutputFormat::Webp { quality: Some(80.0) },
        ..jpeg_req
    };
    let webp_rgb = make_aligned_ifd(tile, Compression::Webp, 2, 256, 3, 3);
    let webp_ycbcr = make_aligned_ifd(tile, Compression::Webp, 6, 256, 3, 3);
    let webp_gray = make_aligned_ifd(tile, Compression::Webp, 1, 256, 3, 3);
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &webp_rgb, None, webp_req),
        Some((1, 1))
    );
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &webp_ycbcr, None, webp_req),
        Some((1, 1))
    );
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &webp_gray, None, webp_req),
        None
    );

    // Uncompressed/Deflate IFD rejected even with JPEG output format
    let deflate_ifd = make_aligned_ifd(tile, Compression::Deflate, 6, 256, 3, 3);
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &deflate_ifd, None, jpeg_req),
        None
    );

    // Resolution mismatch (zoom off by 1)
    let ycbcr_jpeg = make_aligned_ifd(tile, Compression::Jpeg, 6, 256, 3, 3);
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(
            &CrsModel::Epsg3857,
            &ycbcr_jpeg,
            None,
            TileDispatch {
                tile: TileCoord {
                    z: 11,
                    x: tile.x * 2,
                    y: tile.y * 2,
                },
                ..jpeg_req
            },
        ),
        None
    );

    // Out-of-bounds tile (west of origin, tx = -1)
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(
            &CrsModel::Epsg3857,
            &ycbcr_jpeg,
            None,
            TileDispatch {
                tile: TileCoord {
                    z: tile.z,
                    x: tile.x - 2,
                    y: tile.y,
                },
                ..jpeg_req
            },
        ),
        None
    );

    // Partial edge tile (IFD width narrower than tile right edge)
    let mut clipped = ycbcr_jpeg.clone();
    clipped.width = 500; // tile (1,1) covers cols [256, 512] > 500
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &clipped, None, jpeg_req),
        None
    );

    // Sub-tolerance drift (<= 1e-2 px) still passes through
    let mut tiny_drift = ycbcr_jpeg;
    tiny_drift.crs_to_pixel.c += 5e-3;
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &tiny_drift, None, jpeg_req),
        Some((1, 1))
    );
}

#[test]
fn splice_jpeg_tables_handles_marker_variants_and_short_inputs() {
    // Both trailing EOI in tables and leading SOI in raw stripped
    assert_eq!(
        splice_jpeg_tables(
            &[0xFF, 0xD8, 0xFF, 0xDB, 0x01, 0xFF, 0xD9],
            &[0xFF, 0xD8, 0xFF, 0xC0, 0x02, 0xFF, 0xD9],
        )
        .as_ref(),
        &[0xFF, 0xD8, 0xFF, 0xDB, 0x01, 0xFF, 0xC0, 0x02, 0xFF, 0xD9]
    );

    // Tables without trailing EOI, raw with leading SOI
    assert_eq!(
        splice_jpeg_tables(
            &[0xFF, 0xD8, 0xFF, 0xDB, 0x01],
            &[0xFF, 0xD8, 0xFF, 0xC0, 0x02],
        )
        .as_ref(),
        &[0xFF, 0xD8, 0xFF, 0xDB, 0x01, 0xFF, 0xC0, 0x02]
    );

    // Tables with trailing EOI, raw without leading SOI
    assert_eq!(
        splice_jpeg_tables(
            &[0xFF, 0xD8, 0xFF, 0xDB, 0xFF, 0xD9],
            &[0xFF, 0xC0, 0x02, 0xFF, 0xD9],
        )
        .as_ref(),
        &[0xFF, 0xD8, 0xFF, 0xDB, 0xFF, 0xC0, 0x02, 0xFF, 0xD9]
    );

    // Short tables (< 4 bytes) or short raw (< 2 bytes) return raw verbatim
    assert_eq!(
        splice_jpeg_tables(&[0xFF, 0xD8, 0xFF], &[0xAA, 0xBB, 0xCC]).as_ref(),
        &[0xAA, 0xBB, 0xCC]
    );
    assert_eq!(
        splice_jpeg_tables(&[0xFF, 0xD8, 0xFF, 0xDB, 0xFF, 0xD9], &[0xAA]).as_ref(),
        &[0xAA]
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn try_zero_decode_passthrough_splices_tables_and_handles_sparse_tiles() {
    let tile = TileCoord {
        z: 10,
        x: 200,
        y: 350,
    };
    let style = identity_rgb_style();
    let req = TileDispatch {
        tile,
        tile_size: 256,
        style: &style,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::Jpeg { quality: 85 },
        unscale: false,
    };

    // 1. Non-sparse tile with JPEGTables splices tables and increments passthrough_hits
    let mut ifd = make_aligned_ifd(tile, Compression::Jpeg, 6, 256, 2, 2);
    let tables = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x11, 0x22, 0xFF, 0xD9];
    let raw_tile = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x33, 0x44, 0xFF, 0xD9];
    ifd.jpeg_tables = Some(tables.into());
    ifd.tile_offsets = vec![0, 0, 0, 0].into_boxed_slice();
    ifd.tile_byte_counts = vec![0, 0, 0, raw_tile.len() as u32].into_boxed_slice();

    let store = MemoryByteStore::new();
    store.insert("mem://spliced.tif", raw_tile);
    let cog = make_3857_cog("mem://spliced.tif", ifd.clone());
    let ctx = TilerContext::new(store, 1024 * 1024);

    let (out, receipt) = ctx
        .try_zero_decode_passthrough::<256>(&cog, &CrsModel::Epsg3857, 0, &cog.index.ifds[0], req)
        .await
        .expect("passthrough ok")
        .expect("expected Some(bytes)");
    assert_eq!(receipt, crate::dispatch::ExecutionReceipt::passthrough());
    assert_eq!(
        out.as_ref(),
        &[0xFF, 0xD8, 0xFF, 0xDB, 0x11, 0x22, 0xFF, 0xC0, 0x33, 0x44, 0xFF, 0xD9]
    );
    assert_eq!(ctx.stats.passthrough_hits.load(Ordering::Relaxed), 1);

    // 2. Sparse empty tile (byte_count == 0) with sparse_fill == None short-circuits
    let mut sparse_ifd = ifd;
    sparse_ifd.tile_byte_counts = vec![0, 0, 0, 0].into_boxed_slice();
    let mut cog_sparse = make_3857_cog("mem://sparse.tif", sparse_ifd.clone());
    cog_sparse.sparse_fill = None;
    let empty = ctx
        .try_zero_decode_passthrough::<256>(
            &cog_sparse,
            &CrsModel::Epsg3857,
            0,
            &cog_sparse.index.ifds[0],
            req,
        )
        .await
        .expect("sparse passthrough ok");
    let (_, empty_receipt) = empty.expect("expected synthesized empty");
    assert_eq!(
        empty_receipt,
        crate::dispatch::ExecutionReceipt::synthesized_empty()
    );
    assert_eq!(ctx.stats.empty_short_circuits.load(Ordering::Relaxed), 1);
    assert_eq!(ctx.stats.passthrough_hits.load(Ordering::Relaxed), 1);

    // 3. Sparse tile with sparse_fill == Some(...) falls back to standard rendering (None)
    let mut cog_fill = make_3857_cog("mem://sparse_fill.tif", sparse_ifd);
    cog_fill.sparse_fill = Some(0.0);
    let fallback = ctx
        .try_zero_decode_passthrough::<256>(
            &cog_fill,
            &CrsModel::Epsg3857,
            0,
            &cog_fill.index.ifds[0],
            req,
        )
        .await
        .expect("sparse_fill ok");
    assert!(fallback.is_none());
    assert_eq!(ctx.stats.empty_short_circuits.load(Ordering::Relaxed), 1);
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn try_auto_jpeg_passthrough_enforces_opacity_and_codec_guards() {
    let tile = TileCoord {
        z: 10,
        x: 200,
        y: 350,
    };
    let style = identity_rgb_style();
    let ortho = crate::ortho::OrthoOptions::default();
    let payload = b"\xFF\xD8\xFF\xE0AUTO_JPEG_PAYLOAD\xFF\xD9".to_vec();

    let mut ifd = make_aligned_ifd(tile, Compression::Jpeg, 6, 256, 2, 2);
    ifd.tile_offsets = vec![0, 0, 0, 0].into_boxed_slice();
    ifd.tile_byte_counts = vec![0, 0, 0, payload.len() as u32].into_boxed_slice();

    let store = MemoryByteStore::new();
    store.insert("mem://auto.tif", payload.clone());
    let ctx = TilerContext::new(store, 1024 * 1024);
    let req = TileDispatch {
        tile,
        tile_size: 256,
        style: &style,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::Png, // Auto passes non-JPEG; helper overrides to Jpeg
        unscale: false,
    };

    // Opaque aligned YCbCr JPEG passes through
    let cog = make_3857_cog("mem://auto.tif", ifd.clone());
    let out = ctx
        .try_auto_jpeg_passthrough(&cog, req, &ortho)
        .await
        .expect("auto ok")
        .expect("expected passthrough");
    assert_eq!(out.as_ref(), payload.as_slice());
    assert_eq!(ctx.stats.tiles_served.load(Ordering::Relaxed), 1);
    assert_eq!(ctx.stats.passthrough_hits.load(Ordering::Relaxed), 1);

    // Unsupported tile_size -> Ok(None)
    assert!(
        ctx.try_auto_jpeg_passthrough(
            &cog,
            TileDispatch {
                tile_size: 128,
                ..req
            },
            &ortho,
        )
        .await
        .unwrap()
        .is_none()
    );

    // nodata / nodata_f64 / color_map -> Ok(None)
    let cog_nodata = make_3857_cog_with("mem://auto.tif", ifd.clone(), |idx| {
        idx.nodata = Some(0.0);
    });
    assert!(
        ctx.try_auto_jpeg_passthrough(&cog_nodata, req, &ortho)
            .await
            .unwrap()
            .is_none()
    );

    let cog_nodata_f64 = make_3857_cog_with("mem://auto.tif", ifd.clone(), |idx| {
        idx.nodata_f64 = Some(0.0);
    });
    assert!(
        ctx.try_auto_jpeg_passthrough(&cog_nodata_f64, req, &ortho)
            .await
            .unwrap()
            .is_none()
    );

    let cog_cmap = make_3857_cog_with("mem://auto.tif", ifd.clone(), |idx| {
        idx.color_map = Some(vec![[0u8; 4]; 256]);
    });
    assert!(
        ctx.try_auto_jpeg_passthrough(&cog_cmap, req, &ortho)
            .await
            .unwrap()
            .is_none()
    );

    // Non-JPEG (WebP) -> Ok(None) under auto JPEG passthrough
    let mut webp_ifd = ifd.clone();
    webp_ifd.compression = Compression::Webp;
    let cog_webp = make_3857_cog("mem://auto.tif", webp_ifd);
    assert!(
        ctx.try_auto_jpeg_passthrough(&cog_webp, req, &ortho)
            .await
            .unwrap()
            .is_none()
    );

    // Sparse tile -> Ok(None) so Auto falls back to transparent PNG
    let mut sparse_ifd = ifd;
    sparse_ifd.tile_byte_counts = vec![0, 0, 0, 0].into_boxed_slice();
    let cog_sparse = make_3857_cog("mem://auto.tif", sparse_ifd);
    assert!(
        ctx.try_auto_jpeg_passthrough(&cog_sparse, req, &ortho)
            .await
            .unwrap()
            .is_none()
    );
}
