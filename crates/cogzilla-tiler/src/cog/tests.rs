use std::sync::atomic::Ordering;

use cogzilla_io::IoError;
use cogzilla_proj::tile_bounds_3857;
use cogzilla_raster::{Affine2D, SampleType};
use cogzilla_tiff::{Compression, IfdMeta, PlanarConfig};

use crate::error::TilerError;

use super::passthrough::{aligned_passthrough_tile_coord, splice_jpeg_tables};
use super::*;

fn make_aligned_ifd(
    tile: TileCoord,
    compression: Compression,
    tile_size: u32,
    tiles_across: u32,
    tiles_down: u32,
) -> IfdMeta {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
    let res_x = (max_x - min_x) / tile_size as f64;
    let res_y = (max_y - min_y) / tile_size as f64;
    // Anchor COG origin 1 tile west and 1 tile north so `tile` sits at internal `(tx=1, ty=1)`.
    let origin_x = min_x - (max_x - min_x);
    let origin_y = max_y + (max_y - min_y);
    let pixel_to_crs = Affine2D {
        a: res_x,
        b: 0.0,
        c: origin_x,
        d: 0.0,
        e: -res_y,
        f: origin_y,
    };
    let crs_to_pixel = pixel_to_crs.invert().unwrap();
    let n_tiles = (tiles_across * tiles_down) as usize;
    IfdMeta {
        width: tile_size * tiles_across,
        height: tile_size * tiles_down,
        tile_width: tile_size,
        tile_height: tile_size,
        tiles_across,
        tiles_down,
        sample_type: SampleType::Uint8,
        samples_per_pixel: 3,
        planar_config: PlanarConfig::Chunky,
        compression,
        predictor: cogzilla_tiff::Predictor::None,
        photometric: 6,
        extra_samples: Vec::new(),
        jpeg_tables: None,
        mask_ifd: None,
        is_stripped: false,
        pixel_to_crs,
        crs_to_pixel,
        gcp_poly: None,
        tile_offsets: vec![0u64; n_tiles].into_boxed_slice(),
        tile_byte_counts: vec![128u32; n_tiles].into_boxed_slice(),
    }
}

#[test]
fn zero_decode_passthrough_matches_aligned_jpeg_and_webp_and_rejects_transforms() {
    let tile = TileCoord { z: 12, x: 655, y: 1583 };
    let ifd_jpeg = make_aligned_ifd(tile, Compression::Jpeg, 256, 4, 4);
    let ifd_webp = make_aligned_ifd(tile, Compression::Webp, 256, 4, 4);

    let rgb_id = crate::plan::RenderStyle::Rgb {
        bands_1based: [1, 2, 3],
        rescale_min: [0.0, 0.0, 0.0],
        rescale_max: [255.0, 255.0, 255.0],
    };

    let req_jpeg = TileDispatch {
        tile,
        tile_size: 256,
        style: &rgb_id,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::Jpeg { quality: 85 },
        unscale: false,
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_jpeg, None, req_jpeg),
        Some((1, 1))
    );

    let req_webp = TileDispatch {
        tile,
        tile_size: 256,
        style: &rgb_id,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::Webp { quality: Some(85.0) },
        unscale: false,
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_webp, None, req_webp),
        Some((1, 1))
    );

    // Reject mismatched format (PNG requested on JPEG COG)
    let req_png = TileDispatch {
        format: OutputFormat::Png,
        ..req_jpeg
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_jpeg, None, req_png),
        None
    );

    // Reject rescaled request
    let rescaled_style = crate::plan::RenderStyle::Rgb {
        bands_1based: [1, 2, 3],
        rescale_min: [10.0, 10.0, 10.0],
        rescale_max: [200.0, 200.0, 200.0],
    };
    let req_rescaled = TileDispatch {
        style: &rescaled_style,
        ..req_jpeg
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_jpeg, None, req_rescaled),
        None
    );

    // Reject band-swapped request
    let swap_style = crate::plan::RenderStyle::Rgb {
        bands_1based: [3, 2, 1],
        rescale_min: [0.0, 0.0, 0.0],
        rescale_max: [255.0, 255.0, 255.0],
    };
    let req_swap = TileDispatch {
        style: &swap_style,
        ..req_jpeg
    };
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_jpeg, None, req_swap),
        None
    );

    // Reject non-aligned (half-tile shifted) IFD
    let mut ifd_shifted = ifd_jpeg.clone();
    ifd_shifted.pixel_to_crs.c += ifd_shifted.pixel_to_crs.a * 128.0;
    ifd_shifted.crs_to_pixel = ifd_shifted.pixel_to_crs.invert().unwrap();
    assert_eq!(
        aligned_passthrough_tile_coord::<256>(&CrsModel::Epsg3857, &ifd_shifted, None, req_jpeg),
        None
    );

    // Verify JPEGTables splicing strips trailing EOI (FF D9) from tables and leading SOI (FF D8) from tile
    let spliced = splice_jpeg_tables(
        &[0xFF, 0xD8, 0xFF, 0xDB, 0x01, 0x02, 0xFF, 0xD9],
        &[0xFF, 0xD8, 0xFF, 0xC0, 0xAA, 0xBB, 0xFF, 0xD9],
    );
    assert_eq!(
        spliced.as_ref(),
        &[0xFF, 0xD8, 0xFF, 0xDB, 0x01, 0x02, 0xFF, 0xC0, 0xAA, 0xBB, 0xFF, 0xD9]
    );
}

#[tokio::test]
async fn zero_decode_passthrough_streams_exact_bytes_without_decoding() {
    let tile = TileCoord { z: 12, x: 655, y: 1583 };
    let mut ifd = make_aligned_ifd(tile, Compression::Jpeg, 256, 2, 2);
    // Write a real payload to a temp file and point tile (1, 1) (index 3) to it.
    let payload = b"\xFF\xD8\xFF\xE0\x00\x10JFIF_ZERO_DECODE_TEST_PAYLOAD\xFF\xD9";
    let tmp_path = std::env::temp_dir().join(format!(
        "cogzilla_passthrough_test_{}.bin",
        std::process::id()
    ));
    std::fs::write(&tmp_path, payload).unwrap();
    ifd.tile_offsets = vec![0, 0, 0, 0].into_boxed_slice();
    ifd.tile_byte_counts = vec![0, 0, 0, payload.len() as u32].into_boxed_slice();

    let geo_keys = cogzilla_tiff::GeoKeys {
        model_type: Some(1),
        projected_cs_type: Some(3857),
        ..cogzilla_tiff::GeoKeys::default()
    };
    let index = cogzilla_tiff::CogIndex {
        byte_order: cogzilla_tiff::ByteOrder::Little,
        is_bigtiff: false,
        is_georeferenced: true,
        has_geo_transform: true,
        has_rpc: false,
        rpc: None,
        main_ifd_offset: 8,
        ifd_offsets: vec![8],
        gcp_residual_px: None,
        geo_keys,
        nodata: None,
        nodata_f64: None,
        scales: vec![1.0; 3],
        offsets: vec![0.0; 3],
        scales_f64: vec![1.0; 3],
        offsets_f64: vec![0.0; 3],
        band_metadata: vec![Vec::new(); 3],
        band_descriptions: vec![String::new(); 3],
        color_map: None,
        ifds: vec![ifd].into(),
    };
    let store = cogzilla_io::MemoryByteStore::new();
    store.insert("mem://passthrough.tif", payload.to_vec());
    let cog = OpenedCog::from_index(999_999, "mem://passthrough.tif", index);

    let engine = TilerContext::new(store, 16 * 1024 * 1024);
    let style = crate::plan::RenderStyle::Rgb {
        bands_1based: [1, 2, 3],
        rescale_min: [0.0, 0.0, 0.0],
        rescale_max: [255.0, 255.0, 255.0],
    };
    let req = TileDispatch {
        tile,
        tile_size: 256,
        style: &style,
        resample: ResampleMode::Bilinear,
        format: OutputFormat::Jpeg { quality: 85 },
        unscale: false,
    };
    let (out, path) = engine
        .render_tile_style_with_ortho_and_path(&cog, req, &crate::ortho::OrthoOptions::default())
        .await
        .unwrap();
    assert_eq!(path, crate::plan::RenderPath::Passthrough);
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(out.as_ref(), payload);
    assert_eq!(engine.stats.passthrough_hits.load(Ordering::Relaxed), 1);
    assert_eq!(engine.block_cache.hits.load(Ordering::Relaxed), 0);
    assert_eq!(engine.block_cache.misses.load(Ordering::Relaxed), 0);
}

#[test]
fn tile_fetch_range_for_plan_pads_large_footprint() {
    // Construct a Separable1D plan spanning u in [260..=4340] across 256 samples (sx = 16.0).
    // Tile width = 256: u=260 is 4 px inside tile 1, so half-footprint = 8 px reaches into tile 0!
    let mut u = [0.0f32; 256];
    let mut v = [0.0f32; 256];
    for i in 0..256 {
        u[i] = 260.0 + (i as f32) * 16.0;
        v[i] = 260.0 + (i as f32) * 16.0;
    }
    let plan = CoordPlan::Separable1D {
        u: Box::new(u),
        v: Box::new(v),
        src_min_col: 260,
        src_max_col: 4341,
        src_min_row: 260,
        src_max_row: 4341,
        all_in_bounds: true,
    };
    let ifd = make_aligned_ifd(TileCoord { z: 8, x: 0, y: 0 }, Compression::None, 256, 32, 32);
    let (tx0, _tx1, ty0, _ty1) =
        tile_fetch_range_for_plan(&plan, ResampleMode::Average, 0, &ifd);
    assert_eq!(tx0, 0, "footprint sx=16 at u=260 must fetch left neighbor tile 0");
    assert_eq!(ty0, 0, "footprint sy=16 at v=260 must fetch top neighbor tile 0");

    // TPI radius=16 at scale=2.0 reaches ceil(16*2.0)+1 = 33 source pixels across tile edge u=265 -> tile 0.
    let mut u2 = [0.0f32; 256];
    let mut v2 = [0.0f32; 256];
    for i in 0..256 {
        u2[i] = 265.0 + (i as f32) * 2.0;
        v2[i] = 265.0 + (i as f32) * 2.0;
    }
    let plan2 = CoordPlan::Separable1D {
        u: Box::new(u2),
        v: Box::new(v2),
        src_min_col: 265,
        src_max_col: 777,
        src_min_row: 265,
        src_max_row: 777,
        all_in_bounds: true,
    };
    let (tpi_tx0, _, tpi_ty0, _) =
        tile_fetch_range_for_plan(&plan2, ResampleMode::Bilinear, 16, &ifd);
    assert_eq!(tpi_tx0, 0, "TPI r=16 scale=2.0 at u=265 must fetch left neighbor tile 0");
    assert_eq!(tpi_ty0, 0, "TPI r=16 scale=2.0 at v=265 must fetch top neighbor tile 0");
}

#[test]
fn value_bands_covers_custom_expr_and_terrain() {
    let p = cogzilla_kernel::ExprProgram::compile("b1").unwrap();
    assert_eq!(
        crate::plan::RenderStyle::ExprRgb {
            progs: [p.clone(), p.clone(), p.clone()],
            rescale_min: [0.0; 3],
            rescale_max: [1.0; 3],
        }
        .output_bands(),
        3
    );
    assert_eq!(
        crate::plan::RenderStyle::ExprMulti {
            progs: vec![p.clone(), p.clone(), p.clone(), p.clone()],
        }
        .output_bands(),
        4
    );
    assert_eq!(
        crate::plan::RenderStyle::Terrain {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Terrarium,
            math: None,
        }
        .output_bands(),
        3
    );
    assert_eq!(
        crate::plan::RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        }
        .output_bands(),
        2
    );
    assert_eq!(
        crate::plan::RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        }
        .output_bands(),
        1
    );
}

#[test]
fn format_float_tile_handles_raw_f64_and_npy_f64() {
    let raw_f32: Vec<u8> = [1.5f32, -2.0, 0.25, f32::NAN]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let raw64 = format_float_tile(Bytes::from(raw_f32.clone()), 1, 2, OutputFormat::RawF64);
    assert_eq!(raw64.len(), 4 * 8);
    let vals: Vec<f64> = raw64
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals[0], 1.5);
    assert_eq!(vals[1], -2.0);
    assert_eq!(vals[2], 0.25);
    assert!(vals[3].is_nan());

    let npy64 = format_float_tile(Bytes::from(raw_f32), 1, 2, OutputFormat::NpyF64);
    assert_eq!(&npy64[..6], b"\x93NUMPY");
    let hdr_len = u16::from_le_bytes([npy64[8], npy64[9]]) as usize;
    let hdr = std::str::from_utf8(&npy64[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("<f8"), "expected float64 dtype, got {hdr}");
    assert!(hdr.contains("(2, 2, 2)"), "expected (band+mask, 2, 2), got {hdr}");
}

#[test]
fn tolerate_asset_failure_surfaces_fatal_and_absorbs_non_fatal() {
    use crate::tolerate_asset_failure;
    let forbidden = TilerError::Io(IoError::Forbidden("https://blocked.example/a.tif".into()));
    assert!(forbidden.is_fatal());
    assert!(tolerate_asset_failure::<u32>(Err(forbidden)).is_err());

    let shared_forbidden = TilerError::Io(IoError::Shared(Arc::new(IoError::Forbidden(
        "https://blocked.example/b.tif".into(),
    ))));
    assert!(shared_forbidden.is_fatal());
    assert!(tolerate_asset_failure::<u32>(Err(shared_forbidden)).is_err());

    let transient = TilerError::Io(IoError::HttpStatus {
        status: 503,
        url: "https://ok.example/a.tif".into(),
    });
    assert!(!transient.is_fatal());
    assert_eq!(tolerate_asset_failure::<u32>(Err(transient)).unwrap(), None);
    assert_eq!(tolerate_asset_failure(Ok(42u32)).unwrap(), Some(42));
}
