use super::*;
use crate::test_support::{band_style, rgb_style};
use cogzilla_io::{IoError, MemoryByteStore};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample};

fn make_3band_f64_3857_cog(
    tile: TileCoord,
    dim: u32,
    pixel_fn: impl Fn(u32, u32) -> [f64; 3],
) -> Vec<u8> {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    GeoTiffBuilder::new(dim, dim)
        .bounds([min_x, min_y, max_x, max_y])
        .epsg(3857)
        .build_raw(3, GeoTiffSample::F64, GeoTiffLayout::Planar, |buf| {
            for b in 0..3 {
                for y in 0..dim {
                    for x in 0..dim {
                        buf.extend_from_slice(&pixel_fn(x, y)[b].to_le_bytes());
                    }
                }
            }
        })
}

fn make_3band_3857_cog(
    tile: TileCoord,
    dim: u32,
    pixel_fn: impl Fn(u32, u32) -> [f32; 3],
) -> Vec<u8> {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    GeoTiffBuilder::new(dim, dim)
        .bounds([min_x, min_y, max_x, max_y])
        .epsg(3857)
        .build_f32_fn(3, |b, x, y| pixel_fn(x, y)[b])
}

fn parse_npy_header_len(npy: &[u8]) -> usize {
    assert!(npy.len() >= 10 && &npy[..6] == b"\x93NUMPY");
    let hlen = u16::from_le_bytes([npy[8], npy[9]]) as usize;
    10 + hlen
}

fn decode_npy_f32_planes(npy: &[u8]) -> Vec<f32> {
    let start = parse_npy_header_len(npy);
    npy[start..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_npy_f64_planes(npy: &[u8]) -> Vec<f64> {
    let start = parse_npy_header_len(npy);
    npy[start..]
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

#[tokio::test]
async fn raster_planes_slab_matches_single_bands_bit_for_bit() {
    use std::sync::atomic::Ordering;

    let tile = TileCoord::new(0, 0, 0);
    let pixels: Vec<u8> = (0..128u8)
        .flat_map(|y| (0..128u8).flat_map(move |x| [x, y, if x < 32 { 255 } else { x + y }]))
        .collect();
    let cog = GeoTiffBuilder::new(128, 128)
        .bounds(tile_bounds_3857(tile).to_array())
        .epsg(3857)
        .photometric(cogzilla_tiff::geotiff::GeoTiffPhotometric::Rgb)
        .nodata(Some(255.0))
        .gdal_metadata(
            r#"<GDALMetadata>
                <Item name="SCALE" role="scale" sample="2">0.5</Item>
                <Item name="OFFSET" role="offset" sample="2">10</Item>
            </GDALMetadata>"#,
        )
        .build_raw_ifd(3, 8, 1, &pixels);
    let store = MemoryByteStore::new();
    let uri = "mem://rgb.tif";
    store.insert(uri, cog);
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);
    let bands = [3, 1, 2];
    for unscale in [false, true] {
        let req = TileRequest {
            tile,
            tile_size: 256,
            bands: rgb_style(bands, [0.0; 3], [255.0; 3]),
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale,
        };
        let read = |selection| {
            ctx.raster_planes(
                uri,
                selection,
                &req,
                ResampleMode::Bilinear,
                ResampleMode::Nearest,
                None,
            )
        };
        let before = ctx.stats.tiles_served.load(Ordering::Relaxed);
        let (planes, sample_type) = read(&bands).await.unwrap();
        assert_eq!(ctx.stats.tiles_served.load(Ordering::Relaxed), before + 1);
        assert_eq!(planes.len(), bands.len());
        assert!(planes[0][0].is_nan());
        assert!(planes[1][0].is_finite());
        assert_eq!(
            planes[0][256 * 256 - 1],
            if unscale { 137.0 } else { 254.0 }
        );
        for (i, band) in bands.iter().enumerate() {
            let (single, ty) = read(std::slice::from_ref(band)).await.unwrap();
            assert_eq!(sample_type, ty);
            assert!(
                planes[i]
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(single[0].iter().map(|v| v.to_bits())),
                "band {band}, unscale={unscale}"
            );
        }
    }
}

#[tokio::test]
async fn mosaic_f64_matches_f32_with_partial_band_coverage_and_no_early_exit() {
    let tile = TileCoord::new(0, 0, 0);
    let dim = 256u32;
    let n_px = (dim * dim) as usize;

    // Scene 1 (Float64): left half has band 0 = NaN, bands 1..2 = valid; right half all NaN.
    // Previously RawF64/NpyF64 used `any_valid` + `!canvas[i].is_nan()`, causing it to
    // write (NaN, 10, 20) and increment `filled`, then re-enter on Scene 2 and double-count
    // `filled`, hitting `filled >= total_pixels` and exiting BEFORE reading Scene 3!
    let scene1 = make_3band_f64_3857_cog(tile, dim, |x, _y| {
        if x < dim / 2 {
            [f64::NAN, 10.0, 20.0]
        } else {
            [f64::NAN, f64::NAN, f64::NAN]
        }
    });
    // Scene 2 (Float64): left half all valid (100, 200, 300); right half all NaN.
    let scene2 = make_3band_f64_3857_cog(tile, dim, |x, _y| {
        if x < dim / 2 {
            [100.0, 200.0, 300.0]
        } else {
            [f64::NAN, f64::NAN, f64::NAN]
        }
    });
    // Scene 3 (Float32): right half (x >= dim/2, y < dim-2) all valid (40, 50, 60);
    // bottom-right all NaN. Also exercises heterogeneous f32-into-f64 compositing!
    let scene3 = make_3band_3857_cog(tile, dim, |x, y| {
        if x >= dim / 2 && y < dim - 2 {
            [40.0, 50.0, 60.0]
        } else {
            [f32::NAN, f32::NAN, f32::NAN]
        }
    });

    let store = MemoryByteStore::new();
    store.insert("mem://s1.tif", scene1);
    store.insert("mem://s2.tif", scene2);
    store.insert("mem://s3.tif", scene3);
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let scenes = vec![
        vec!["mem://s1.tif".to_string()],
        vec!["mem://s2.tif".to_string()],
        vec!["mem://s3.tif".to_string()],
    ];
    let base_req = TileRequest {
        tile,
        tile_size: dim,
        bands: rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]),
        resample: ResampleMode::Nearest,
        format: OutputFormat::Npy,
        unscale: false,
    };
    let mut req_f64 = base_req.clone();
    req_f64.format = OutputFormat::NpyF64;

    let npy_f32 = ctx.render_mosaic_scenes(&scenes, &base_req).await.unwrap();
    let npy_f64 = ctx.render_mosaic_scenes(&scenes, &req_f64).await.unwrap();

    let vals_f32 = decode_npy_f32_planes(&npy_f32);
    let vals_f64 = decode_npy_f64_planes(&npy_f64);
    // 3 data bands + 1 validity mask band.
    assert_eq!(vals_f32.len(), 4 * n_px);
    assert_eq!(vals_f64.len(), 4 * n_px);

    // Data bands (0..3*n_px): exact value parity (including NaN positions).
    for idx in 0..(3 * n_px) {
        let a = vals_f32[idx] as f64;
        let b = vals_f64[idx];
        if a.is_nan() {
            assert!(b.is_nan(), "data mismatch at elem {idx}: f32=NaN, f64={b}");
        } else {
            assert_eq!(a, b, "data mismatch at elem {idx}: f32={a}, f64={b}");
        }
    }
    // Mask band (3*n_px..4*n_px): identical per-pixel validity (f32 uses 255.0, typed f64 uses f64::MAX).
    for i in 0..n_px {
        let m32 = vals_f32[3 * n_px + i] > 0.0;
        let m64 = vals_f64[3 * n_px + i] > 0.0;
        assert_eq!(m32, m64, "mask mismatch at pixel {i}: f32={m32}, f64={m64}");
    }

    // Scene 2 fills only the missing left band. Scene 3 must still supply
    // the right half, leaving the bottom-right hole masked.
    let left_px = 0usize;
    assert_eq!(vals_f64[left_px], 100.0);
    assert_eq!(vals_f64[n_px + left_px], 10.0);
    assert_eq!(vals_f64[2 * n_px + left_px], 20.0);
    assert!(vals_f64[3 * n_px + left_px] > 0.0);
    assert_eq!(vals_f32[3 * n_px + left_px], 255.0);

    let right_top_px = (dim / 2) as usize;
    assert_eq!(vals_f64[right_top_px], 40.0);
    assert_eq!(vals_f64[n_px + right_top_px], 50.0);
    assert_eq!(vals_f64[2 * n_px + right_top_px], 60.0);
    assert!(vals_f64[3 * n_px + right_top_px] > 0.0);
    assert_eq!(vals_f32[3 * n_px + right_top_px], 255.0);

    let right_bot_px = ((dim - 1) * dim + dim - 1) as usize;
    assert!(vals_f64[right_bot_px].is_nan());
    assert!(vals_f64[3 * n_px + right_bot_px] <= 0.0);
    assert_eq!(vals_f32[3 * n_px + right_bot_px], 0.0);
}

#[test]
fn composite_rgba_first_tracks_partial_alpha_filled_and_opaque_separately() {
    let mut canvas = vec![0u8; 2 * 4];
    let mut filled = 0usize;
    let mut opaque = 0usize;

    // Pixel 0: semi-transparent (alpha = 128), Pixel 1: opaque (alpha = 255).
    let scene1 = [10, 20, 30, 128, 40, 50, 60, 255];
    composite_rgba_first(&mut canvas, &scene1, &mut filled, &mut opaque);
    assert_eq!(filled, 2);
    assert_eq!(opaque, 1);

    // Second scene must not overwrite already-claimed partial-alpha pixel 0.
    let scene2 = [99, 99, 99, 255, 88, 88, 88, 255];
    composite_rgba_first(&mut canvas, &scene2, &mut filled, &mut opaque);
    assert_eq!(filled, 2);
    assert_eq!(opaque, 1);
    assert_eq!(&canvas[..4], &[10, 20, 30, 128]);
    assert_eq!(&canvas[4..8], &[40, 50, 60, 255]);
}

#[test]
fn skippable_scene_error_policy_classifies_variants_consistently() {
    // Skippable per-scene errors:
    assert!(is_skippable_scene_error(&TilerError::Io(IoError::from(
        std::io::Error::new(std::io::ErrorKind::NotFound, "missing")
    ))));
    assert!(is_skippable_scene_error(&TilerError::Upstream(
        "upstream 502".into()
    )));
    assert!(is_skippable_scene_error(&TilerError::RequestTimeout(
        "timed out".into()
    )));
    assert!(is_skippable_scene_error(&TilerError::NotFound(
        "no overlap".into()
    )));
    assert!(is_skippable_scene_error(&TilerError::Shared(Arc::new(
        TilerError::Upstream("shared 502".into())
    ))));

    // Non-skippable fatal or client/request errors:
    assert!(!is_skippable_scene_error(&TilerError::Io(
        IoError::Forbidden("ssrf".into())
    )));
    assert!(!is_skippable_scene_error(&TilerError::Shared(Arc::new(
        TilerError::Io(IoError::Forbidden("ssrf".into()))
    ))));
    assert!(!is_skippable_scene_error(&TilerError::BadRequest(
        "band out of range".into()
    )));
    assert!(!is_skippable_scene_error(&TilerError::LimitExceeded(
        "budget".into()
    )));
    assert!(!is_skippable_scene_error(&TilerError::NotImplemented(
        "unsupported".into()
    )));
}

#[test]
fn composite_float_first_masks_only_when_all_bands_are_nan() {
    // 3 bands, 4 pixels:
    // px 0: band 0 = NaN, bands 1..2 valid -> valid (claimed by scene 1)
    // px 1: bands 0, 2 = NaN, band 1 valid -> valid (claimed by scene 1)
    // px 2: all bands NaN -> invalid in scene 1, claimed by scene 2
    // px 3: all bands NaN in both scenes -> remains NaN / unfilled
    let bands = 3usize;
    let n_px = 4usize;
    let encode_f32 =
        |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let scene1 = encode_f32(&[
        // band 0
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        // band 1
        10.0,
        20.0,
        f32::NAN,
        f32::NAN,
        // band 2
        30.0,
        f32::NAN,
        f32::NAN,
        f32::NAN,
    ]);
    let scene2 = encode_f32(&[
        // band 0
        100.0,
        101.0,
        102.0,
        f32::NAN,
        // band 1
        200.0,
        201.0,
        202.0,
        f32::NAN,
        // band 2
        300.0,
        301.0,
        302.0,
        f32::NAN,
    ]);

    let mut acc = FirstCanvas::f32(n_px, Some(bands));
    assert!(acc.push_f32_bytes(&scene1).unwrap());
    let (_, _, filled_mask, filled) = acc.clone().into_f32(bands);
    assert_eq!(filled, 2);
    assert_eq!(filled_mask, [true, true, false, false]);

    assert!(acc.push_f32_bytes(&scene2).unwrap());
    let (_, canvas, filled_mask, filled) = acc.into_f32(bands);
    assert_eq!(filled, 3);
    assert_eq!(filled_mask, [true, true, true, false]);

    // Keep the valid front samples and fill only the gaps.
    assert_eq!(canvas[0], 100.0);
    assert_eq!(canvas[n_px], 10.0);
    assert_eq!(canvas[2 * n_px], 30.0);

    assert_eq!(canvas[1], 101.0);
    assert_eq!(canvas[n_px + 1], 20.0);
    assert_eq!(canvas[2 * n_px + 1], 301.0);

    // px 2 came from scene 2.
    assert_eq!(canvas[2], 102.0);
    assert_eq!(canvas[n_px + 2], 202.0);
    assert_eq!(canvas[2 * n_px + 2], 302.0);

    // px 3 remains all-NaN.
    assert!(canvas[3].is_nan());
    assert!(canvas[n_px + 3].is_nan());
    assert!(canvas[2 * n_px + 3].is_nan());
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn make_3band_nodata_u8_cog(
    tile: TileCoord,
    dim: u32,
    nodata: &str,
    pixel_fn: impl Fn(u32, u32) -> [u8; 3],
) -> Vec<u8> {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    GeoTiffBuilder::new(dim, dim)
        .bounds([min_x, min_y, max_x, max_y])
        .epsg(3857)
        .nodata(nodata.parse().ok())
        .build_raw(3, GeoTiffSample::U8, GeoTiffLayout::Chunky, |buf| {
            for y in 0..dim {
                for x in 0..dim {
                    buf.extend_from_slice(&pixel_fn(x, y));
                }
            }
        })
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn make_3band_nodata_i16_cog(
    tile: TileCoord,
    dim: u32,
    nodata: &str,
    pixel_fn: impl Fn(u32, u32) -> [i16; 3],
) -> Vec<u8> {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    GeoTiffBuilder::new(dim, dim)
        .bounds([min_x, min_y, max_x, max_y])
        .epsg(3857)
        .nodata(nodata.parse().ok())
        .build_raw(3, GeoTiffSample::I16, GeoTiffLayout::Planar, |buf| {
            for b in 0..3 {
                for y in 0..dim {
                    for x in 0..dim {
                        buf.extend_from_slice(&pixel_fn(x, y)[b].to_le_bytes());
                    }
                }
            }
        })
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), feature = "zonal"))]
#[tokio::test]
async fn mosaic_npy_single_band_nodata_matches_cog_for_u8_and_i16() {
    use crate::mosaic::render_ops::{
        MosaicTileRenderOpts, render_mosaic_scenes_styled_with_coverage,
    };
    use cogzilla_kernel::pixel_selection::Selection;

    let tile = TileCoord::new(9, 270, 173);
    let dim = 256u32;
    let n_px = (dim * dim) as usize;

    // 53 pixels with only band 0 == 7, 10 pixels with all 3 bands == 7, rest != 7.
    let u8_cog = make_3band_nodata_u8_cog(tile, dim, "7", |x, y| {
        let idx = y * dim + x;
        if idx < 10 {
            [7, 7, 7]
        } else if idx < 63 {
            [7, 50, 100]
        } else {
            [20, 40, 60]
        }
    });
    let i16_cog = make_3band_nodata_i16_cog(tile, dim, "7", |x, y| {
        let idx = y * dim + x;
        if idx < 10 {
            [7, 7, 7]
        } else if idx < 63 {
            [7, -50, 100]
        } else {
            [20, 40, 60]
        }
    });

    let store = MemoryByteStore::new();
    store.insert("mem://u8_nd7.tif", u8_cog);
    store.insert("mem://i16_nd7.tif", i16_cog);
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);

    let expected_valid = n_px - 10;
    for uri in ["mem://u8_nd7.tif", "mem://i16_nd7.tif"] {
        let cog = ctx.open_cog(uri).await.unwrap();
        let req = TileRequest {
            tile,
            tile_size: dim,
            bands: rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]),
            resample: ResampleMode::Nearest,
            format: OutputFormat::Npy,
            unscale: false,
        };

        // 1. Direct /cog tile .npy
        let cog_npy = ctx
            .render_tile_with_ortho(&cog, &req, &crate::ortho::OrthoOptions::default())
            .await
            .unwrap();
        let cog_vals = decode_npy_f32_planes(&cog_npy);
        let cog_valid = cog_vals[3 * n_px..4 * n_px]
            .iter()
            .filter(|&&m| m > 0.0)
            .count();
        assert_eq!(cog_valid, expected_valid, "{uri}: /cog valid pixel count");

        // 2. Mosaic styled .npy path (used by /mosaicjson/tiles/...npy and /mosaic/{name}/tiles/...npy)
        let scenes = vec![vec![uri.to_string()]];
        let mut failed = Vec::new();
        let style = req.bands.clone();
        let opts = MosaicTileRenderOpts {
            common_nodata: None,
            headers: None,
            output_dtype: None,
            pixel_selection: Selection::First,
            nodata: None,
            buffer: 0.0,
            unscale: false,
            return_mask: true,
            bidx_empty: true,
            has_expr: false,
            has_algorithm: false,
            look: crate::mosaic::render_ops::MosaicLook {
                colormap: ColormapName::Grayscale,
                colormap_explicit: false,
                custom_colormap_json: None,
                colormap_type_linear: false,
                colormap_space: cogzilla_kernel::ColormapSpace::Srgb,
                registered_colormap: None,
                rescale: &[],
                color_formula: None,
                resample: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
            },
            quality_expr: None,
            style_bands: None,
            count_algorithm: None,
        };
        let treq = crate::plan::tile::ResolvedTileRequest {
            tile,
            tile_size: dim,
            style,
            resample: ResampleMode::Nearest,
            format: OutputFormat::Npy,
            unscale: false,
        };
        let mosaic_npy = render_mosaic_scenes_styled_with_coverage(
            &ctx,
            &scenes,
            treq,
            &opts,
            false,
            true,
            false,
            &mut failed,
        )
        .await
        .unwrap()
        .bytes;
        let mosaic_vals = decode_npy_f32_planes(&mosaic_npy);
        let mosaic_valid = mosaic_vals[3 * n_px..4 * n_px]
            .iter()
            .filter(|&&m| m > 0.0)
            .count();
        assert_eq!(
            mosaic_valid, cog_valid,
            "{uri}: mosaic styled .npy valid pixel count must match /cog .npy"
        );

        // 3. Multi-scene engine .npy path (render_mosaic_impl -> composite_float_first)
        let two_scenes = vec![vec![uri.to_string()], vec![uri.to_string()]];
        let multi_npy = ctx.render_mosaic_scenes(&two_scenes, &req).await.unwrap();
        let multi_vals = decode_npy_f32_planes(&multi_npy);
        let multi_valid = multi_vals[3 * n_px..4 * n_px]
            .iter()
            .filter(|&&m| m > 0.0)
            .count();
        assert_eq!(
            multi_valid, cog_valid,
            "{uri}: multi-scene mosaic .npy valid pixel count must match /cog .npy"
        );
    }
}

#[tokio::test]
async fn out_of_bounds_first_scene_preserves_dtype_and_leaves_pixels_for_second() {
    use crate::array_type::DtypeRule;
    use cogzilla_raster::SampleType;
    use std::sync::atomic::Ordering;

    let tile = TileCoord::new(6, 10, 20);
    let away = TileCoord::new(6, 40, 40);
    let store = MemoryByteStore::new();
    store.insert(
        "mem://away.tif",
        make_3band_f64_3857_cog(away, 256, |_, _| [99.0; 3]),
    );
    store.insert(
        "mem://here.tif",
        make_3band_3857_cog(tile, 256, |_, _| [10.0, 20.0, 30.0]),
    );
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);
    let scenes = vec![
        vec!["mem://away.tif".to_string()],
        vec!["mem://here.tif".to_string()],
    ];
    let mut req = TileRequest {
        tile,
        tile_size: 256,
        // XYZ speckle with no post-expression emits both input planes.
        bands: RenderStyle::Speckle {
            bands_1based: vec![1, 2],
            algorithm: cogzilla_kernel::SpeckleAlgorithm::Lee {
                window: 3,
                looks: 1.0,
                to_db: false,
            },
            post: None,
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
            colormap: ColormapName::Grayscale,
        },
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawF32,
        unscale: false,
    };
    let empty_count = || ctx.stats.empty_short_circuits.load(Ordering::Relaxed);
    let before = empty_count();
    let raw = ctx.render_mosaic_scenes(&scenes, &req).await.unwrap();
    assert_eq!(empty_count(), before + 1);
    let n = 256 * 256;
    assert_eq!(raw.len(), 2 * n * 4);
    for (plane, value) in raw.chunks_exact(n * 4).zip([10.0f32, 20.0]) {
        assert!(
            plane
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&px| f32::from_le_bytes(px) == value)
        );
    }

    let mut opened = DtypeRule::empty();
    let mut contributions = 0;
    ctx.stream_mosaic_values(
        &scenes,
        &req,
        OutputFormat::RawF32,
        None,
        &mut opened,
        |data, kind, _| {
            assert_eq!(kind, Some(SampleType::Float32));
            assert_eq!(data, raw.as_ref());
            contributions += 1;
        },
    )
    .await
    .unwrap();
    assert_eq!(contributions, 1);
    assert_eq!(
        opened,
        DtypeRule::of(SampleType::Float64).merge(DtypeRule::of(SampleType::Float32))
    );

    let mut opened_f64 = DtypeRule::empty();
    let mut contributions_f64 = 0;
    ctx.stream_mosaic_values(
        &scenes,
        &req,
        OutputFormat::RawF64,
        None,
        &mut opened_f64,
        |data, kind, _| {
            assert_eq!(kind, Some(SampleType::Float32));
            assert_eq!(data.len(), 2 * n * 8);
            contributions_f64 += 1;
        },
    )
    .await
    .unwrap();
    assert_eq!(contributions_f64, 1);
    assert_eq!(opened_f64, opened);

    req.format = OutputFormat::RawRgba;
    req.bands = rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]);
    let before = empty_count();
    let rgba = ctx.render_mosaic_scenes(&scenes, &req).await.unwrap();
    assert_eq!(empty_count(), before + 1);
    assert_eq!(rgba.len(), n * 4);
    assert!(
        rgba.as_chunks::<4>()
            .0
            .iter()
            .all(|&px| px == [10, 20, 30, 255])
    );
}

#[tokio::test]
async fn out_of_bounds_multi_cog_scene_carries_empty_receipt() {
    let store = MemoryByteStore::new();
    let assets = ["mem://one.tif", "mem://two.tif"];
    for uri in assets {
        store.insert(
            uri,
            GeoTiffBuilder::new(256, 256)
                .epsg(3857)
                .bounds(tile_bounds_3857(TileCoord::new(6, 40, 40)).to_array())
                .build_f64_const(&[99.0]),
        );
    }
    let ctx = TilerContext::new(store, 16 * 1024 * 1024);
    let req = TileRequest {
        tile: TileCoord::new(6, 10, 20),
        tile_size: 256,
        bands: RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        },
        resample: ResampleMode::Nearest,
        format: OutputFormat::RawF32,
        unscale: false,
    };
    let (scene, rule, resample) = ctx
        .render_mosaic_scene(&assets, req.dispatch(&req.bands), None, false, None)
        .await
        .map_err(SceneFailure::into_error)
        .unwrap();
    assert_eq!(resample, req.resample);
    assert_eq!(scene, SceneRaster::Empty);
    assert_eq!(rule.resolve(), Some(cogzilla_raster::SampleType::Float64));
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn unscale_cancellation_cog_tile_expression_and_mosaic_selection() {
    use crate::mosaic::render_ops::{
        MosaicTileRenderOpts, render_mosaic_scenes_styled_with_coverage,
    };
    use cogzilla_kernel::pixel_selection::Selection;

    let tile = TileCoord::new(9, 270, 173);

    // Keep the 2x2 source and sample each quadrant of a supported XYZ tile.
    let dim = 256;
    let n = (dim * dim) as usize;
    let centers = [
        64 * 256 + 64,
        64 * 256 + 192,
        192 * 256 + 64,
        192 * 256 + 192,
    ];
    let store = MemoryByteStore::new();
    for (uri, scale, offset, values) in [
        (
            "mem://first.tif",
            -16_777_216.,
            16_777_217.,
            [1i16, 7, 1, 1],
        ),
        ("mem://second.tif", 0.5, -0.5, [2; 4]),
    ] {
        let xml = format!(
            r#"<GDALMetadata>
            <Item name="SCALE" role="scale" sample="0">{scale}</Item>
            <Item name="OFFSET" role="offset" sample="0">{offset}</Item>
        </GDALMetadata>"#
        );
        let data = GeoTiffBuilder::new(2, 2)
            .bounds(tile_bounds_3857(tile).to_array())
            .epsg(3857)
            .nodata(Some(7.))
            .gdal_metadata(xml)
            .build_raw_ifd(
                1,
                16,
                2,
                &values
                    .into_iter()
                    .flat_map(i16::to_le_bytes)
                    .collect::<Vec<_>>(),
            );
        store.insert(uri, data);
    }
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog("mem://first.tif").await.unwrap();
    assert_eq!(cog.index.band_scale_f64(0), -16_777_216.);
    assert_eq!(cog.index.band_offset_f64(0), 16_777_217.);
    let req = TileRequest {
        tile,
        tile_size: dim,
        bands: band_style(1, (0., 255.), ColormapName::Grayscale),
        resample: ResampleMode::Nearest,
        format: OutputFormat::Npy,
        unscale: true,
    };
    let expr = RenderStyle::ExprVm {
        prog: crate::ExprProgram::compile("b1*2+3").unwrap(),
        rescale: (0., 255.),
        colormap: ColormapName::Grayscale,
    };
    for (bands, expected) in [(req.bands.clone(), 1.), (expr, 5.)] {
        let tile_req = TileRequest {
            bands,
            ..req.clone()
        };
        let npy = ctx
            .render_tile_with_ortho(&cog, &tile_req, &crate::ortho::OrthoOptions::default())
            .await
            .unwrap();
        let vals = decode_npy_f32_planes(&npy);
        assert_eq!(centers.map(|i| vals[n + i] > 0.), [true, false, true, true]);
        for i in [centers[0], centers[2], centers[3]] {
            assert_eq!(vals[i], expected);
        }
    }
    let second = ctx.open_cog("mem://second.tif").await.unwrap();
    assert_eq!(second.index.band_scale_f64(0), 0.5);
    assert_eq!(second.index.band_offset_f64(0), -0.5);
    let scenes = vec![
        vec!["mem://first.tif".to_string()],
        vec!["mem://second.tif".to_string()],
    ];
    for (selection, expected) in [
        (Selection::First, 1.),
        (Selection::Mean, 0.75),
        (Selection::Highest, 1.),
        (Selection::Lowest, 0.5),
    ] {
        let mut failed = Vec::new();
        let style = req.bands.clone();
        let opts = MosaicTileRenderOpts {
            common_nodata: None,
            headers: None,
            output_dtype: None,
            pixel_selection: selection,
            nodata: None,
            buffer: 0.0,
            unscale: true,
            return_mask: true,
            bidx_empty: true,
            has_expr: false,
            has_algorithm: false,
            look: crate::mosaic::render_ops::MosaicLook {
                colormap: ColormapName::Grayscale,
                colormap_explicit: false,
                custom_colormap_json: None,
                colormap_type_linear: false,
                colormap_space: cogzilla_kernel::ColormapSpace::Srgb,
                registered_colormap: None,
                rescale: &[],
                color_formula: None,
                resample: ResampleMode::Nearest,
                reproject: ResampleMode::Nearest,
            },
            quality_expr: None,
            style_bands: None,
            count_algorithm: None,
        };
        let treq = crate::plan::tile::ResolvedTileRequest {
            tile,
            tile_size: dim,
            style,
            resample: ResampleMode::Nearest,
            format: OutputFormat::Npy,
            unscale: true,
        };
        let mosaic_npy = render_mosaic_scenes_styled_with_coverage(
            &ctx,
            &scenes,
            treq,
            &opts,
            false,
            true,
            false,
            &mut failed,
        )
        .await
        .unwrap()
        .bytes;
        let mosaic_vals = decode_npy_f32_planes(&mosaic_npy);

        assert!(failed.is_empty());
        assert_eq!(
            centers.map(|i| mosaic_vals[i]),
            [expected, 0.5, expected, expected],
            "{selection}"
        );
    }
}
