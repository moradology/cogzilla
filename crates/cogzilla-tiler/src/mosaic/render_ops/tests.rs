use super::*;
use crate::cog::TileRequest;
use crate::mosaic::composite_ops::{MosaicBboxCompositeOpts, render_mosaic_scenes_bbox_composite};
use crate::plan::RenderStyle;
use cogzilla_kernel::ColormapName;
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_tiff::fixture::GeoTiffBuilder;

fn write_temp_cog(name: &str, tile: TileCoord, bands: usize, val: f32) -> std::path::PathBuf {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let bytes = GeoTiffBuilder::new(8, 8)
        .bounds([min_x, min_y, max_x, max_y])
        .epsg(3857)
        .build_f32_const(&vec![val; bands]);
    let dir = std::env::temp_dir().join(format!(
        "cogzilla-mosaic-err-policy-{}-{name}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("scene.tif");
    std::fs::write(&path, bytes).unwrap();
    path
}

#[tokio::test]
async fn failing_scene_error_policy_is_consistent_across_all_mosaic_paths() {
    let tile = TileCoord::new(0, 0, 0);
    let one_band_path = write_temp_cog("one-band", tile, 1, 42.0);
    let three_band_path = write_temp_cog("three-band", tile, 3, 99.0);
    let missing_path = one_band_path.with_file_name("does-not-exist.tif");

    let one_band_uri = one_band_path.to_string_lossy().into_owned();
    let three_band_uri = three_band_path.to_string_lossy().into_owned();
    let missing_uri = missing_path.to_string_lossy().into_owned();

    let store = cogzilla_io::CogStore::new(16 * 1024 * 1024);
    let tiler = TilerContext::new(store, 16 * 1024 * 1024);

    // --- Case A: BadRequest (band 3 requested on a 1-band scene followed by a 3-band scene) ---
    // Every mosaic path must surface BadRequest (400) rather than silently skipping it.
    let bad_req_scenes = vec![vec![one_band_uri.clone()], vec![three_band_uri.clone()]];
    let band3_style = RenderStyle::SingleBand {
        band_1based: 3,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };
    let band3_req = TileRequest {
        tile,
        tile_size: 256,
        bands: RenderStyle::SingleBand {
            band_1based: 3,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        },
        resample: ResampleMode::Nearest,
        format: OutputFormat::Png,
        unscale: false,
    };

    // 1) engine.rs fast path
    let err_engine = tiler
        .render_mosaic_scenes_with_report(&bad_req_scenes, &band3_req)
        .await
        .unwrap_err();
    assert!(
        matches!(err_engine, TilerError::BadRequest(_)),
        "engine.rs expected BadRequest, got {err_engine:?}"
    );

    // 2) render_ops.rs needs_bbox_mosaic RGBA path (buffer > 0)
    let mut failed = Vec::new();
    let opts_buf = MosaicTileRenderOpts {
        common_nodata: None,
        headers: None,
        output_dtype: None,
        pixel_selection: Selection::First,
        nodata: None,
        buffer: 1.0,
        unscale: false,
        return_mask: true,
        bidx_empty: false,
        has_expr: false,
        has_algorithm: false,
        look: plain_look(true),
        quality_expr: None,
    };
    let err_styled_rgba = render_mosaic_scenes_styled(
        &tiler,
        &bad_req_scenes,
        MosaicTileSpec {
            tile,
            tile_size: 8,
            style: band3_style.clone(),
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale: false,
        },
        &opts_buf,
        false,
        true,
        &mut failed,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_styled_rgba, TilerError::BadRequest(_)),
        "render_ops.rs RGBA path expected BadRequest, got {err_styled_rgba:?}"
    );

    // 3) render_ops.rs needs_bbox_mosaic Npy path
    let err_styled_npy = render_mosaic_scenes_styled(
        &tiler,
        &bad_req_scenes,
        MosaicTileSpec {
            tile,
            tile_size: 8,
            style: band3_style.clone(),
            resample: ResampleMode::Nearest,
            format: OutputFormat::Npy,
            unscale: false,
        },
        &opts_buf,
        false,
        true,
        &mut failed,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_styled_npy, TilerError::BadRequest(_)),
        "render_ops.rs Npy path expected BadRequest, got {err_styled_npy:?}"
    );

    // 4) render_ops.rs pixel_selection=Mean path
    let mut opts_mean = opts_buf.clone();
    opts_mean.pixel_selection = Selection::Mean;
    let err_mean = render_mosaic_scenes_styled(
        &tiler,
        &bad_req_scenes,
        MosaicTileSpec {
            tile,
            tile_size: 8,
            style: band3_style.clone(),
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale: false,
        },
        &opts_mean,
        false,
        true,
        &mut failed,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_mean, TilerError::BadRequest(_)),
        "render_ops.rs pixel_selection=Mean expected BadRequest, got {err_mean:?}"
    );

    // 5) composite_ops.rs bbox composite path
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let bbox_opts = MosaicBboxCompositeOpts {
        common_nodata: None,
        output_dtype: None,
        pixel_selection: Selection::First,
        nodata: None,
        unscale: false,
        return_mask: true,
        bidx_empty: false,
        has_expr: false,
        has_algorithm: false,
        has_custom_colormap: false,
        colormap: ColormapName::Grayscale,
        color_formula: None,
        quality_expr: None,
    };
    let err_bbox = render_mosaic_scenes_bbox_composite(
        &tiler,
        &bad_req_scenes,
        [min_x, min_y, max_x, max_y],
        &CrsModel::WEB_MERCATOR,
        8,
        8,
        None,
        &bbox_opts,
        OutputFormat::Png,
        "image/png",
        |_, _| Ok(band3_style.clone()),
        |_, _, _| OutputFormat::Png,
        |_, _| {},
        |_, _| Ok(None),
        |_| ResampleMode::Nearest,
        |_, n_px, _, _| Ok(vec![255u8; n_px * 4]),
        |b, _, _| Ok(b),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_bbox, TilerError::BadRequest(_)),
        "composite_ops.rs expected BadRequest, got {err_bbox:?}"
    );

    // --- Case B: Skippable missing scene followed by a valid scene ---
    // Every mosaic path must skip the unreadable scene and succeed with the valid scene.
    let skippable_scenes = vec![vec![missing_uri.clone()], vec![three_band_uri.clone()]];
    let band1_style = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };
    let band1_req = TileRequest {
        tile,
        tile_size: 256,
        bands: RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        },
        resample: ResampleMode::Nearest,
        format: OutputFormat::Png,
        unscale: false,
    };

    let (ok_engine, failed_engine) = tiler
        .render_mosaic_scenes_with_report(&skippable_scenes, &band1_req)
        .await
        .unwrap();
    assert!(!ok_engine.is_empty());
    assert_eq!(failed_engine.len(), 1);

    let mut failed_styled = Vec::new();
    let ok_styled = render_mosaic_scenes_styled(
        &tiler,
        &skippable_scenes,
        MosaicTileSpec {
            tile,
            tile_size: 8,
            style: band1_style.clone(),
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
            unscale: false,
        },
        &opts_buf,
        false,
        true,
        &mut failed_styled,
    )
    .await
    .unwrap();
    assert!(!ok_styled.is_empty());
    assert_eq!(failed_styled.len(), 1);

    let (ok_bbox, used_bbox, _failed_bbox) = render_mosaic_scenes_bbox_composite(
        &tiler,
        &skippable_scenes,
        [min_x, min_y, max_x, max_y],
        &CrsModel::WEB_MERCATOR,
        8,
        8,
        None,
        &bbox_opts,
        OutputFormat::Png,
        "image/png",
        |_, _| Ok(band1_style.clone()),
        |_, _, _| OutputFormat::Png,
        |_, _| {},
        |_, _| Ok(None),
        |_| ResampleMode::Nearest,
        |_, n_px, _, _| Ok(vec![255u8; n_px * 4]),
        |b, _, _| Ok(b),
    )
    .await
    .unwrap();
    assert!(!ok_bbox.is_empty());
    assert_eq!(used_bbox, vec![three_band_uri]);

    let _ = std::fs::remove_dir_all(one_band_path.parent().unwrap());
    let _ = std::fs::remove_dir_all(three_band_path.parent().unwrap());
}

#[tokio::test]
async fn styled_mosaic_npy_f64_and_raw_f64_preserve_header_bands_and_nodata() {
    use cogzilla_proj::{TileCoord, tile_bounds_3857};
    use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample};
    use std::path::PathBuf;

    let tile = TileCoord::new(9, 270, 173);
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let dim = 16u32;
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_render_ops_npy_f64_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);

    let write_scene = |name: &str, sample: GeoTiffSample, top_val: f64, bot_val: f64| -> PathBuf {
        let p = dir.join(name);
        let bytes = GeoTiffBuilder::new(dim, dim)
            .bounds([min_x, min_y, max_x, max_y])
            .epsg(3857)
            .build_raw(2, sample, GeoTiffLayout::Planar, |buf| {
                for b in 0..2 {
                    for y in 0..dim {
                        for _x in 0..dim {
                            let base = if y < dim / 2 { top_val } else { bot_val };
                            let v = if base == -9999.0 {
                                base
                            } else {
                                base + (b as f64) * 10.0
                            };
                            match sample {
                                GeoTiffSample::I32 => {
                                    buf.extend_from_slice(&(v as i32).to_le_bytes())
                                }
                                GeoTiffSample::F64 => buf.extend_from_slice(&v.to_le_bytes()),
                                _ => unreachable!(),
                            }
                        }
                    }
                }
            });
        std::fs::write(&p, bytes).unwrap();
        p
    };

    // Scene 1 has nodata (-9999) in top half and 16_777_217 in bottom half.
    // Scene 2 fills top half with 33_554_433.
    let s1_i32 = write_scene("s1_i32.tif", GeoTiffSample::I32, -9999.0, 16_777_217.0);
    let s2_i32 = write_scene("s2_i32.tif", GeoTiffSample::I32, 33_554_433.0, -9999.0);
    let s1_f64 = write_scene("s1_f64.tif", GeoTiffSample::F64, -9999.0, 16_777_217.25);

    let store = cogzilla_io::CogStore::new(16 * 1024 * 1024);
    let tiler = TilerContext::new(store, 16 * 1024 * 1024);

    let opts = MosaicTileRenderOpts {
        common_nodata: None,
        headers: None,
        output_dtype: None,
        pixel_selection: Selection::First,
        nodata: Some(-9999.0),
        buffer: 0.0,
        unscale: false,
        return_mask: true,
        bidx_empty: false,
        has_expr: false,
        has_algorithm: false,
        look: plain_look(false),
        quality_expr: None,
    };
    let style_2b = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };

    // 1. Multi-scene Int32 NpyF64 with nodata=-9999 -> scene 2 fills scene 1's masked top half.
    let scenes_i32 = vec![
        vec![s1_i32.to_string_lossy().into_owned()],
        vec![s2_i32.to_string_lossy().into_owned()],
    ];
    let mut failed = Vec::new();
    let npy_i32 = render_mosaic_scenes_styled(
        &tiler,
        &scenes_i32,
        MosaicTileSpec {
            tile,
            tile_size: dim,
            style: style_2b.clone(),
            resample: ResampleMode::Nearest,
            format: OutputFormat::NpyF64,
            unscale: false,
        },
        &opts,
        false,
        true,
        &mut failed,
    )
    .await
    .unwrap();
    assert!(npy_i32.starts_with(b"\x93NUMPY"), "must have NPY header");
    let hdr_len = usize::from(u16::from_le_bytes([npy_i32[8], npy_i32[9]]));
    let hdr = std::str::from_utf8(&npy_i32[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("'<i4'"), "expected <i4 dtype, got {hdr}");
    assert!(
        hdr.contains("(3, 16, 16)"),
        "expected (3, 16, 16) shape, got {hdr}"
    );
    let body = &npy_i32[10 + hdr_len..];
    let n_px = (dim * dim) as usize;
    assert_eq!(body.len(), 3 * n_px * 4);
    // Top-left came from scene 2 (33_554_433, 33_554_443); bottom-left came from scene 1 (16_777_217, 16_777_227).
    let top_b1 = i32::from_le_bytes(body[0..4].try_into().unwrap());
    let top_b2 = i32::from_le_bytes(body[n_px * 4..n_px * 4 + 4].try_into().unwrap());
    let bot_idx = (dim / 2 * dim) as usize;
    let bot_b1 = i32::from_le_bytes(body[bot_idx * 4..bot_idx * 4 + 4].try_into().unwrap());
    let bot_b2 = i32::from_le_bytes(
        body[(n_px + bot_idx) * 4..(n_px + bot_idx) * 4 + 4]
            .try_into()
            .unwrap(),
    );
    assert_eq!(top_b1, 33_554_433);
    assert_eq!(top_b2, 33_554_443);
    assert_eq!(bot_b1, 16_777_217);
    assert_eq!(bot_b2, 16_777_227);

    // 2. Single-scene Float64 RawF64 with nodata=-9999 -> top half NaN, bottom half exact f64.
    let scenes_f64 = vec![vec![s1_f64.to_string_lossy().into_owned()]];
    let raw_f64 = render_mosaic_scenes_styled(
        &tiler,
        &scenes_f64,
        MosaicTileSpec {
            tile,
            tile_size: dim,
            style: style_2b,
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF64,
            unscale: false,
        },
        &opts,
        false,
        true,
        &mut failed,
    )
    .await
    .unwrap();
    assert_eq!(raw_f64.len(), 2 * n_px * 8);
    let f_top = f64::from_le_bytes(raw_f64[0..8].try_into().unwrap());
    let f_bot_b1 = f64::from_le_bytes(raw_f64[bot_idx * 8..bot_idx * 8 + 8].try_into().unwrap());
    let f_bot_b2 = f64::from_le_bytes(
        raw_f64[(n_px + bot_idx) * 8..(n_px + bot_idx) * 8 + 8]
            .try_into()
            .unwrap(),
    );
    assert!(f_top.is_nan(), "top half should be masked NaN");
    assert_eq!(f_bot_b1, 16_777_217.25);
    assert_eq!(f_bot_b2, 16_777_227.25);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn push_raw_f64_scene_to_fold_preserves_wide_values_1281() {
    let vals_a = [16_777_217.0_f64, 4_294_967_294.0, -1e300, 0.6];
    let vals_b = [2_147_483_647.0_f64, 4_294_967_295.0, 1e300, 0.6];
    let to_bytes = |xs: &[f64]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let raw_a = to_bytes(&vals_a);
    let raw_b = to_bytes(&vals_b);

    let mut fold: Option<FoldStep<f64>> = None;
    let mut taken = 0usize;
    for raw in [&raw_a, &raw_b] {
        assert!(
            push_raw_f64_scene_to_fold(
                &mut fold,
                &mut taken,
                1,
                &RawSceneFoldParams {
                    working_limit: MAX_MEDIAN_BUFFER_BYTES,
                    raw,
                    score_raw: None,
                    last_band_scores: None,
                    n_px: 4,
                    method: Selection::Highest,
                    meta: SceneFoldMeta {
                        dtype_rule: DtypeRule::of(SampleType::Float64),
                        integer: false,
                        round: None,
                        score_round: None,
                        absent: 0.0,
                    },
                    quality_expr: None,
                    limit_hint: "test",
                },
            )
            .unwrap()
        );
    }
    let sel = fold.unwrap().into_closed().into_parts().0.finish().unwrap();
    assert_eq!(sel.bands, 1);
    assert_eq!(sel.values[0], 2_147_483_647.0);
    assert_eq!(sel.values[1], 4_294_967_295.0);
    assert_eq!(sel.values[2].to_bits(), 1e300_f64.to_bits());
    assert_eq!(sel.values[3].to_bits(), 0.6_f64.to_bits());
}

#[tokio::test]
async fn open_scene_cogs_captures_every_asset_version() {
    let tile = TileCoord::new(0, 0, 0);
    let paths = ["capture-a", "capture-b"].map(|name| write_temp_cog(name, tile, 1, 42.0));
    let scene = paths
        .each_ref()
        .map(|path| path.to_string_lossy().into_owned());
    let store = cogzilla_io::CogStore::new(1024 * 1024);
    let (opened, sources) = store
        .capture_cog_reads(open_scene_cogs(&store, &scene, None))
        .await;
    let sources = sources.unwrap();
    assert_eq!(sources.len(), scene.len());
    for (uri, cog) in scene.iter().zip(opened.unwrap()) {
        assert!(
            sources
                .iter()
                .any(|s| s.uri == *uri && s.source_id == cog.source_id)
        );
    }
    for path in paths {
        std::fs::remove_file(path).unwrap();
    }
}

#[tokio::test]
async fn open_scene_cogs_validates_bounds_and_reports_failing_asset_uri() {
    let store = cogzilla_io::MemoryByteStore::new();

    let err_empty = open_scene_cogs(&store, &[], None).await.unwrap_err();
    assert!(matches!(err_empty, TilerError::BadRequest(_)));

    let too_many: Vec<String> = (0..17)
        .map(|i| format!("https://example.com/{i}.tif"))
        .collect();
    let err_many = open_scene_cogs(&store, &too_many, None).await.unwrap_err();
    assert!(matches!(err_many, TilerError::BadRequest(_)));

    // Insert a valid tiny COG for the first asset, omit the second so it fails to fetch.
    let valid_uri = "https://example.com/ok.tif";
    let missing_uri = "https://example.com/missing-band.tif";
    let tiff = GeoTiffBuilder::new(4, 4)
        .bounds([0.0, 0.0, 100.0, 100.0])
        .epsg(3857)
        .build_f32_const(&[1.0]);
    store.insert(valid_uri, tiff);

    let err = open_scene_cogs(
        &store,
        &[valid_uri.to_string(), missing_uri.to_string()],
        None,
    )
    .await
    .unwrap_err();
    match err {
        TilerError::Upstream(msg) => {
            assert!(
                msg.contains("missing-band.tif"),
                "expected failing asset URI in error, got: {msg}"
            );
            assert!(
                !msg.contains("ok.tif"),
                "must not blame first asset when second asset failed, got: {msg}"
            );
        }
        other => panic!("expected BadGateway for missing asset, got: {other:?}"),
    }
}

#[tokio::test]
async fn open_scene_cogs_surfaces_fatal_error_over_earlier_recoverable_error() {
    use cogzilla_io::{ByteStore, IoError, RangeResponse};

    #[derive(Clone)]
    struct SlowFatalStore;

    impl ByteStore for SlowFatalStore {
        async fn get_range(
            &self,
            uri: &str,
            _offset: u64,
            _len: u64,
        ) -> Result<RangeResponse, IoError> {
            if uri.contains("forbidden") {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                Err(IoError::Forbidden("ssrf blocked".into()))
            } else {
                Err(IoError::HttpStatus {
                    status: 404,
                    url: uri.to_string(),
                })
            }
        }

        async fn get_suffix(
            &self,
            _uri: &str,
            _suffix_len: u64,
        ) -> Result<Option<RangeResponse>, IoError> {
            Ok(None)
        }

        async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
            Ok(None)
        }

        async fn get_bytes_capped(&self, uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
            Err(IoError::HttpStatus {
                status: 404,
                url: uri.to_string(),
            })
        }
    }

    impl CogBlockStore for SlowFatalStore {}

    // Asset 0 returns a fatal Forbidden error slower than asset 1's immediate 404;
    // open_scene_cogs must not let the earlier recoverable error swallow the fatal error.
    let err = open_scene_cogs(
        &SlowFatalStore,
        &[
            "https://blocked.internal/forbidden.tif".to_string(),
            "https://example.com/missing.tif".to_string(),
        ],
        None,
    )
    .await
    .unwrap_err();
    assert!(
        err.is_fatal(),
        "expected fatal Forbidden error to surface over earlier 404, got: {err:?}"
    );
}

#[tokio::test]
async fn render_mosaic_scenes_pixel_selection_quality_expr_scores_raw_bands_with_expr() {
    use crate::ExprProgram;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ColormapName;
    use cogzilla_proj::{TileCoord, tile_bounds_3857};

    let tile = TileCoord::new(4, 8, 5);
    let [w, s, e, n] = tile_bounds_3857(tile).to_array();
    let bbox_3857 = [w, s, e, n];
    let tile_size = 8u32;
    let px = (tile_size * tile_size) as usize;

    let make_cog = |b1: f32, b2: f32| -> Vec<u8> {
        GeoTiffBuilder::new(tile_size, tile_size)
            .bounds(bbox_3857)
            .epsg(3857)
            .build_f32_const(&[b1, b2])
    };

    let store = MemoryByteStore::new();
    store.insert("mem://render_ops_qe_a.tif", make_cog(20.0, 90.0));
    store.insert("mem://render_ops_qe_b.tif", make_cog(80.0, 10.0));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![
        vec!["mem://render_ops_qe_a.tif".to_string()],
        vec!["mem://render_ops_qe_b.tif".to_string()],
    ];
    let prog = ExprProgram::compile("b1").unwrap();

    for (style, quality_expr, method, expected) in [
        (
            RenderStyle::ExprVm {
                prog: prog.clone(),
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            },
            "b2",
            Selection::QualityHigh,
            20.0f32,
        ),
        (
            RenderStyle::ExprVm {
                prog: prog.clone(),
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            },
            "b2",
            Selection::QualityLow,
            80.0f32,
        ),
        // Lowered `expression=b1&quality_expr=b2` -> SingleBand(1) must still score raw b2!
        (
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            },
            "b2",
            Selection::QualityHigh,
            20.0f32,
        ),
        (
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            },
            "b2",
            Selection::QualityLow,
            80.0f32,
        ),
        // Lowered `expression=b2&quality_expr=b1` -> SingleBand(2) must score raw b1 (Scene B: 80 > 20 -> b2=10)!
        (
            RenderStyle::SingleBand {
                band_1based: 2,
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            },
            "b1",
            Selection::QualityHigh,
            10.0f32,
        ),
    ] {
        let mut failed = Vec::new();
        let raw = render_mosaic_scenes_pixel_selection(
            &tiler,
            &scenes,
            MosaicTileSpec {
                tile,
                tile_size,
                style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &MosaicTileRenderOpts {
                common_nodata: None,
                headers: None,
                output_dtype: None,
                pixel_selection: method,
                nodata: None,
                buffer: 0.0,
                unscale: false,
                return_mask: true,
                bidx_empty: false,
                has_expr: true,
                has_algorithm: false,
                look: plain_look(false),
                quality_expr: Some(quality_expr),
            },
            &mut failed,
        )
        .await
        .unwrap();
        assert_eq!(raw.len(), px * 4);
        let vals: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert!(
            vals.iter().all(|&v| (v - expected).abs() < 1e-4),
            "quality_expr={quality_expr} method={method:?}: expected {expected}, got {:?}",
            &vals[..4]
        );
    }
}

#[tokio::test]
async fn render_mosaic_scenes_bidx_without_expression_scores_selected_band() {
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ColormapName;
    use cogzilla_proj::{TileCoord, tile_bounds_3857};

    let tile = TileCoord::new(4, 8, 5);
    let [w, s, e, n] = tile_bounds_3857(tile).to_array();
    let bbox_3857 = [w, s, e, n];
    let tile_size = 8u32;
    let px = (tile_size * tile_size) as usize;

    let make_4band = |bands: [f32; 4]| -> Vec<u8> {
        GeoTiffBuilder::new(tile_size, tile_size)
            .bounds(bbox_3857)
            .epsg(3857)
            .build_f32_const(&bands)
    };

    // bidx=2&quality_expr=b1&pixel_selection=quality_high (no expression -> has_expr=false)
    // Scene 1: (10, 200, 50, 90), Scene 2: (20, 100, 150, 10) -> scene 1 (200) must win!
    let store = MemoryByteStore::new();
    store.insert(
        "mem://render_ops_bidx_s1.tif",
        make_4band([10.0, 200.0, 50.0, 90.0]),
    );
    store.insert(
        "mem://render_ops_bidx_s2.tif",
        make_4band([20.0, 100.0, 150.0, 10.0]),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let scenes = vec![
        vec!["mem://render_ops_bidx_s1.tif".to_string()],
        vec!["mem://render_ops_bidx_s2.tif".to_string()],
    ];

    let mut failed = Vec::new();
    let raw = render_mosaic_scenes_pixel_selection(
        &tiler,
        &scenes,
        MosaicTileSpec {
            tile,
            tile_size,
            style: RenderStyle::SingleBand {
                band_1based: 2,
                rescale: (0.0, 255.0),
                colormap: ColormapName::Grayscale,
            },
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawF32,
            unscale: false,
        },
        &MosaicTileRenderOpts {
            common_nodata: None,
            headers: None,
            output_dtype: None,
            pixel_selection: Selection::QualityHigh,
            nodata: None,
            buffer: 0.0,
            unscale: false,
            return_mask: true,
            bidx_empty: false,
            has_expr: false,
            has_algorithm: false,
            look: plain_look(false),
            quality_expr: Some("b1"),
        },
        &mut failed,
    )
    .await
    .unwrap();
    assert_eq!(raw.len(), px * 4);
    let vals: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert!(
        vals.iter().all(|&v| (v - 200.0).abs() < 1e-4),
        "bidx=2&quality_expr=b1 without expression: expected scene 1 (200.0), got {:?}",
        &vals[..4]
    );
}

/// #2059: each resampled integer scene rounds as read before the pixel selection, and so do
/// the bands as read that `quality_expr` scores an expression's scenes on.
#[tokio::test]
async fn render_mosaic_scenes_round_resampled_integer_scenes_2059() {
    use crate::ExprProgram;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ColormapName;
    use cogzilla_proj::{TileCoord, tile_bounds_3857};

    let tile = TileCoord::new(4, 8, 5);
    let [w, s, e, _] = tile_bounds_3857(tile).to_array();
    let res = (e - w) / 8.0;
    // 0.3 of a pixel off the tile's grid, so columns of 18 and 20 read as 18.6 and 19.4.
    let cog = |bands: [fn(u32) -> f64; 2]| {
        let vals: Vec<f64> = bands
            .iter()
            .flat_map(|b| (0..16 * 16).map(move |i| b(i % 16)))
            .collect();
        GeoTiffBuilder::new(16, 16)
            .bounds([w - 4.3 * res, s - 4.0 * res, w + 11.7 * res, s + 12.0 * res])
            .epsg(3857)
            .build_typed_f64(SampleType::Uint8, 2, &vals)
    };
    let store = MemoryByteStore::new();
    store.insert(
        "mem://r2059_a.tif",
        cog([|_| 100.0, |x| 18.0 + 2.0 * f64::from(x % 2)]),
    );
    store.insert(
        "mem://r2059_b.tif",
        cog([|_| 200.0, |x| 20.0 + 2.0 * f64::from(x % 2)]),
    );
    store.insert("mem://r2059_c.tif", cog([|_| 200.0, |_| 19.0]));
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let b2 = RenderStyle::SingleBand {
        band_1based: 2,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };
    let expr_b1 = RenderStyle::ExprVm {
        prog: ExprProgram::compile("b1").unwrap(),
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };
    // Band 2 of a and b rounds to 19 and 21 per scene: a mean of 20, not 19 from 19.6.
    // Scored on b2, a's 18.6 rounds to c's 19: quality_high keeps a (b1 100) on the tie.
    let cases = [
        (["a", "b"], b2, Selection::Mean, None, 20.0),
        (
            ["a", "c"],
            expr_b1,
            Selection::QualityHigh,
            Some("b2"),
            100.0,
        ),
    ];
    for (names, style, method, quality_expr, want) in cases {
        let scenes: Vec<Vec<String>> = names
            .iter()
            .map(|n| vec![format!("mem://r2059_{n}.tif")])
            .collect();
        for format in [OutputFormat::RawF32, OutputFormat::RawF64] {
            let raw = render_mosaic_scenes_pixel_selection(
                &tiler,
                &scenes,
                MosaicTileSpec {
                    tile,
                    tile_size: 8,
                    style: style.clone(),
                    resample: ResampleMode::Bilinear,
                    format,
                    unscale: false,
                },
                &MosaicTileRenderOpts {
                    common_nodata: None,
                    headers: None,
                    output_dtype: None,
                    pixel_selection: method,
                    nodata: None,
                    buffer: 0.0,
                    unscale: false,
                    return_mask: true,
                    bidx_empty: false,
                    has_expr: quality_expr.is_some(),
                    has_algorithm: false,
                    look: MosaicLook {
                        resample: ResampleMode::Bilinear,
                        ..plain_look(false)
                    },
                    quality_expr,
                },
                &mut Vec::new(),
            )
            .await
            .unwrap();
            let vals: Vec<f64> = if format == OutputFormat::RawF32 {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f64::from(f32::from_le_bytes(c)))
                    .collect()
            } else {
                raw.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| f64::from_le_bytes(c))
                    .collect()
            };
            assert_eq!(vals.len(), 64);
            let off = vals.iter().filter(|&&v| (v - want).abs() > 1e-3).count();
            assert_eq!(off, 0, "{names:?} {method:?} {format:?}: {:?}", &vals[..4]);
        }
    }
}

#[tokio::test]
async fn render_mosaic_scenes_quality_expr_skips_nan_expression_output() {
    use crate::ExprProgram;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ColormapName;
    use cogzilla_proj::{TileCoord, tile_bounds_3857};

    let tile = TileCoord::new(4, 8, 5);
    let [w, s, e, n] = tile_bounds_3857(tile).to_array();
    let bbox_3857 = [w, s, e, n];
    let tile_size = 8u32;

    let make_cog = |b1: f32, b2: f32, nodata: Option<f64>| -> Vec<u8> {
        GeoTiffBuilder::new(tile_size, tile_size)
            .bounds(bbox_3857)
            .epsg(3857)
            .nodata(nodata)
            .build_f32_const(&[b1, b2])
    };

    let store = MemoryByteStore::new();
    // Case 1: expression=(b1-b2)/(b1+b2)&quality_expr=b1&pixel_selection=quality_low
    // Scene 1: (0, 0) -> 0/0=NaN, raw b1=0; Scene 2: (3, 1) -> 0.5, raw b1=3 -> Scene 2 (0.5) must win!
    store.insert("mem://render_ops_nan_div_s1.tif", make_cog(0.0, 0.0, None));
    store.insert("mem://render_ops_nan_div_s2.tif", make_cog(3.0, 1.0, None));
    // Case 2: expression=b1&quality_expr=b2&pixel_selection=quality_high with nodata in b1
    // Scene 1: (-9999, 90) with nodata=-9999 -> b1=NaN, raw b2=90; Scene 2: (80, 10) -> b1=80, raw b2=10 -> Scene 2 (80) must win!
    store.insert(
        "mem://render_ops_nan_nd_s1.tif",
        make_cog(-9999.0, 90.0, Some(-9999.0)),
    );
    store.insert(
        "mem://render_ops_nan_nd_s2.tif",
        make_cog(80.0, 10.0, Some(-9999.0)),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    let div_prog = ExprProgram::compile("(b1-b2)/(b1+b2)").unwrap();
    let b1_prog = ExprProgram::compile("b1").unwrap();

    for (scenes, style, quality_expr, method, expected) in [
        (
            vec![
                vec!["mem://render_ops_nan_div_s1.tif".to_string()],
                vec!["mem://render_ops_nan_div_s2.tif".to_string()],
            ],
            RenderStyle::ExprVm {
                prog: div_prog,
                rescale: (-1.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            "b1",
            Selection::QualityLow,
            0.5f32,
        ),
        (
            vec![
                vec!["mem://render_ops_nan_nd_s1.tif".to_string()],
                vec!["mem://render_ops_nan_nd_s2.tif".to_string()],
            ],
            RenderStyle::ExprVm {
                prog: b1_prog,
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            },
            "b2",
            Selection::QualityHigh,
            80.0f32,
        ),
    ] {
        let mut failed = Vec::new();
        let raw = render_mosaic_scenes_pixel_selection(
            &tiler,
            &scenes,
            MosaicTileSpec {
                tile,
                tile_size,
                style,
                resample: ResampleMode::Nearest,
                format: OutputFormat::RawF32,
                unscale: false,
            },
            &MosaicTileRenderOpts {
                common_nodata: None,
                headers: None,
                output_dtype: None,
                pixel_selection: method,
                nodata: None,
                buffer: 0.0,
                unscale: false,
                return_mask: true,
                bidx_empty: false,
                has_expr: true,
                has_algorithm: false,
                look: plain_look(false),
                quality_expr: Some(quality_expr),
            },
            &mut failed,
        )
        .await
        .unwrap();
        let vals: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert!(
            vals.iter().all(|&v| (v - expected).abs() < 1e-4),
            "quality_expr={quality_expr} method={method:?}: expected {expected}, got {:?}",
            &vals[..4]
        );
    }
}

#[test]
fn paint_selected_renders_gray_rgb_rescales_custom_lut_and_formula() {
    // 1-band MultiBand with numeric rescale (0..10) -> mid value 5 maps near 128 gray.
    let sel1 = Selected {
        bands: 1,
        values: vec![0.0, 5.0, 10.0, f32::NAN],
    };
    let style1 = RenderStyle::MultiBand {
        bands_1based: vec![1],
    };
    let rgba = paint_selected(
        sel1.clone(),
        4,
        &style1,
        &[(0.0, 10.0)],
        cogzilla_kernel::ColormapName::Grayscale,
        None,
        None,
    );
    assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
    assert!((rgba[4] as i16 - 128).abs() <= 1 && rgba[7] == 255);
    assert_eq!(&rgba[8..12], &[255, 255, 255, 255]);
    assert_eq!(&rgba[12..16], &[0, 0, 0, 0]);

    // 3-band MultiBand with per-band rescales.
    let sel3 = Selected {
        bands: 3,
        values: vec![5.0, 10.0, 20.0],
    };
    let style3 = RenderStyle::MultiBand {
        bands_1based: vec![1, 2, 3],
    };
    let rgba3 = paint_selected(
        sel3,
        1,
        &style3,
        &[(0.0, 10.0), (0.0, 10.0), (0.0, 20.0)],
        cogzilla_kernel::ColormapName::Grayscale,
        None,
        None,
    );
    assert!((rgba3[0] as i16 - 128).abs() <= 1);
    assert_eq!((rgba3[1], rgba3[2], rgba3[3]), (255, 255, 255));

    // Custom colormap lookup on 1-band Gray.
    let custom = CustomColormapLookup::from_json(
        r#"{"0":[10,20,30,255],"10":[40,50,60,255]}"#,
        cogzilla_kernel::colormap::JsonKind::Discrete,
        cogzilla_kernel::ColormapKeys::Raw,
    )
    .unwrap()
    .unwrap();
    let rgba_lut = paint_selected(
        sel1,
        4,
        &style1,
        &[],
        cogzilla_kernel::ColormapName::Grayscale,
        Some(&custom),
        None,
    );
    assert_eq!(&rgba_lut[0..4], &[10, 20, 30, 255]);
    assert_eq!(&rgba_lut[8..12], &[40, 50, 60, 255]);
    assert_eq!(&rgba_lut[12..16], &[0, 0, 0, 0]);
}

fn plain_look(colormap_explicit: bool) -> MosaicLook<'static> {
    MosaicLook {
        colormap: ColormapName::Grayscale,
        colormap_explicit,
        custom_colormap_json: None,
        colormap_type_linear: false,
        rescale: &[],
        color_formula: None,
        resample: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
    }
}

#[tokio::test]
async fn visual_rgb_folds_preserve_straight_alpha_3216() {
    use cogzilla_io::MemoryByteStore;
    let tile = TileCoord::new(4, 8, 5);
    let bbox = tile_bounds_3857(tile).to_array();
    let style = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.; 3],
        rescale_max: [255.; 3],
    };
    let look = MosaicLook {
        resample: ResampleMode::Average,
        reproject: ResampleMode::Average,
        ..plain_look(false)
    };
    let format = OutputFormat::Png;
    let (polygon, _) = PolygonMask::from_geojson(&serde_json::json!({
        "type":"Polygon","coordinates":[[[-1,39],[24,39],[24,57],[-1,57],[-1,39]]]
    }))
    .unwrap();
    for (pixels, nodata, expected) in [
        ([240u8, 0, 0, 51, 0, 0, 240, 255], None, [40, 0, 200, 153]),
        (
            [0, 160, 40, 51, 100, 100, 100, 255],
            Some(0.),
            [100, 110, 90, 153],
        ),
    ] {
        for (bits, kind) in [(8, 1), (16, 1), (32, 3)] {
            let store = MemoryByteStore::new();
            let mut data = Vec::new();
            for (i, v) in pixels.into_iter().enumerate() {
                match bits {
                    8 => data.push(v),
                    16 => {
                        data.extend((u16::from(v) * if i % 4 == 3 { 257 } else { 1 }).to_le_bytes())
                    }
                    _ => data.extend(f32::from(v).to_le_bytes()),
                }
            }
            let uri = "mem://alpha3216.tif";
            store.insert(
                uri,
                GeoTiffBuilder::new(2, 1)
                    .bounds(bbox)
                    .epsg(3857)
                    .raw_photometric(2)
                    .extra_samples(&[2])
                    .build_raw_ifd(4, bits, kind, &data),
            );
            let opaque = "mem://opaque3216.tif";
            store.insert(
                opaque,
                GeoTiffBuilder::new(2, 1)
                    .bounds(bbox)
                    .epsg(3857)
                    .raw_photometric(2)
                    .build_raw_ifd(3, 8, 1, &[60; 6]),
            );
            let mut tiler = TilerContext::new(store, 4 * 1024 * 1024);
            tiler.force_gpu_always();
            #[cfg(feature = "gpu")]
            eprintln!("3216 GPU available: {}", tiler.accelerated().is_some());
            for cpu_only in [false, true] {
                if cpu_only {
                    tiler.gpu = crate::gpu::GpuSlot::none();
                }
                for method in [
                    Selection::Highest,
                    Selection::Lowest,
                    Selection::Mean,
                    Selection::Median,
                    Selection::Stdev,
                ] {
                    for return_mask in [true, false] {
                        for (count, opaque_first) in [(1, false), (2, false), (2, true)] {
                            let mut scenes = vec![vec![uri.to_owned()]];
                            let mut pixel = expected;
                            if count == 2 {
                                scenes.insert(usize::from(!opaque_first), vec![opaque.to_owned()]);
                                for v in &mut pixel[..3] {
                                    *v = match method {
                                        Selection::Highest => (*v).max(60),
                                        Selection::Lowest => (*v).min(60),
                                        Selection::Stdev => u8::abs_diff(*v, 60) / 2,
                                        _ => *v / 2 + 30,
                                    };
                                }
                                pixel[3] = match method {
                                    Selection::Highest => 255,
                                    Selection::Lowest => 153,
                                    _ => 204,
                                };
                            } else if method == Selection::Stdev {
                                pixel[..3].fill(0);
                            }
                            let opts = MosaicBboxCompositeOpts {
                                common_nodata: None,
                                output_dtype: None,
                                pixel_selection: method,
                                nodata,
                                unscale: false,
                                return_mask,
                                bidx_empty: false,
                                has_expr: false,
                                has_algorithm: false,
                                has_custom_colormap: false,
                                colormap: ColormapName::Grayscale,
                                color_formula: None,
                                quality_expr: None,
                            };
                            let (body, _, _) = render_mosaic_scenes_bbox_composite(
                                &tiler,
                                &scenes,
                                bbox,
                                &CrsModel::WEB_MERCATOR,
                                1,
                                1,
                                opaque_first.then_some(&polygon),
                                &opts,
                                format,
                                "image/png",
                                |_, _| Ok(style.clone()),
                                |_, _, _| format,
                                |_, _| {},
                                |_, _| Ok(None),
                                |_| ResampleMode::Average,
                                |s, n, b, l| look.paint(method, s, n, b, l),
                                |b, _, _| Ok(b),
                            )
                            .await
                            .unwrap();
                            let want = crate::encode::encode_mosaic_rgba_output(
                                &style,
                                1,
                                1,
                                &pixel,
                                format,
                                return_mask,
                            );
                            assert_eq!(
                                body, want,
                                "bbox {bits} {method} {return_mask} {count} {nodata:?}"
                            );
                            let body = render_mosaic_scenes_pixel_selection(
                                &tiler,
                                &scenes,
                                MosaicTileSpec {
                                    tile,
                                    tile_size: 1,
                                    style: style.clone(),
                                    resample: ResampleMode::Average,
                                    format,
                                    unscale: false,
                                },
                                &MosaicTileRenderOpts {
                                    common_nodata: None,
                                    headers: None,
                                    output_dtype: None,
                                    pixel_selection: method,
                                    nodata,
                                    buffer: 0.,
                                    unscale: false,
                                    return_mask,
                                    bidx_empty: false,
                                    has_expr: false,
                                    has_algorithm: false,
                                    look,
                                    quality_expr: None,
                                },
                                &mut Vec::new(),
                            )
                            .await
                            .unwrap();
                            assert_eq!(
                                body,
                                encode_rgba_output(1, 1, &pixel, format, return_mask),
                                "tile {bits} {method} {return_mask} {count} {nodata:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn first_coverage_probe_sees_partial_holes_even_with_positive_mask() {
    for (first, missing) in [(f32::NAN, true), (1.0, false)] {
        let values = [first, 2.0];
        let raw32: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        let raw64: Vec<_> = values
            .into_iter()
            .flat_map(|v| f64::from(v).to_le_bytes())
            .collect();
        let npy =
            cogzilla_kernel::encode_npy_typed(&values, 2, 1, 1, SampleType::Float32, None, true);
        let npy64 = cogzilla_kernel::encode_npy_typed_f64(
            &values.map(f64::from),
            2,
            1,
            1,
            SampleType::Float64,
            None,
            true,
        );
        for (format, bytes) in [
            (OutputFormat::RawF32, raw32.as_slice()),
            (OutputFormat::RawF64, &raw64),
            (OutputFormat::Npy, &npy),
            (OutputFormat::NpyF64, &npy64),
        ] {
            assert_eq!(
                masked_output_has_unfilled_pixels(format, bytes, 1),
                missing,
                "{format:?}"
            );
        }
    }
}
