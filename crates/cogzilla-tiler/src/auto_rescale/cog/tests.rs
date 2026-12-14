use super::super::*;
use super::{CoarseBlockSample, ExprProgram, OpenedCog, SpectralExpr};

#[test]
fn quantile_from_sorted_matches_linear_interpolation() {
    let vals = [0.0, 10.0, 20.0, 30.0, 40.0];
    assert!((quantile_from_sorted(&vals, 0.0) - 0.0).abs() < 1e-12);
    assert!((quantile_from_sorted(&vals, 25.0) - 10.0).abs() < 1e-12);
    assert!((quantile_from_sorted(&vals, 50.0) - 20.0).abs() < 1e-12);
    assert!((quantile_from_sorted(&vals, 100.0) - 40.0).abs() < 1e-12);
    assert!((quantile_from_sorted(&vals, 12.5) - 5.0).abs() < 1e-12);
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn sketches_respect_tile_edges_expression_order_and_late_blocks() {
    use crate::block_store::CogBlockStore;
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
    let store = cogzilla_io::MemoryByteStore::new();
    let tiled = |w, h, size| {
        GeoTiffBuilder::new(w, h).options(GeoTiffWriteOptions {
            tile_size: Some(size),
            ..Default::default()
        })
    };
    store.insert(
        "mem://edges",
        tiled(2, 16, 16).build_f32_fn(3, |band, x, _| {
            let v = (x + 1) as f32;
            [v, 11.0 * v, 10.0 * v][band]
        }),
    );
    store.insert(
        "mem://six",
        tiled(768, 128, 128).build_f32_fn(1, |_, x, _| if x < 512 { 0.0 } else { 100.0 }),
    );
    let ctx = crate::cog::TilerContext::new(store, 4 << 20);
    let band = |stack_band_1based| AutoChannel::Band {
        stack_band_1based,
        fallback: (0.0, 1.0),
        cache_tag: String::new(),
    };
    let expr = |s: &str| AutoChannel::Expr {
        raw: s.into(),
        prog: ExprProgram::compile(s).unwrap(),
        fallback: (0.0, 1.0),
    };
    for (uri, channels, bands) in [
        ("mem://edges", vec![band(3), expr("b2-b1")], vec![1, 2, 3]),
        ("mem://six", vec![band(1), expr("b1")], vec![1]),
    ] {
        let cog = ctx.open_cog(uri).await.unwrap();
        let sample = ctx
            .store
            .sample_coarse_blocks(
                &ctx.block_cache,
                &ctx.raw_block_cache,
                &cog,
                &bands,
                16,
                true,
            )
            .await
            .unwrap();
        for ch in channels {
            let mut vals = sample_channel_from_preloaded(
                &ch,
                std::slice::from_ref(&cog),
                None,
                std::slice::from_ref(&sample),
                false,
            )
            .unwrap();
            vals.sort_by(f64::total_cmp);
            if uri == "mem://six" {
                assert!(vals.len() <= MAX_SKETCH_SAMPLES);
                assert_eq!(quantile_from_sorted(&vals, 98.0), 100.0);
            } else {
                assert_eq!(vals.len(), 32);
                assert_eq!(
                    range_from_sketch(&vals, 0.0, 100.0, ch.fallback()),
                    (10.0, 20.0)
                );
                assert_eq!(quantile_from_sorted(&vals, 50.0), 15.0);
            }
        }
    }
}

#[test]
fn quantile_empty_sketch_uses_fallback() {
    let (lo, hi) = range_from_sketch(&[], 2.0, 98.0, (0.0, 65535.0));
    assert_eq!((lo, hi), (0.0, 65535.0));
}

fn synthetic_cog(id: u64, samples_per_pixel: u16) -> Arc<OpenedCog> {
    use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
    use cogzilla_tiff::{Affine2D, GeoKeys};

    let ifd = IfdMetaBuilder::new(16, 16)
        .bands(samples_per_pixel)
        .photometric(1)
        .pixel_to_crs(Affine2D::from_gdal([0.0, 1.0, 0.0, 16.0, 0.0, -1.0]))
        .offsets_and_counts(vec![256], vec![256])
        .build();
    let index = CogIndexBuilder::from_ifd(ifd)
        .geo_keys(GeoKeys::default())
        .build();
    Arc::new(OpenedCog::from_index(
        id,
        "mem://auto_rescale_test.tif",
        index,
    ))
}

fn synthetic_empty_ifd_cog(id: u64) -> Arc<OpenedCog> {
    use cogzilla_tiff::GeoKeys;
    use cogzilla_tiff::fixture::CogIndexBuilder;

    let mut index = CogIndexBuilder::from_ifds(Vec::new())
        .geo_keys(GeoKeys::default())
        .georeferenced(false)
        .scales_offsets(Vec::new(), Vec::new())
        .build();
    index.ifd_offsets.clear();
    Arc::new(OpenedCog::from_index(id, "mem://empty_ifd_test.tif", index))
}

fn empty_preloaded(ifd_idx: usize) -> CoarseBlockSample {
    CoarseBlockSample {
        ifd_idx,
        tile_coords: Vec::new(),
        planar: false,
        planes: Vec::new(),
        tiles: Vec::new(),
    }
}

#[test]
fn auto_channel_cache_key_separates_none_and_some_zero_nodata() {
    let ch = AutoChannel::Band {
        stack_band_1based: 1,
        fallback: (0.0, 255.0),
        cache_tag: "b1".into(),
    };
    let k_none = ch.cache_key("sig", false, None);
    let k_zero = ch.cache_key("sig", false, Some(0.0));
    assert_ne!(k_none, k_zero);

    let sp = AutoChannel::Spectral2 {
        expr: SpectralExpr::NormalizedDiff,
        bands: [1, 2],
        fallback: (-1.0, 1.0),
    };
    assert_ne!(
        sp.cache_key("sig", true, None),
        sp.cache_key("sig", true, Some(0.0))
    );
}

#[test]
fn resolve_stack_slot_empty_cogs_returns_err() {
    let err = resolve_stack_slot(1, &[], None).expect_err("empty cogs must return Err");
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[cfg(feature = "expr-vm")]
#[test]
fn sample_channel_from_preloaded_empty_cogs_and_oob_preloaded_return_err() {
    let band_ch = AutoChannel::Band {
        stack_band_1based: 1,
        fallback: (0.0, 255.0),
        cache_tag: "b1".into(),
    };
    // Empty cogs
    assert!(matches!(
        sample_channel_from_preloaded(&band_ch, &[], None, &[], false),
        Err(TilerError::BadRequest(_))
    ));

    // 1 COG, empty preloaded
    let c1 = synthetic_cog(1, 1);
    assert!(matches!(
        sample_channel_from_preloaded(&band_ch, &[Arc::clone(&c1)], None, &[], false),
        Err(TilerError::BadRequest(_))
    ));

    // 2 COGs, slot 1 out of bounds in preloaded (len 1)
    let c2 = synthetic_cog(2, 1);
    let band2_ch = AutoChannel::Band {
        stack_band_1based: 2,
        fallback: (0.0, 255.0),
        cache_tag: "b2".into(),
    };
    assert!(matches!(
        sample_channel_from_preloaded(
            &band2_ch,
            &[Arc::clone(&c1), Arc::clone(&c2)],
            None,
            &[empty_preloaded(0)],
            false,
        ),
        Err(TilerError::BadRequest(_))
    ));

    // Multi-band spectral channel with OOB preloaded
    let sp_ch = AutoChannel::Spectral2 {
        expr: SpectralExpr::NormalizedDiff,
        bands: [1, 2],
        fallback: (-1.0, 1.0),
    };
    assert!(matches!(
        sample_channel_from_preloaded(
            &sp_ch,
            &[Arc::clone(&c1), Arc::clone(&c2)],
            None,
            &[empty_preloaded(0)],
            false,
        ),
        Err(TilerError::BadRequest(_))
    ));

    // Constant expression (empty used_bands) with empty cogs and with empty preloaded
    let const_prog = ExprProgram::compile("42").unwrap();
    let const_ch = AutoChannel::Expr {
        raw: "42".into(),
        prog: const_prog,
        fallback: (0.0, 100.0),
    };
    assert!(matches!(
        sample_channel_from_preloaded(&const_ch, &[], None, &[], false),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        sample_channel_from_preloaded(&const_ch, &[Arc::clone(&c1)], None, &[], false),
        Err(TilerError::BadRequest(_))
    ));
}

#[cfg(feature = "expr-vm")]
#[test]
fn empty_ifd_cog_and_oob_sample_ifd_idx_return_err() {
    let c1 = synthetic_cog(1, 2);
    let empty = synthetic_empty_ifd_cog(2);

    // Empty-IFD COG in resolve_stack_slot (single-COG and multi-COG branches)
    assert!(matches!(
        resolve_stack_slot(1, &[Arc::clone(&empty)], None),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        resolve_stack_slot(2, &[Arc::clone(&c1), Arc::clone(&empty)], None),
        Err(TilerError::BadRequest(_))
    ));

    // Out-of-bounds sample.ifd_idx (1 on a 1-IFD COG) across Band, Spectral2, and constant Expr
    let band_ch = AutoChannel::Band {
        stack_band_1based: 1,
        fallback: (0.0, 255.0),
        cache_tag: "b1".into(),
    };
    assert!(matches!(
        sample_channel_from_preloaded(
            &band_ch,
            &[Arc::clone(&c1)],
            None,
            &[empty_preloaded(1)],
            false,
        ),
        Err(TilerError::BadRequest(_))
    ));

    let sp_ch = AutoChannel::Spectral2 {
        expr: SpectralExpr::NormalizedDiff,
        bands: [1, 2],
        fallback: (-1.0, 1.0),
    };
    assert!(matches!(
        sample_channel_from_preloaded(
            &sp_ch,
            &[Arc::clone(&c1)],
            None,
            &[empty_preloaded(1)],
            false,
        ),
        Err(TilerError::BadRequest(_))
    ));

    let const_prog = ExprProgram::compile("42").unwrap();
    let const_ch = AutoChannel::Expr {
        raw: "42".into(),
        prog: const_prog,
        fallback: (0.0, 100.0),
    };
    assert!(matches!(
        sample_channel_from_preloaded(
            &const_ch,
            &[Arc::clone(&c1)],
            None,
            &[empty_preloaded(1)],
            false,
        ),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn auto_channel_band_cache_key_discriminates_stack_band_even_with_same_tag() {
    let b1 = AutoChannel::Band {
        stack_band_1based: 1,
        fallback: (0.0, 255.0),
        cache_tag: String::new(),
    };
    let b2 = AutoChannel::Band {
        stack_band_1based: 2,
        fallback: (0.0, 255.0),
        cache_tag: String::new(),
    };
    assert_ne!(
        b1.cache_key("sig", false, None),
        b2.cache_key("sig", false, None)
    );
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn singleflight_16_way_coalesces_to_one_sample_call() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let cache = Arc::new(AutoRescaleCache::new());
    let calls = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();
    for _ in 0..16 {
        let c = Arc::clone(&cache);
        let n = Arc::clone(&calls);
        handles.push(tokio::spawn(async move {
            c.get_or_sample("k1".into(), || async move {
                n.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                Ok(vec![100.0, 0.0, 50.0, f64::NAN])
            })
            .await
            .unwrap()
        }));
    }
    for h in handles {
        let sk = h.await.unwrap();
        assert_eq!(&*sk, &[0.0, 50.0, 100.0]);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn expression_pairs_gcps_by_world_position_in_both_directions() {
    use crate::block_store::CogBlockStore;
    use cogzilla_tiff::fixture::RawTiffBuilder;

    let store = cogzilla_io::MemoryByteStore::new();
    let pixels: Vec<_> = (0..91).map(|i| i as f32).collect();
    for (uri, warp) in [("mem://affine", 0.), ("mem://poly", 1.)] {
        let controls: Vec<_> = [0.5_f64, 3.5, 6.5]
            .into_iter()
            .flat_map(|r| {
                [2.5, 6.5, 10.5]
                    .map(move |c| [c, r, 0., c + warp * ((r - 3.5).powi(2) - 6.) / 3., r, 0.])
            })
            .collect();
        store.insert(
            uri,
            RawTiffBuilder::new(13, 7)
                .gcps_4326(&controls)
                .pixels_f32(&pixels)
                .build(),
        );
    }
    let ctx = crate::cog::TilerContext::new(store, 1 << 20);
    let expr = "100*b1+b2";
    let channel = AutoChannel::Expr {
        raw: expr.into(),
        prog: ExprProgram::compile(expr).unwrap(),
        fallback: (0., 1.),
    };
    for (first, second, expected) in [
        ("mem://affine", "mem://poly", 4345.),
        ("mem://poly", "mem://affine", 4543.),
    ] {
        let cogs = [
            ctx.open_cog(first).await.unwrap(),
            ctx.open_cog(second).await.unwrap(),
        ];
        let mut samples = Vec::new();
        for cog in &cogs {
            samples.push(
                ctx.store
                    .sample_coarse_blocks(
                        &ctx.block_cache,
                        &ctx.raw_block_cache,
                        cog,
                        &[1],
                        1,
                        true,
                    )
                    .await
                    .unwrap(),
            );
        }
        let values = sample_channel_from_preloaded(&channel, &cogs, None, &samples, false).unwrap();
        // World (4.5, 3.5) selects row 3, column 4 on the affine and column 6 on the GCP grid.
        assert!(values.contains(&expected));
    }
}
