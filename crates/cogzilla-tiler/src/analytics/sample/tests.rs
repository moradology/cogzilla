use super::*;
use cogzilla_io::MemoryByteStore;
fn make_const_cog(vals_per_band: &[f32], w: u32, h: u32) -> Vec<u8> {
    cogzilla_tiff::fixture::GeoTiffBuilder::new(w, h)
        .bounds([-10.0, 40.0, -9.0, 41.0])
        .build_f32_const(vals_per_band)
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn sample_cog_matrix_single_and_multi_cog_with_bidx_expr_and_nodata() {
    let store = MemoryByteStore::new();
    store.insert(
        "mem://multi.tif",
        make_const_cog(&[10.0, 30.0, 50.0], 16, 16),
    );
    store.insert("mem://a.tif", make_const_cog(&[0.8], 16, 16));
    store.insert("mem://b.tif", make_const_cog(&[0.2], 16, 16));
    let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let multi = tiler.open_cog("mem://multi.tif").await.unwrap();
    let pts = [(-9.5, 40.5), (0.0, 0.0)]; // second point is out-of-bounds

    // Single COG with bidx selection
    let mat_bidx = sample_cog_matrix(
        &tiler,
        vec![multi.clone()],
        &pts,
        &[3, 1],
        None,
        ResampleMode::Nearest,
        false,
        None,
        64,
        &OrthoOptions::default(),
        None,
    )
    .await
    .unwrap();
    assert_eq!(mat_bidx.in_bounds_points, 1);
    assert!((mat_bidx.rows[0][0] - 50.0).abs() < 1e-4);
    assert!((mat_bidx.rows[0][1] - 10.0).abs() < 1e-4);
    assert!(mat_bidx.rows[1][0].is_nan());

    // Single COG with expression + nodata override (10.0 treated as nodata -> NaN)
    let mat_nd = sample_cog_matrix(
        &tiler,
        vec![multi],
        &[(-9.5, 40.5)],
        &[],
        Some("b1+b2"),
        ResampleMode::Nearest,
        false,
        Some(10.0),
        64,
        &OrthoOptions::default(),
        None,
    )
    .await
    .unwrap();
    assert!(mat_nd.rows[0][0].is_nan());

    // Multi-COG stacking with NDVI spectral preset
    let a = tiler.open_cog("mem://a.tif").await.unwrap();
    let b = tiler.open_cog("mem://b.tif").await.unwrap();
    let mat_ndvi = sample_cog_matrix(
        &tiler,
        vec![a, b],
        &[(-9.5, 40.5)],
        &[],
        Some("ndvi"),
        ResampleMode::Nearest,
        false,
        None,
        64,
        &OrthoOptions::default(),
        None,
    )
    .await
    .unwrap();
    assert!((mat_ndvi.rows[0][0] - 0.6).abs() < 1e-4);
}

#[cfg(feature = "stac")]
#[tokio::test]
async fn sample_stac_matrix_stacks_assets_own_expr_and_validates_asset_as_band() {
    let store = MemoryByteStore::new();
    store.insert("mem://nir.tif", make_const_cog(&[0.8], 16, 16));
    store.insert("mem://red.tif", make_const_cog(&[0.2], 16, 16));
    store.insert("mem://rgb.tif", make_const_cog(&[1.0, 2.0], 16, 16));
    let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let nir = tiler.open_cog("mem://nir.tif").await.unwrap();
    let red = tiler.open_cog("mem://red.tif").await.unwrap();
    let rgb = tiler.open_cog("mem://rgb.tif").await.unwrap();

    // Named STAC expression across two single-band assets
    let mat = sample_stac_matrix(
        &tiler,
        StacSampleOpts {
            stac_prefix: "stac",
            entry_opts: vec![(None, None), (None, None)],
            expr_raw: Some("(nir-red)/(nir+red)"),
            bidx: &[],
            asset_as_band: true,
            unscale: false,
            nodata: None,
            max_batch_blocks: 64,
            ortho: OrthoOptions::default(),
        },
        vec!["nir".into(), "red".into()],
        vec![nir.clone(), red.clone()],
        None,
        &[(-9.5, 40.5)],
        ResampleMode::Nearest,
        None,
    )
    .await
    .unwrap();
    assert!((mat.rows[0][0] - 0.6).abs() < 1e-4);

    // asset_as_band rejects multi-band asset
    let err = sample_stac_matrix(
        &tiler,
        StacSampleOpts {
            stac_prefix: "stac",
            entry_opts: vec![(None, None)],
            expr_raw: None,
            bidx: &[],
            asset_as_band: true,
            unscale: false,
            nodata: None,
            max_batch_blocks: 64,
            ortho: OrthoOptions::default(),
        },
        vec!["rgb".into()],
        vec![rgb],
        None,
        &[(-9.5, 40.5)],
        ResampleMode::Nearest,
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains("asset_as_band")));

    // Named expression + per-asset own expr is rejected
    let err_named = sample_stac_matrix(
        &tiler,
        StacSampleOpts {
            stac_prefix: "stac",
            entry_opts: vec![(Some("b1*2".into()), None), (None, None)],
            expr_raw: Some("nir-red"),
            bidx: &[],
            asset_as_band: false,
            unscale: false,
            nodata: None,
            max_batch_blocks: 64,
            ortho: OrthoOptions::default(),
        },
        vec!["nir".into(), "red".into()],
        vec![nir, red],
        None,
        &[(-9.5, 40.5)],
        ResampleMode::Nearest,
        None,
    )
    .await
    .unwrap_err();
    assert!(matches!(err_named, TilerError::BadRequest(_)));
}

#[cfg(feature = "mosaic")]
fn sample_opts(pixel_selection: Selection) -> MosaicSampleOpts<'static> {
    MosaicSampleOpts {
        assets: &[],
        bidx: &[],
        expr_raw: None,
        pixel_selection,
        quality_expr: None,
        coord_crs_3857: false,
        unscale: false,
        nodata: None,
        max_batch_blocks: 64,
        ortho: OrthoOptions::default(),
    }
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn sample_mosaic_matrix_handles_empty_catalog_and_multi_scene_folding() {
    struct VecCatalog(Vec<String>);
    impl SceneCatalog for VecCatalog {
        fn query_bbox_3857(
            &self,
            _min_x: f64,
            _min_y: f64,
            _max_x: f64,
            _max_y: f64,
        ) -> Vec<String> {
            self.0.clone()
        }
        fn len(&self) -> usize {
            self.0.len()
        }
    }

    let make_query = |bbox_3857: [f64; 4]| CatalogQuery {
        bbox_3857,
        wgs84_bbox: None,
        grid: None,
        assets: Vec::new(),
        datetime: None,
        collections: Vec::new(),
        filter: None,
        filter_lang: None,
        scan_limit: Some(16),
        sort_by_datetime: None,
        allow_coverage_pruning: false,
    };

    let store = MemoryByteStore::new();
    store.insert("mem://s1.tif", make_const_cog(&[10.0], 16, 16));
    store.insert("mem://s2.tif", make_const_cog(&[30.0], 16, 16));
    let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));

    let sample = async |catalog: &VecCatalog, selection| {
        sample_mosaic_matrix(
            &tiler,
            sample_opts(selection),
            catalog,
            make_query,
            |c, _| c.clone(),
            &[(-9.5, 40.5)],
            None,
            ResampleMode::Nearest,
            None,
        )
        .await
    };

    // Empty catalog: Count returns 0.0
    let empty_cat = VecCatalog(vec![]);
    let count_empty = sample(&empty_cat, Selection::Count).await.unwrap();
    assert_eq!(count_empty.rows, vec![vec![0.0]]);

    // Two overlapping scenes with Mean selection -> (10 + 30) / 2 = 20
    let cat = VecCatalog(vec!["mem://s1.tif".into(), "mem://s2.tif".into()]);
    let mean = sample(&cat, Selection::Mean).await.unwrap();
    assert!((mean.rows[0][0] - 20.0).abs() < 1e-4);

    // LastBandLow requires >= 2 bands
    let err = sample(&cat, Selection::LastBandLow).await.unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains("at least 2 bands")));
}

#[cfg(feature = "mosaic")]
#[tokio::test]
async fn sample_mosaic_matrix_aborts_on_cancelled_asset_instead_of_partial_success() {
    use bytes::Bytes;
    use cogzilla_io::{ByteStore, IoError, RangeResponse};

    #[derive(Clone)]
    struct CancelOneStore(MemoryByteStore);
    impl ByteStore for CancelOneStore {
        async fn get_range(
            &self,
            uri: &str,
            offset: u64,
            len: u64,
        ) -> Result<RangeResponse, IoError> {
            if uri.contains("cancelled") {
                return Err(IoError::Work(cogzilla_rt::WorkError::Cancelled));
            }
            self.0.get_range(uri, offset, len).await
        }
        async fn get_suffix(&self, uri: &str, n: u64) -> Result<Option<RangeResponse>, IoError> {
            if uri.contains("cancelled") {
                return Err(IoError::Work(cogzilla_rt::WorkError::Cancelled));
            }
            self.0.get_suffix(uri, n).await
        }
        async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
            self.0.get_size(uri).await
        }
        async fn get_bytes_capped(&self, uri: &str, max: usize) -> Result<Bytes, IoError> {
            self.0.get_bytes_capped(uri, max).await
        }
    }
    impl CogBlockStore for CancelOneStore {}

    struct VecCatalog(Vec<String>);
    impl SceneCatalog for VecCatalog {
        fn query_bbox_3857(&self, _: f64, _: f64, _: f64, _: f64) -> Vec<String> {
            self.0.clone()
        }
        fn len(&self) -> usize {
            self.0.len()
        }
    }

    let inner = MemoryByteStore::new();
    inner.insert("mem://ok.tif", make_const_cog(&[10.0], 16, 16));
    inner.insert("mem://cancelled.tif", make_const_cog(&[30.0], 16, 16));
    let tiler = Arc::new(TilerContext::new(CancelOneStore(inner), 4 * 1024 * 1024));
    let cat = VecCatalog(vec!["mem://ok.tif".into(), "mem://cancelled.tif".into()]);

    let err = sample_mosaic_matrix(
        &tiler,
        sample_opts(Selection::Mean),
        &cat,
        |bbox_3857| CatalogQuery {
            bbox_3857,
            wgs84_bbox: None,
            grid: None,
            assets: Vec::new(),
            datetime: None,
            collections: Vec::new(),
            filter: None,
            filter_lang: None,
            scan_limit: Some(16),
            sort_by_datetime: None,
            allow_coverage_pruning: false,
        },
        |c, _| c.clone(),
        &[(-9.5, 40.5)],
        None,
        ResampleMode::Nearest,
        None,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, TilerError::Work(cogzilla_rt::WorkError::Cancelled)),
        "{err:?}"
    );
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn planar_expressions_read_only_the_bands_they_name() {
    let store = MemoryByteStore::new();
    // West half opaque, east half transparent.
    let planes = [10u8, 20, 30, 255, 50, 60].map(|v| {
        (0..64)
            .map(|i| if v == 255 && i % 8 >= 4 { 0 } else { v })
            .collect::<Vec<u8>>()
    });
    store.insert(
        "mem://planar.tif",
        cogzilla_tiff::fixture::RawTiffBuilder::new(8, 8)
            .bands(6)
            .photometric(2)
            .planar(2)
            .extra_tag(338, 3, 3, vec![2, 0, 0, 0, 0, 0])
            .geo_4326_bbox([-10.0, -10.0, 10.0, 10.0])
            .tiles_bytes(planes.to_vec())
            .build(),
    );
    let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let cog = tiler.open_cog("mem://planar.tif").await.unwrap();
    let pts = [(-5.0, 5.0), (5.0, 5.0)];
    let ortho = OrthoOptions::default();
    let sample = |expr: &'static str, max_blocks| {
        let near = ResampleMode::Nearest;
        let cogs = vec![cog.clone()];
        sample_cog_matrix(
            &tiler,
            cogs,
            &pts,
            &[],
            Some(expr),
            near,
            false,
            None,
            max_blocks,
            &ortho,
            None,
        )
    };
    for (expr, blocks, west, east) in [
        ("b1+b2", 2, 30.0, f64::NAN),
        // Alpha hides the colour bands only.
        ("b6-b5", 2, 10.0, 10.0),
        ("b4", 1, 255.0, 0.0),
        ("ndvi", 2, -1.0 / 3.0, f64::NAN),
    ] {
        let mat = sample(expr, blocks).await.unwrap();
        assert_eq!(mat.blocks_fetched, blocks, "{expr}");
        assert!(
            (mat.rows[0][0] - west).abs() < 1e-9,
            "{expr}: {:?}",
            mat.rows
        );
        let got = mat.rows[1][0];
        assert!(
            got == east || got.is_nan() && east.is_nan(),
            "{expr}: {got}"
        );
    }
    assert!(sample("b1+b2", 1).await.is_err());
    // A bad band number is refused before any block is read.
    let err = sample("b7", 1).await.unwrap_err().to_string();
    assert!(!err.contains("blocks"), "{err}");

    #[cfg(feature = "stac")]
    for (expr, entry, blocks) in [
        (Some("data_b1+data_b2"), (None, None), 2),
        (None, (Some("b6-b5".to_string()), None), 2),
    ] {
        let rewritten =
            expr.map(|e| crate::stac::item::rewrite_stac_expr(e, &["data".into()]).unwrap());
        let mat = sample_stac_matrix(
            &tiler,
            StacSampleOpts {
                stac_prefix: "stac",
                entry_opts: vec![entry],
                expr_raw: expr,
                bidx: &[],
                asset_as_band: false,
                unscale: false,
                nodata: None,
                max_batch_blocks: blocks,
                ortho: OrthoOptions::default(),
            },
            vec!["data".into()],
            vec![cog.clone()],
            rewritten,
            &pts,
            ResampleMode::Nearest,
            None,
        )
        .await
        .unwrap();
        assert_eq!(mat.blocks_fetched, blocks);
        assert_eq!(mat.rows[0], [if expr.is_some() { 30.0 } else { 10.0 }]);
        assert_eq!(mat.rows[1][0].is_nan(), expr.is_some());
    }
}
