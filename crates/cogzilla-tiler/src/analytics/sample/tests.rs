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

    // Empty catalog: Count returns 0.0
    let empty_cat = VecCatalog(vec![]);
    let count_empty = sample_mosaic_matrix(
        &tiler,
        MosaicSampleOpts {
            assets: &[],
            bidx: &[],
            expr_raw: None,
            pixel_selection: Selection::Count,
            quality_expr: None,
            coord_crs_3857: false,
            unscale: false,
            nodata: None,
            max_batch_blocks: 64,
            ortho: OrthoOptions::default(),
        },
        &empty_cat,
        make_query,
        |c, _| c.clone(),
        &[(-9.5, 40.5)],
        None,
        ResampleMode::Nearest,
        None,
    )
    .await
    .unwrap();
    assert_eq!(count_empty.rows, vec![vec![0.0]]);

    // Two overlapping scenes with Mean selection -> (10 + 30) / 2 = 20
    let cat = VecCatalog(vec!["mem://s1.tif".into(), "mem://s2.tif".into()]);
    let mean = sample_mosaic_matrix(
        &tiler,
        MosaicSampleOpts {
            assets: &[],
            bidx: &[],
            expr_raw: None,
            pixel_selection: Selection::Mean,
            quality_expr: None,
            coord_crs_3857: false,
            unscale: false,
            nodata: None,
            max_batch_blocks: 64,
            ortho: OrthoOptions::default(),
        },
        &cat,
        make_query,
        |c, _| c.clone(),
        &[(-9.5, 40.5)],
        None,
        ResampleMode::Nearest,
        None,
    )
    .await
    .unwrap();
    assert!((mean.rows[0][0] - 20.0).abs() < 1e-4);

    // LastBandLow requires >= 2 bands
    let err = sample_mosaic_matrix(
        &tiler,
        MosaicSampleOpts {
            assets: &[],
            bidx: &[],
            expr_raw: None,
            pixel_selection: Selection::LastBandLow,
            quality_expr: None,
            coord_crs_3857: false,
            unscale: false,
            nodata: None,
            max_batch_blocks: 64,
            ortho: OrthoOptions::default(),
        },
        &cat,
        make_query,
        |c, _| c.clone(),
        &[(-9.5, 40.5)],
        None,
        ResampleMode::Nearest,
        None,
    )
    .await
    .unwrap_err();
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
        MosaicSampleOpts {
            assets: &[],
            bidx: &[],
            expr_raw: None,
            pixel_selection: Selection::Mean,
            quality_expr: None,
            coord_crs_3857: false,
            unscale: false,
            nodata: None,
            max_batch_blocks: 64,
            ortho: OrthoOptions::default(),
        },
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
