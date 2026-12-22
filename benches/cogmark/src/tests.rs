use super::*;
use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_proj::tile_bounds_3857;
use cogzilla_raster::{Affine2D, SampleType};
use cogzilla_tiff::{
    ByteOrder, CogIndex, Compression, GeoKeys, Georef, IfdMeta, PlanarConfig, Predictor,
};
use cogzilla_tiler::TilerContext;

#[test]
fn only_filter_matches_expected_sections() {
    let all = Args::try_parse_from(["cogmark"]).unwrap();
    assert!(all.should_run("BM-01"));
    assert!(all.should_run("BM-13"));
    assert!(all.should_run("BM-14"));

    let single = Args::try_parse_from(["cogmark", "--only", "BM-13"]).unwrap();
    assert!(!single.should_run("BM-01"));
    assert!(single.should_run("BM-13"));
    assert!(!single.should_run("BM-14"));

    let multi = Args::try_parse_from(["cogmark", "--only", "bm-13,BM-14-CogReaderRender"]).unwrap();
    assert!(!multi.should_run("BM-07"));
    assert!(multi.should_run("BM-13"));
    assert!(multi.should_run("BM-14"));
    assert!(!multi.should_run("BM-1"));
}

#[tokio::test]
async fn reader_route_passthrough_is_byte_identical_and_non_generic() {
    let tile = TileCoord::new(12, 655, 1583);
    let payload = b"\xFF\xD8\xFF\xE0\x00\x10JFIF_COGMARK_PASSTHROUGH\xFF\xD9";
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
    let tile_px = 256u32;
    let res_x = (max_x - min_x) / f64::from(tile_px);
    let res_y = (max_y - min_y) / f64::from(tile_px);
    let pixel_to_crs = Affine2D {
        a: res_x,
        b: 0.0,
        c: min_x,
        d: 0.0,
        e: -res_y,
        f: max_y,
    };
    let crs_to_pixel = pixel_to_crs.invert().unwrap();
    let ifd = IfdMeta {
        width: tile_px,
        height: tile_px,
        tile_width: tile_px,
        tile_height: tile_px,
        tiles_across: 1,
        tiles_down: 1,
        samples_per_pixel: 3,
        sample_type: SampleType::Uint8,
        compression: Compression::Jpeg,
        predictor: Predictor::None,
        planar_config: PlanarConfig::Chunky,
        photometric: 6,
        is_stripped: false,
        layout: cogzilla_tiff::BlockLayout {
            tile_width: tile_px,
            tile_height: tile_px,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 3,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Jpeg,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 6,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: Default::default(),
        },
        extra_samples: Vec::new(),
        pixel_to_crs,
        crs_to_pixel,
        gcp_poly: None,
        tile_offsets: vec![0].into_boxed_slice(),
        tile_byte_counts: vec![payload.len() as u32].into_boxed_slice(),
        jpeg_tables: None,
        mask_ifd: None,
    };
    let index = CogIndex {
        byte_order: ByteOrder::Little,
        is_bigtiff: false,
        georef: Georef::Affine,
        rpc: None,
        main_ifd_offset: 8,
        known_incompatible_edition: false,
        ifd_offsets: vec![8],
        geo_keys: {
            let mut gk = GeoKeys::default();
            gk.model_type = Some(1);
            gk.projected_cs_type = Some(3857);
            gk
        },
        nodata: None,
        nodata_f64: None,
        nodata_i64: None,
        nodata_u64: None,
        nodata_raw: None,
        scales: vec![1.0; 3],
        offsets: vec![0.0; 3],
        scales_f64: vec![1.0; 3],
        offsets_f64: vec![0.0; 3],
        band_metadata: vec![Vec::new(); 3],
        band_color_interp: vec![None; 3],
        band_descriptions: vec![String::new(); 3],
        color_map: None,
        ifds: vec![ifd].into(),
    };
    let store = MemoryByteStore::new();
    store.insert("mem://cogmark_pass.tif", payload.to_vec());
    let cog = Arc::new(OpenedCog::from_index(
        12345,
        "mem://cogmark_pass.tif",
        index,
    ));
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::from_opened(Arc::clone(&ctx), Arc::clone(&cog));

    let req = BenchTile::new(
        tile,
        256,
        RenderStyle::Rgb {
            require_all_valid: false,
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        },
        ResampleMode::Bilinear,
        OutputFormat::Jpeg { quality: 85 },
    );
    let out = reader.render(&req.geobox(), &req.plan).await.unwrap();
    assert_eq!(out.path, RenderPath::Passthrough);
    assert_eq!(out.bytes.as_ref(), payload);
}

#[test]
fn selection_intersects_repeated_groups_ids_counters_and_budget() {
    let args = Args::try_parse_from([
        "cogmark",
        "--group",
        "cache",
        "--group",
        "zarr",
        "--deterministic-only",
    ])
    .unwrap();
    assert!(args.should_run("BM-15") && args.should_run("BM-19"));
    assert!(!args.should_run("BM-14") && !args.should_run("BM-18"));
    let args = Args::try_parse_from(["cogmark", "--group", "all", "--only", "BM-17"]).unwrap();
    assert!(args.should_run("BM-17") && !args.should_run("BM-15"));
    let args = Args::try_parse_from(["cogmark", "--max-seconds", "0"]).unwrap();
    assert!(!args.should_run("BM-01") && !args.should_run("BM-21"));
}
