//! Tiler-level integration test suite for `cogzilla_tiler::pmtiles` (`Part of #1021`).
//!
//! Exercises `cogzilla-tiler`'s PMTiles v3 module over self-contained in-memory
//! [`MemoryByteStore`] archives (no external files or network):
//! - Header/compression/tile-type validation and pure tile-sizing helpers
//! - Raster PNG PMTiles: archive open, metadata & TileJSON fields, tile lookup (hit / hole /
//!   out-of-zoom), passthrough fetch, and raster tile decoding
//! - Vector MVT PMTiles: Gzip internal & tile compression, `vector_layers` metadata, passthrough
//!   decompression, and rejection of raster decoding on vector archives
//! - Terrain (Terrarium) PMTiles: elevation decoding, point elevation sampling (in-bounds,
//!   out-of-bounds, out-of-zoom), and `render_pmtiles_decoded`
//! - Leaf directories, archive/tile cache reuse, metrics telemetry, and `clear_pmtiles_cache`
//! - Invalid / truncated / malformed archive rejection

#![cfg(feature = "pmtiles")]

use cogzilla_pmtiles::{Compression, PMTILES_HEADER_LEN, PmTilesHeader, TileType};
use cogzilla_tiler::TilerError;
use cogzilla_tiler::pmtiles::{
    ensure_supported_archive_header, ext_matches_tile_type, pmtiles_needs_dem_halo,
    resolve_pmtiles_tile_size, tile_type_image_hint,
};

fn base_valid_header() -> PmTilesHeader {
    PmTilesHeader {
        root_dir_offset: PMTILES_HEADER_LEN as u64,
        root_dir_bytes: 1,
        json_metadata_offset: 0,
        json_metadata_bytes: 0,
        leaf_dirs_offset: 0,
        leaf_dirs_bytes: 0,
        tile_data_offset: (PMTILES_HEADER_LEN + 1) as u64,
        tile_data_bytes: 0,
        addressed_tiles_count: 0,
        tile_entries_count: 0,
        tile_contents_count: 0,
        clustered: true,
        internal_compression: Compression::None,
        tile_compression: Compression::None,
        tile_type: TileType::Png,
        min_zoom: 0,
        max_zoom: 2,
        min_lon_e7: -180_0000000,
        min_lat_e7: -85_0000000,
        max_lon_e7: 180_0000000,
        max_lat_e7: 85_0000000,
        center_zoom: 0,
        center_lon_e7: 0,
        center_lat_e7: 0,
    }
}

#[test]
fn pmtiles_header_and_tile_type_validation_helpers() {
    let valid = base_valid_header();
    ensure_supported_archive_header(&valid).expect("valid PNG/None header");

    let mut bad_type = valid.clone();
    bad_type.tile_type = TileType::Unknown;
    assert!(matches!(
        ensure_supported_archive_header(&bad_type),
        Err(TilerError::NotImplemented(_))
    ));

    let mut bad_internal_comp = valid.clone();
    bad_internal_comp.internal_compression = Compression::Other(99);
    assert!(matches!(
        ensure_supported_archive_header(&bad_internal_comp),
        Err(TilerError::NotImplemented(_))
    ));

    let mut bad_tile_comp = valid;
    bad_tile_comp.tile_compression = Compression::Unknown;
    assert!(matches!(
        ensure_supported_archive_header(&bad_tile_comp),
        Err(TilerError::NotImplemented(_))
    ));

    // Image format hint mapping
    assert!(tile_type_image_hint(TileType::Png).is_ok());
    assert!(tile_type_image_hint(TileType::Jpeg).is_ok());
    assert!(tile_type_image_hint(TileType::Webp).is_ok());
    assert!(matches!(
        tile_type_image_hint(TileType::Mvt),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        tile_type_image_hint(TileType::Avif),
        Err(TilerError::NotImplemented(_))
    ));

    // Extension matching & tile sizing
    assert!(ext_matches_tile_type("png", TileType::Png));
    assert!(ext_matches_tile_type("mvt", TileType::Mvt));
    assert!(ext_matches_tile_type("pbf", TileType::Mvt));
    assert!(!ext_matches_tile_type("png", TileType::Mvt));

    assert_eq!(
        resolve_pmtiles_tile_size(256, None, false, 256, 2048).unwrap(),
        256
    );
    assert_eq!(
        resolve_pmtiles_tile_size(256, Some(2), false, 256, 2048).unwrap(),
        512
    );
    assert_eq!(
        resolve_pmtiles_tile_size(256, None, true, 512, 2048).unwrap(),
        512
    );
    assert!(matches!(
        resolve_pmtiles_tile_size(256, None, true, 0, 2048),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        resolve_pmtiles_tile_size(256, None, true, 4096, 2048),
        Err(TilerError::BadRequest(_))
    ));

    assert!(pmtiles_needs_dem_halo(Some("hillshade")));
    assert!(!pmtiles_needs_dem_halo(Some("terrarium")));
    assert!(!pmtiles_needs_dem_halo(None));
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod io_tests {
    use std::sync::Arc;

    use cogzilla_codec::TerrainEncoding;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
    use cogzilla_pmtiles::{Compression, PMTILES_HEADER_LEN, PmTilesBuilder, TileType};
    use cogzilla_tiler::pmtiles::{
        PmTilesRenderParams, PmTilesState, clear_pmtiles_cache, fetch_and_decode_elevation,
        fetch_and_decode_raster, fetch_passthrough_tile, fetch_passthrough_tile_with_retry,
        lookup_tile_byte_range, open_pmtiles, pmtiles_stats_json, render_pmtiles_decoded,
        sample_pmtiles_point_elevation,
    };
    use cogzilla_tiler::{EngineStats, RenderStyle, TilerError, encode_rgba_output};
    use serde_json::json;

    use super::base_valid_header;

    const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

    /// Encode a solid-color RGBA PNG tile of size `dim x dim` using `cogzilla-tiler`'s encoder.
    fn make_solid_rgba_png(dim: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut pixels = Vec::with_capacity((dim * dim * 4) as usize);
        for _ in 0..(dim * dim) {
            pixels.extend_from_slice(&rgba);
        }
        encode_rgba_output(dim as usize, dim as usize, &pixels, OutputFormat::Png, true).to_vec()
    }

    /// Encode a constant-elevation Terrarium RGB PNG (`elev = R*256 + G + B/256 - 32768`).
    fn make_terrarium_png(dim: u32, elevation_m: f64) -> Vec<u8> {
        let v = elevation_m + 32_768.0;
        let r = (v / 256.0).floor().clamp(0.0, 255.0) as u8;
        let rem = v - f64::from(r) * 256.0;
        let g = rem.floor().clamp(0.0, 255.0) as u8;
        let b = ((rem - f64::from(g)) * 256.0).round().clamp(0.0, 255.0) as u8;
        make_solid_rgba_png(dim, [r, g, b, 255])
    }

    #[tokio::test]
    async fn pmtiles_raster_open_metadata_tilejson_fields_lookup_and_decode() {
        let png_z0 = make_solid_rgba_png(16, [40, 120, 200, 255]);
        let png_z1 = make_solid_rgba_png(16, [200, 80, 40, 255]);

        let mut builder = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(json!({
                "name": "sample-raster-pmtiles",
                "description": "In-memory raster PMTiles v3 fixture",
                "attribution": "Cogzilla Test Suite",
                "format": "png",
                "bounds": [-180.0, -85.0, 180.0, 85.0],
                "center": [0.0, 0.0, 1],
                "minzoom": 0,
                "maxzoom": 1
            }));
        builder.add_tile(0, 0, 0, png_z0.clone()).expect("add z0");
        builder.add_tile(1, 1, 0, png_z1.clone()).expect("add z1");
        let archive_bytes = builder.build().expect("build raster pmtiles");

        let store = MemoryByteStore::new();
        let uri = "mem://pmtiles/raster.pmtiles";
        store.insert(uri, archive_bytes);
        let state = PmTilesState::new();

        let opened = open_pmtiles(&store, &state, uri)
            .await
            .expect("open raster pmtiles");
        assert_eq!(opened.header.tile_type, TileType::Png);
        assert_eq!(opened.header.min_zoom, 0);
        assert_eq!(opened.header.max_zoom, 1);
        assert!(opened.header.tile_within_bounds(0, 0, 0));
        assert!(!opened.header.tile_within_bounds(5, 0, 0));

        // Metadata / TileJSON fields
        let meta = opened.metadata(&state).await.expect("read metadata");
        assert_eq!(meta.name.as_deref(), Some("sample-raster-pmtiles"));
        assert_eq!(
            meta.description.as_deref(),
            Some("In-memory raster PMTiles v3 fixture")
        );
        assert_eq!(meta.attribution.as_deref(), Some("Cogzilla Test Suite"));
        assert_eq!(meta.format.as_deref(), Some("png"));
        assert_eq!(meta.bounds, Some([-180.0, -85.0, 180.0, 85.0]));
        assert_eq!(meta.center, Some([0.0, 0.0, 1.0]));
        assert_eq!(meta.minzoom, Some(0));
        assert_eq!(meta.maxzoom, Some(1));

        // Assemble TileJSON 3.0.0 payload from OpenedPmTiles header + metadata
        let tilejson = json!({
            "tilejson": "3.0.0",
            "name": meta.name,
            "description": meta.description,
            "attribution": meta.attribution,
            "bounds": meta.bounds.unwrap_or_else(|| opened.header.wgs84_bounds()),
            "minzoom": meta.minzoom.unwrap_or(opened.header.min_zoom),
            "maxzoom": meta.maxzoom.unwrap_or(opened.header.max_zoom),
            "tiles": [format!("/pmtiles/tiles/{{z}}/{{x}}/{{y}}.{}", opened.header.tile_type.default_ext().unwrap_or("png"))],
        });
        assert_eq!(tilejson["tilejson"], "3.0.0");
        assert_eq!(tilejson["name"], "sample-raster-pmtiles");
        assert_eq!(tilejson["minzoom"], 0);
        assert_eq!(tilejson["maxzoom"], 1);

        // Tile lookup: hit, missing hole, and out-of-zoom
        let range_hit = lookup_tile_byte_range(&state, &opened, 0, 0, 0)
            .await
            .expect("lookup existing tile");
        assert!(range_hit.is_some());

        let range_hole = lookup_tile_byte_range(&state, &opened, 1, 0, 1)
            .await
            .expect("lookup missing tile");
        assert!(range_hole.is_none());

        let range_ooz = lookup_tile_byte_range(&state, &opened, 6, 0, 0)
            .await
            .expect("lookup out-of-zoom tile");
        assert!(range_ooz.is_none());

        // Passthrough fetch: existing tile vs missing tile -> NoContent
        let raw_z0 = fetch_passthrough_tile(&state, &opened, 0, 0, 0)
            .await
            .expect("passthrough z0");
        assert_eq!(raw_z0.as_ref(), png_z0.as_slice());

        let raw_z1 = fetch_passthrough_tile_with_retry(&store, &state, uri, &opened, 1, 1, 0)
            .await
            .expect("passthrough z1");
        assert_eq!(raw_z1.as_ref(), png_z1.as_slice());

        let hole_err = fetch_passthrough_tile(&state, &opened, 1, 0, 1)
            .await
            .unwrap_err();
        assert!(matches!(hole_err, TilerError::Empty));

        let ooz_err = fetch_passthrough_tile(&state, &opened, 6, 0, 0)
            .await
            .unwrap_err();
        assert!(matches!(ooz_err, TilerError::Empty));

        // Raster decode + decoded tile cache population
        let decoded = fetch_and_decode_raster(&state, &opened, 0, 0, 0, false)
            .await
            .expect("decode raster tile")
            .expect("tile present");
        assert!(decoded.bands.len() >= 3);
        assert_eq!((decoded.bands[0].width, decoded.bands[0].height), (16, 16));
        assert!((decoded.bands[0].data.get_f32(0) - 40.0).abs() < 1e-3);
        assert!((decoded.bands[1].data.get_f32(0) - 120.0).abs() < 1e-3);
        assert!((decoded.bands[2].data.get_f32(0) - 200.0).abs() < 1e-3);
        assert!(state.decoded_tile_cache_bytes() > 0);
    }

    #[tokio::test]
    async fn pmtiles_vector_mvt_gzip_passthrough_and_raster_decode_rejection() {
        let mvt_payload = b"\x1a\x05layer-mock-mvt-payload".to_vec();
        let mut builder = PmTilesBuilder::new(TileType::Mvt)
            .with_internal_compression(Compression::Gzip)
            .with_tile_compression(Compression::Gzip)
            .with_metadata(json!({
                "name": "vector-buildings",
                "format": "pbf",
                "vector_layers": [
                    { "id": "buildings", "fields": { "height": "Number" }, "minzoom": 0, "maxzoom": 2 }
                ]
            }));
        builder
            .add_tile(0, 0, 0, mvt_payload.clone())
            .expect("add mvt tile");
        let archive_bytes = builder.build().expect("build gzip mvt pmtiles");

        let store = MemoryByteStore::new();
        let uri = "mem://pmtiles/vector.pmtiles";
        store.insert(uri, archive_bytes);
        let state = PmTilesState::new();

        let opened = open_pmtiles(&store, &state, uri)
            .await
            .expect("open mvt pmtiles");
        assert_eq!(opened.header.tile_type, TileType::Mvt);
        assert_eq!(opened.header.internal_compression, Compression::Gzip);
        assert_eq!(opened.header.tile_compression, Compression::Gzip);

        let meta = opened.metadata(&state).await.expect("mvt metadata");
        assert_eq!(meta.name.as_deref(), Some("vector-buildings"));
        let layers = meta
            .vector_layers
            .as_ref()
            .and_then(|v| v.as_array())
            .expect("vector_layers array");
        assert_eq!(layers.len(), 1);
        assert_eq!(layers[0]["id"], "buildings");

        // Passthrough fetch transparently decompresses Gzip tile payload
        let got = fetch_passthrough_tile(&state, &opened, 0, 0, 0)
            .await
            .expect("fetch mvt tile");
        assert_eq!(got.as_ref(), mvt_payload.as_slice());

        // Raster decoding on MVT archives must be rejected with BadRequest
        let decode_err = fetch_and_decode_raster(&state, &opened, 0, 0, 0, false)
            .await
            .unwrap_err();
        assert!(matches!(decode_err, TilerError::BadRequest(_)));

        // Point elevation sampling on MVT archives must also be rejected with BadRequest
        let pt_err = sample_pmtiles_point_elevation(
            &store,
            &state,
            uri,
            0.0,
            0.0,
            0.0,
            0.0,
            None,
            Some(TerrainEncoding::Terrarium),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(pt_err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn pmtiles_terrain_elevation_decode_point_sample_and_render() {
        let terrarium_png = make_terrarium_png(16, 500.0);
        let mut builder = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(json!({
                "name": "dem-terrarium",
                "encoding": "terrarium"
            }));
        builder
            .add_tile(0, 0, 0, terrarium_png)
            .expect("add terrarium z0");
        let archive_bytes = builder.build().expect("build terrain pmtiles");

        let store = MemoryByteStore::new();
        let uri = "mem://pmtiles/terrain.pmtiles";
        store.insert(uri, archive_bytes);
        let state = PmTilesState::new();

        let opened = open_pmtiles(&store, &state, uri)
            .await
            .expect("open terrain pmtiles");
        let meta = opened.metadata(&state).await.expect("terrain metadata");
        assert_eq!(meta.terrain_encoding, Some(TerrainEncoding::Terrarium));

        // Elevation decode
        let elev_band =
            fetch_and_decode_elevation(&state, &opened, 0, 0, 0, TerrainEncoding::Terrarium)
                .await
                .expect("decode elevation")
                .expect("elevation band present");
        assert_eq!((elev_band.width, elev_band.height), (16, 16));
        assert!(
            (elev_band.data.get_f32(0) - 500.0).abs() < 0.05,
            "expected ~500m elevation, got {}",
            elev_band.data.get_f32(0)
        );

        // Point elevation query (in-bounds)
        let sample = sample_pmtiles_point_elevation(
            &store, &state, uri, 0.0, 0.0, 0.0, 0.0, None, None, None,
        )
        .await
        .expect("sample point elevation");
        assert_eq!(sample.zoom, 0);
        assert!(
            (sample.elevation - 500.0).abs() < 0.05,
            "expected ~500m point sample, got {}",
            sample.elevation
        );

        // Point elevation query out-of-zoom -> NotFound
        let ooz_sample = sample_pmtiles_point_elevation(
            &store,
            &state,
            uri,
            0.0,
            0.0,
            0.0,
            0.0,
            Some(5),
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(ooz_sample, TilerError::OutOfBounds(_)));

        // Point elevation query past WebMercator latitude limit -> NotFound
        let oob_sample = sample_pmtiles_point_elevation(
            &store, &state, uri, 0.0, 89.0, 0.0, 89.0, None, None, None,
        )
        .await
        .unwrap_err();
        assert!(matches!(oob_sample, TilerError::OutOfBounds(_)));

        // Render decoded terrain tile to PNG via render_pmtiles_decoded
        let engine_stats = EngineStats::default();
        let sem = tokio::sync::Semaphore::new(2);
        let params = PmTilesRenderParams {
            z: 0,
            x: 0,
            y: 0,
            scale_opt: None,
            has_explicit_ts: false,
            requested_tile_size: 16,
            max_ts: 1024,
            buffer: 0.0,
            resample: ResampleMode::Nearest,
            nodata: None,
            return_mask: false,
            algorithm: None,
            expr_raw: None,
            terrain_encoding: Some(TerrainEncoding::Terrarium),
            use_terrain_decode: true,
            color_formula: None,
            custom_cmap: None,
        };
        let rendered = render_pmtiles_decoded(
            &state,
            None,
            &engine_stats,
            &sem,
            &opened,
            &params,
            |_bands, _dtype| {
                Ok((
                    RenderStyle::SingleBand {
                        band_1based: 1,
                        rescale: (0.0, 1000.0),
                        colormap: ColormapName::Viridis,
                    },
                    OutputFormat::Png,
                ))
            },
        )
        .await
        .expect("render terrain tile");
        assert_eq!(rendered.eff_fmt, OutputFormat::Png);
        assert_eq!(rendered.out_dim, 16);
        assert!(rendered.raw_bytes.starts_with(PNG_MAGIC));
    }

    #[tokio::test]
    async fn pmtiles_leaf_directories_cache_isolation_and_metrics() {
        let mut builder = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_max_root_bytes(24); // force leaf directory creation
        for x in 0..8u32 {
            for y in 0..8u32 {
                let mut payload = vec![x as u8, y as u8, 0xAB, 0xCD];
                payload.resize(4 + ((x * 7 + y * 13) % 19) as usize, (x ^ y) as u8);
                builder.add_tile(4, x, y, payload).expect("add z4 tile");
            }
        }
        let archive_bytes = builder.build().expect("build leaf-dir pmtiles");

        let store = MemoryByteStore::new();
        let uri = "mem://pmtiles/leafs.pmtiles";
        store.insert(uri, archive_bytes);
        let state = PmTilesState::new();

        let opened1 = open_pmtiles(&store, &state, uri)
            .await
            .expect("open leaf archive");
        let opened2 = open_pmtiles(&store, &state, uri)
            .await
            .expect("reopen cached leaf archive");
        assert!(Arc::ptr_eq(&opened1, &opened2));
        assert!(
            opened1.header.leaf_dirs_bytes > 0,
            "expected non-empty leaf directories"
        );

        // Fetch a tile that lives in a leaf directory
        let got = fetch_passthrough_tile(&state, &opened1, 4, 5, 3)
            .await
            .expect("fetch leaf tile");
        assert_eq!(&got[..4], &[5, 3, 0xAB, 0xCD]);

        // Fetch a missing tile to increment tile_holes
        let _ = fetch_passthrough_tile(&state, &opened1, 4, 15, 15).await;

        let stats = state.stats();
        assert_eq!(stats.archives_opened, 1);
        assert!(stats.leaf_dir_fetches >= 1);
        assert_eq!(stats.tiles_fetched, 1);
        assert_eq!(stats.passthrough_hits, 1);
        assert_eq!(stats.tile_holes, 1);
        assert_eq!(stats.archive_cache_entries, 1);
        assert!(stats.leaf_dir_cache_bytes > 0);

        let stats_json = pmtiles_stats_json(&state);
        assert_eq!(stats_json["archives_opened"], 1);
        assert_eq!(stats_json["tile_holes"], 1);

        clear_pmtiles_cache(&state);
        assert_eq!(state.archive_cache_entries(), 0);
        assert_eq!(state.leaf_dir_cache_bytes(), 0);
        assert_eq!(state.decoded_tile_cache_bytes(), 0);
    }

    #[tokio::test]
    async fn pmtiles_rejects_empty_missing_truncated_and_malformed_archives() {
        let store = MemoryByteStore::new();
        let state = PmTilesState::new();

        // 1. Empty URL -> BadRequest
        let empty_err = open_pmtiles(&store, &state, "   ").await.unwrap_err();
        assert!(matches!(empty_err, TilerError::BadRequest(_)));

        // 2. Missing URI -> Io error
        let missing_err = open_pmtiles(&store, &state, "mem://pmtiles/missing.pmtiles")
            .await
            .unwrap_err();
        assert!(matches!(missing_err, TilerError::Io(_)));

        // 3. Truncated header (< 127 bytes) -> BadRequest
        store.insert(
            "mem://pmtiles/truncated.pmtiles",
            b"PMTiles\x03short".to_vec(),
        );
        let trunc_err = open_pmtiles(&store, &state, "mem://pmtiles/truncated.pmtiles")
            .await
            .unwrap_err();
        assert!(matches!(trunc_err, TilerError::BadRequest(_)));

        // 4. Bad magic bytes -> BadRequest
        let mut bad_magic = [0u8; PMTILES_HEADER_LEN];
        bad_magic[..7].copy_from_slice(b"NotPMT!");
        store.insert("mem://pmtiles/bad_magic.pmtiles", bad_magic.to_vec());
        let magic_err = open_pmtiles(&store, &state, "mem://pmtiles/bad_magic.pmtiles")
            .await
            .unwrap_err();
        assert!(matches!(magic_err, TilerError::BadRequest(_)));

        // 5. Unsupported PMTiles version (v2 instead of v3) -> BadRequest
        let mut bad_ver = base_valid_header().encode();
        bad_ver[7] = 2;
        store.insert("mem://pmtiles/v2.pmtiles", bad_ver.to_vec());
        let ver_err = open_pmtiles(&store, &state, "mem://pmtiles/v2.pmtiles")
            .await
            .unwrap_err();
        assert!(matches!(ver_err, TilerError::BadRequest(_)));

        // 6. Unsupported tile_type in header (Unknown) -> NotImplemented
        let mut bad_tile_type = base_valid_header();
        bad_tile_type.tile_type = TileType::Unknown;
        let mut bad_tile_bytes = bad_tile_type.encode().to_vec();
        bad_tile_bytes.push(0);
        store.insert("mem://pmtiles/unknown_type.pmtiles", bad_tile_bytes);
        let type_err = open_pmtiles(&store, &state, "mem://pmtiles/unknown_type.pmtiles")
            .await
            .unwrap_err();
        assert!(matches!(type_err, TilerError::NotImplemented(_)));

        // 7. Truncated root directory (declared root_dir_bytes extends past EOF)
        let mut trunc_dir = base_valid_header();
        trunc_dir.root_dir_bytes = 512;
        store.insert(
            "mem://pmtiles/trunc_dir.pmtiles",
            trunc_dir.encode().to_vec(),
        );
        let dir_err = open_pmtiles(&store, &state, "mem://pmtiles/trunc_dir.pmtiles")
            .await
            .unwrap_err();
        assert!(
            matches!(
                dir_err,
                TilerError::Upstream(_) | TilerError::BadRequest(_) | TilerError::Io(_)
            ),
            "expected error for truncated root directory, got {dir_err:?}"
        );
    }
}
