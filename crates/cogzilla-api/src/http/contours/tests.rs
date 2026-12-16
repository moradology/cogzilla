use super::*;
use crate::http::query::parse_query;

#[test]
fn vector_tile_plan_unifies_tile_size_aliases_with_raster() {
    let coord = TileCoord::new(8, 41, 90);

    // All four tile-size query aliases (`tilesize`, `tile_size`, `size`, `scale`) must be honored.
    for (qs, expected_ts) in [
        ("algorithm=contours", 256),
        ("algorithm=contours&tilesize=128", 128),
        ("algorithm=contours&tile_size=128", 128),
        ("algorithm=contours&size=128", 128),
        ("algorithm=contours&scale=2", 512),
    ] {
        let pq = parse_query(Some(qs));
        let (plan, _, _) =
            plan_vector_tile_from_query(&pq, "WebMercatorQuad", coord, None, VectorTileFormat::Mvt)
                .unwrap();
        assert_eq!(plan.base_ts, expected_ts, "query: {qs}");
    }

    // Path scale suffix (`@2x`) takes precedence over default and matches raster tile resolution.
    let pq_default = parse_query(Some("algorithm=contours"));
    let (plan_2x, _, _) = plan_vector_tile_from_query(
        &pq_default,
        "WebMercatorQuad",
        coord,
        Some(2),
        VectorTileFormat::Mvt,
    )
    .unwrap();
    assert_eq!(plan_2x.base_ts, 512);

    // Invalid path scale suffix (`@5x`) returns 400 BadRequest, matching raster tiles.
    let err_scale = plan_vector_tile_from_query(
        &pq_default,
        "WebMercatorQuad",
        coord,
        Some(5),
        VectorTileFormat::Mvt,
    )
    .unwrap_err();
    assert!(matches!(err_scale, TilerError::BadRequest(_)));

    // `size=1&buffer=256` and `tile_size=1&buffer=256` must both be rejected with 400.
    for qs in [
        "algorithm=contours&tile_size=1&buffer=256",
        "algorithm=contours&size=1&buffer=256",
    ] {
        let pq = parse_query(Some(qs));
        let err =
            plan_vector_tile_from_query(&pq, "WebMercatorQuad", coord, None, VectorTileFormat::Mvt)
                .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "expected BadRequest for {qs}, got {err:?}"
        );
    }
}

#[tokio::test]
async fn stac_contours_preserves_exact_f64_precision_and_rejects_complex() {
    // At 1024.0, f32 ULP is 2^-13 (~1.22e-4), so 1024.0 + {0, 1e-5, 2e-5, 3e-5} all
    // truncate to 1024.0_f32 (producing zero contours at increment=1e-5). Exact f64
    // preserves all distinct elevations and yields contours at 1024.00001 and 1024.00002.
    let base = 1024.0_f64;
    let step = 1e-5_f64;
    let w = 4u32;
    let h = 4u32;
    let mut grid_vals = Vec::with_capacity((w * h) as usize);
    for _y in 0..h {
        for x in 0..w {
            let v = base + f64::from(x) * step;
            assert_eq!(v as f32, base as f32, "test value must collapse under f32");
            grid_vals.push(v);
        }
    }
    let bbox = [0.0, 0.0, 4.0, 4.0];
    let tiff_bytes = cogzilla_tiff::geotiff::write_geotiff_typed_f64(
        &grid_vals,
        1,
        cogzilla_tiler::SampleType::Float64,
        cogzilla_tiff::geotiff::GeoTiffGridSpec::uncompressed(w, h, bbox, 4326, false),
    );
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_stac_f64_contours_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let cog_path = dir.join("dem_f64.tif");
    std::fs::write(&cog_path, &tiff_bytes).unwrap();

    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let cog = engine
        .store
        .open_uri(&cog_path.to_string_lossy())
        .await
        .unwrap();
    let stac = StacContourCogs {
        cogs: vec![cog],
        slot_bands: None,
        pq: parse_query(Some("increment=0.00001")),
        slot_epochs: vec![1],
        referenced_epochs: vec![1],
        footprint_mode: crate::stac::EpochFootprintMode::Union,
    };
    let values = render_stac_scalar_grid(
        &engine,
        &stac,
        &ScalarGridSpec {
            bbox,
            crs: &CrsModel::WGS84,
            w,
            h,
            resample: ResampleMode::Nearest,
            ortho: &cogzilla_tiler::ortho::OrthoOptions::default(),
            label: "test STAC f64 contour",
        },
    )
    .await
    .unwrap()
    .into_f64_vec();
    assert_eq!(values, grid_vals);

    let spec = ContourExtractSpec::from_opts(Some(step), None, None).unwrap();
    let (gj_bytes, ct) = encode_pixel_center_contours(PixelCenterContourRequest {
        dst_bbox: bbox,
        dst_crs: &CrsModel::WGS84,
        out_w: w,
        out_h: h,
        values,
        mode: VectorExtractMode::Contours,
        spec: &spec,
        fmt: VectorTileFormat::GeoJson,
    })
    .unwrap();
    assert_eq!(ct, "application/geo+json");
    let fc: serde_json::Value = serde_json::from_slice(&gj_bytes).unwrap();
    let elevs: Vec<f64> = fc["features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["properties"]["elevation"].as_f64().unwrap())
        .collect();
    assert!(
        elevs.iter().any(|&e| (e - (base + step)).abs() < 1e-12)
            && elevs
                .iter()
                .any(|&e| (e - (base + 2.0 * step)).abs() < 1e-12),
        "expected f64 contours at 1024.00001 and 1024.00002, got {elevs:?}"
    );

    // Complex sample types must be rejected consistently with vector.rs.
    let mut complex_ifd = stac.cogs[0].index.full_res().clone();
    complex_ifd.sample_type = cogzilla_tiler::SampleType::CFloat32;
    let mut complex_index = (*stac.cogs[0].index).clone();
    complex_index.ifds = vec![complex_ifd].into();
    let complex_cog = Arc::new(OpenedCog::from_index(
        999,
        "mem://complex.tif",
        complex_index,
    ));
    let err = scalar_band_request_for_contours(
        &parse_query(Some("complex_mode=magnitude")),
        &[complex_cog],
        None,
    )
    .unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(_)),
        "expected BadRequest for complex band in contours, got {err:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn stac_contours_apply_internal_mask_even_when_output_mask_is_disabled() {
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};

    let bbox = [0., 0., 2., 2.];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("masked.tif");
    std::fs::write(
        &path,
        write_geotiff_typed_f64(
            &[9., f64::NAN, 9., f64::NAN],
            1,
            cogzilla_tiler::SampleType::Int32,
            GeoTiffGridSpec::uncompressed(2, 2, bbox, 4326, true),
        ),
    )
    .unwrap();
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let cog = engine
        .store
        .open_uri(&path.to_string_lossy())
        .await
        .unwrap();
    assert!(cog.index.full_res().mask_ifd.is_some());
    let stac = StacContourCogs {
        cogs: vec![cog],
        slot_bands: None,
        pq: parse_query(Some("return_mask=false")),
        slot_epochs: vec![1],
        referenced_epochs: vec![1],
        footprint_mode: crate::stac::EpochFootprintMode::Union,
    };
    let values = render_stac_scalar_grid(
        &engine,
        &stac,
        &ScalarGridSpec {
            bbox,
            crs: &CrsModel::WGS84,
            w: 2,
            h: 2,
            resample: ResampleMode::Nearest,
            ortho: &cogzilla_tiler::ortho::OrthoOptions::default(),
            label: "masked STAC contour",
        },
    )
    .await
    .unwrap()
    .into_f64_vec();
    assert_eq!([values[0], values[2]], [9., 9.]);
    assert!(values[1].is_nan() && values[3].is_nan());
}
