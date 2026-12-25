use super::*;

use cogzilla_catalog::catalog::{InMemoryCatalog, SceneEntry, wgs84_bbox_to_3857};
use cogzilla_proj::Affine2D;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::Selection;

use cogzilla_zarr::{MemoryStore, ZarrCrs, ZarrGrid};

use crate::http::query::parse_query;
use crate::stac::{StacSource, stac_item_from_json};

use crate::http::test_support::TempTestFile;

struct TempFile;
impl TempFile {
    fn new_geotiff(bounds: [f64; 4], values: &[f64], bands: usize, w: u32, h: u32) -> TempTestFile {
        TempTestFile::write_geotiff(
            "analytics",
            4326,
            bounds,
            bands,
            SampleType::Float32,
            values,
            w,
            h,
        )
    }

    fn new_json(value: &serde_json::Value) -> TempTestFile {
        TempTestFile::write_json("analytics_stac", value)
    }
}

fn stac_item_json(id: &str, red_href: &str, nir_href: &str, datetime: &str) -> serde_json::Value {
    serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": id,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0], [-10.0, -10.0]]]
        },
        "bbox": [-10.0, -10.0, 10.0, 10.0],
        "properties": { "datetime": datetime },
        "links": [],
        "assets": {
            "red": { "href": red_href, "type": "image/tiff; application=geotiff; profile=cloud-optimized" },
            "nir": { "href": nir_href, "type": "image/tiff; application=geotiff; profile=cloud-optimized" }
        }
    })
}

fn build_memory_zarr_fixture() -> (MemoryStore, ArrayMeta, ZarrGeo) {
    let mut store = MemoryStore::new();
    let meta_json = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4, 4],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": "NaN",
        "dimension_names": ["y", "x"],
        "attributes": {}
    });
    let meta_bytes = serde_json::to_vec(&meta_json).unwrap();
    let meta = ArrayMeta::from_v3(&meta_bytes).unwrap();
    store.insert("temp/zarr.json", meta_bytes);

    // 4x4 grid over [-10, -10, 10, 10] with pixel size 5.0 deg; value = row * 10 + col + 1.
    let mut chunk_bytes = Vec::with_capacity(16 * 4);
    for r in 0..4 {
        for c in 0..4 {
            let v = (r * 10 + c + 1) as f32;
            chunk_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    store.insert("temp/c/0/0", chunk_bytes);

    // North-up affine: x = -10 + col * 5, y = 10 - row * 5.
    let affine = Affine2D {
        a: 5.0,
        b: 0.0,
        c: -10.0,
        d: 0.0,
        e: -5.0,
        f: 10.0,
    };
    let geo = ZarrGeo {
        crs: ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".to_string(),
        },
        grid: ZarrGrid::Regular(affine),
        width: 4,
        height: 4,
        bounds: [-10.0, -10.0, 10.0, 10.0],
        x_dim: "x".to_string(),
        y_dim: "y".to_string(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    };
    (store, meta, geo)
}

#[test]
fn parse_points_and_normalized_points_handle_crs_and_errors() {
    let pq_default = parse_query(None);
    let mp_body = serde_json::to_vec(&serde_json::json!({
        "type": "MultiPoint",
        "coordinates": [[1.0, 2.0], [3.0, 4.0]]
    }))
    .unwrap();
    let (raw, lonlat) = parse_normalized_points(&pq_default, &mp_body).unwrap();
    assert_eq!(raw, vec![[1.0, 2.0], [3.0, 4.0]]);
    assert_eq!(lonlat, vec![(1.0, 2.0), (3.0, 4.0)]);

    // Explicit coord_crs=EPSG:3857 reprojects coordinates into WGS84 lon/lat.
    let (mx, my) = cogzilla_proj::lonlat_deg_to_mercator(2.5, -3.5);
    let pq_3857 = parse_query(Some("coord_crs=EPSG:3857"));
    let merc_body = serde_json::to_vec(&serde_json::json!({
        "type": "MultiPoint",
        "coordinates": [[mx, my]]
    }))
    .unwrap();
    let (raw_m, lonlat_m) = parse_normalized_points(&pq_3857, &merc_body).unwrap();
    assert_eq!(raw_m.len(), 1);
    assert!((lonlat_m[0].0 - 2.5).abs() < 1e-5);
    assert!((lonlat_m[0].1 - (-3.5)).abs() < 1e-5);

    // Malformed JSON and empty body are rejected with BadRequest.
    assert!(matches!(
        parse_points_body(b"not-json"),
        Err(TilerError::BadRequest(_))
    ));
    assert!(matches!(
        parse_points_body(b"{}"),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn parse_normalized_profile_and_discretize_non_native_cover_resampling_and_multi() {
    let line_body = serde_json::to_vec(&serde_json::json!({
        "type": "LineString",
        "coordinates": [[-5.0, 0.0], [5.0, 0.0]]
    }))
    .unwrap();

    // Explicit resample=bilinear is preserved.
    let q_explicit = "samples=5&resample=bilinear";
    let pq_explicit = parse_query(Some(q_explicit));
    let (params, parts, is_multi) =
        parse_normalized_profile(&pq_explicit, q_explicit, &line_body).unwrap();
    assert_eq!(params.resample, ResampleMode::Bilinear);
    assert!(!is_multi);
    assert_eq!(parts.len(), 1);

    let (prof, step_m) = discretize_non_native(&parts, is_multi, &params.sampling).unwrap();
    assert_eq!(prof.lonlat_pts.len(), 5);
    assert!(step_m.is_some_and(|s| s > 0.0));

    // MultiLineString sets is_multi=true.
    let mline_body = serde_json::to_vec(&serde_json::json!({
        "type": "MultiLineString",
        "coordinates": [[[-5.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [5.0, 0.0]]]
    }))
    .unwrap();
    let pq_multi = parse_query(Some("samples=6&resampling=cubic"));
    let (p_multi, parts_multi, multi_flag) =
        parse_normalized_profile(&pq_multi, "samples=6&resampling=cubic", &mline_body).unwrap();
    assert!(multi_flag);
    assert_eq!(parts_multi.len(), 2);
    assert_eq!(p_multi.resample, ResampleMode::Cubic);

    // Malformed profile body returns BadRequest.
    assert!(matches!(
        parse_normalized_profile(&pq_explicit, q_explicit, b"invalid"),
        Err(TilerError::BadRequest(_))
    ));
}

#[test]
fn stac_and_mosaic_sample_opts_wire_parsed_query_fields() {
    let pq = parse_query(Some(
        "assets=red,nir&bidx=1,2&expression=b2-b1&asset_as_band=true&unscale=true&nodata=-9999&pixel_selection=median&coord_crs=EPSG:3857",
    ));
    let names = vec!["red".to_string(), "nir".to_string()];
    let stac_opts = stac_sample_opts("/stac", &pq, &names);
    assert_eq!(stac_opts.stac_prefix, "/stac");
    assert_eq!(stac_opts.expr_raw, Some("b2-b1"));
    assert_eq!(stac_opts.bidx, &[1, 2]);
    assert!(stac_opts.asset_as_band);
    assert!(stac_opts.unscale);

    let mosaic_opts = mosaic_sample_opts(&pq);
    assert_eq!(mosaic_opts.assets, &["red", "nir"]);
    assert_eq!(mosaic_opts.bidx, &[1, 2]);
    assert_eq!(mosaic_opts.expr_raw, Some("b2-b1"));
    assert_eq!(mosaic_opts.pixel_selection, Selection::Median);
    assert!(mosaic_opts.coord_crs_3857);
    assert!(mosaic_opts.unscale);
    assert_eq!(mosaic_opts.nodata, Some(-9999.0));
}

#[tokio::test]
async fn handle_cog_points_and_profile_sample_synthetic_geotiff_offline() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    // 2-band 4x4 Float32 GeoTIFF over [-10, -10, 10, 10]: band1 = 10.0, band2 = 30.0.
    let mut vals = Vec::with_capacity(32);
    vals.extend(std::iter::repeat_n(10.0_f64, 16));
    vals.extend(std::iter::repeat_n(30.0_f64, 16));
    let tif = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &vals, 2, 4, 4);
    let url = tif.url();

    // 1. Multi-band POST /cog/points with bidx and expression.
    let pts_body = serde_json::to_vec(&serde_json::json!({
        "type": "MultiPoint",
        "coordinates": [[0.0, 0.0], [-5.0, 5.0]]
    }))
    .unwrap();
    let pq_expr = parse_query(Some(&format!("url={url}&expression=b2-b1")));
    let (bytes, ct) = handle_cog_points(&engine, &pq_expr, &pts_body)
        .await
        .unwrap();
    assert_eq!(ct, "application/json");
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let rows = json["values"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0][0].as_f64(), Some(20.0));
    assert_eq!(rows[1][0].as_f64(), Some(20.0));

    // 2. POST /cog/points with coord_crs=EPSG:3857 echoes raw coords and samples correctly.
    let (mx, my) = cogzilla_proj::lonlat_deg_to_mercator(0.0, 0.0);
    let merc_body = serde_json::to_vec(&serde_json::json!({
        "type": "MultiPoint",
        "coordinates": [[mx, my]]
    }))
    .unwrap();
    let pq_3857 = parse_query(Some(&format!("url={url}&bidx=2&coord_crs=EPSG:3857")));
    let (bytes_m, _) = handle_cog_points(&engine, &pq_3857, &merc_body)
        .await
        .unwrap();
    let json_m: serde_json::Value = serde_json::from_slice(&bytes_m).unwrap();
    assert_eq!(json_m["values"][0][0].as_f64(), Some(30.0));

    // 3. POST /cog/profile with explicit samples=4 and NativeGrid.
    let line_body = serde_json::to_vec(&serde_json::json!({
        "type": "LineString",
        "coordinates": [[-5.0, 0.0], [5.0, 0.0]]
    }))
    .unwrap();
    let q_samples = format!("url={url}&bidx=1&samples=4&resample=bilinear");
    let pq_samples = parse_query(Some(&q_samples));
    let (prof_bytes, prof_ct) = handle_cog_profile(&engine, &pq_samples, &q_samples, &line_body)
        .await
        .unwrap();
    assert_eq!(prof_ct, "application/json");
    let prof_json: serde_json::Value = serde_json::from_slice(&prof_bytes).unwrap();
    assert_eq!(prof_json["values"].as_array().map(Vec::len), Some(4));
    assert_eq!(prof_json["values"][0][0].as_f64(), Some(10.0));

    let q_native = format!("url={url}&bidx=2&mode=native");
    let pq_native = parse_query(Some(&q_native));
    let (nat_bytes, _) = handle_cog_profile(&engine, &pq_native, &q_native, &line_body)
        .await
        .unwrap();
    let nat_json: serde_json::Value = serde_json::from_slice(&nat_bytes).unwrap();
    assert!(nat_json["values"].as_array().is_some_and(|v| !v.is_empty()));
    assert_eq!(nat_json["values"][0][0].as_f64(), Some(30.0));

    // 4. Validation error on missing ?url= and malformed body.
    let pq_no_url = parse_query(None);
    assert!(
        handle_cog_points(&engine, &pq_no_url, &pts_body)
            .await
            .is_err()
    );
    assert!(matches!(
        handle_cog_points(&engine, &pq_expr, b"not-json").await,
        Err(TilerError::BadRequest(_))
    ));
}

#[tokio::test]
async fn handle_stac_points_and_profile_cover_single_and_multi_epoch() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let red_e1 = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &[10.0; 16], 1, 4, 4);
    let nir_e1 = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &[30.0; 16], 1, 4, 4);
    let red_e2 = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &[25.0; 16], 1, 4, 4);
    let nir_e2 = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &[55.0; 16], 1, 4, 4);

    let pts_body = serde_json::to_vec(&serde_json::json!({
        "type": "MultiPoint",
        "coordinates": [[0.0, 0.0]]
    }))
    .unwrap();
    let line_body = serde_json::to_vec(&serde_json::json!({
        "type": "LineString",
        "coordinates": [[-5.0, 0.0], [5.0, 0.0]]
    }))
    .unwrap();

    // Empty StacSource::Urls returns error.
    let pq_empty = parse_query(Some("assets=red"));
    assert!(
        handle_stac_points(
            &engine,
            StacSource::Urls(vec![]),
            "/stac",
            &pq_empty,
            &pts_body
        )
        .await
        .is_err()
    );

    // Single-epoch in-memory STAC item with NDVI expression.
    let item1_val = stac_item_json(
        "epoch-1",
        &red_e1.url(),
        &nir_e1.url(),
        "2024-06-01T00:00:00Z",
    );
    let item1 = Arc::new(stac_item_from_json(&item1_val, "local://epoch-1.json"));
    let pq_ndvi = parse_query(Some("assets=red,nir&expression=(nir-red)/(nir%2Bred)"));
    let (bytes, ct) = handle_stac_points(
        &engine,
        StacSource::Item(Arc::clone(&item1)),
        "/stac",
        &pq_ndvi,
        &pts_body,
    )
    .await
    .unwrap();
    assert_eq!(ct, "application/json");
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!((json["values"][0][0].as_f64().unwrap() - 0.5).abs() < 1e-5);

    // Single-epoch STAC profile.
    let q_stac_prof = "assets=red&samples=4";
    let pq_stac_prof = parse_query(Some(q_stac_prof));
    let (sp_bytes, _) = handle_stac_profile(
        &engine,
        StacSource::Item(item1),
        "/stac",
        &pq_stac_prof,
        q_stac_prof,
        &line_body,
    )
    .await
    .unwrap();
    let sp_json: serde_json::Value = serde_json::from_slice(&sp_bytes).unwrap();
    assert_eq!(sp_json["values"].as_array().map(Vec::len), Some(4));
    assert_eq!(sp_json["values"][0][0].as_f64(), Some(10.0));

    // Multi-epoch STAC via two local JSON item files: points + non-native & native profiles.
    let item1_file = TempFile::new_json(&item1_val);
    let item2_val = stac_item_json(
        "epoch-2",
        &red_e2.url(),
        &nir_e2.url(),
        "2024-07-01T00:00:00Z",
    );
    let item2_file = TempFile::new_json(&item2_val);
    let multi_urls = vec![item1_file.url(), item2_file.url()];

    // Unqualified multi-epoch expression is rejected with BadRequest.
    let pq_me_unqual = parse_query(Some("assets=red&expression=b2-b1"));
    assert!(matches!(
        handle_stac_points(&engine, StacSource::Urls(multi_urls.clone()), "/stac", &pq_me_unqual, &pts_body).await,
        Err(TilerError::BadRequest(ref m)) if m.contains("epoch prefix")
    ));

    // Epoch-qualified multi-epoch expression succeeds and computes epoch2 - epoch1 = 25 - 10 = 15.
    let pq_me = parse_query(Some("assets=red&expression=t2_b1-t1_b1"));
    let (me_bytes, _) = handle_stac_points(
        &engine,
        StacSource::Urls(multi_urls.clone()),
        "/stac",
        &pq_me,
        &pts_body,
    )
    .await
    .unwrap();
    let me_json: serde_json::Value = serde_json::from_slice(&me_bytes).unwrap();
    assert_eq!(me_json["values"][0][0].as_f64(), Some(15.0));

    // Multi-epoch non-native profile (samples=4).
    let q_me_samples = "assets=red&samples=4";
    let pq_me_samples = parse_query(Some(q_me_samples));
    let (mep_bytes, _) = handle_stac_profile(
        &engine,
        StacSource::Urls(multi_urls.clone()),
        "/stac",
        &pq_me_samples,
        q_me_samples,
        &line_body,
    )
    .await
    .unwrap();
    let mep_json: serde_json::Value = serde_json::from_slice(&mep_bytes).unwrap();
    assert_eq!(mep_json["values"].as_array().map(Vec::len), Some(4));
    assert_eq!(mep_json["values"][0][0].as_f64(), Some(10.0));
    assert_eq!(mep_json["values"][0][1].as_f64(), Some(25.0));

    // Multi-epoch NativeGrid profile.
    let q_me_native = "assets=red&mode=native";
    let pq_me_native = parse_query(Some(q_me_native));
    let (men_bytes, _) = handle_stac_profile(
        &engine,
        StacSource::Urls(multi_urls),
        "/stac",
        &pq_me_native,
        q_me_native,
        &line_body,
    )
    .await
    .unwrap();
    let men_json: serde_json::Value = serde_json::from_slice(&men_bytes).unwrap();
    assert!(men_json["values"].as_array().is_some_and(|v| !v.is_empty()));
    assert!((men_json["values"][0][0].as_f64().unwrap() - 10.0).abs() < 1e-12);
    assert!((men_json["values"][0][1].as_f64().unwrap() - 25.0).abs() < 1e-12);
}

#[tokio::test]
async fn handle_mosaic_catalog_points_and_profile_cover_in_and_out_of_bounds() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let tif = TempFile::new_geotiff([-10.0, -10.0, 10.0, 10.0], &[42.0; 16], 1, 4, 4);
    let catalog = InMemoryCatalog::new(vec![SceneEntry {
        uri: tif.url(),
        bbox_3857: wgs84_bbox_to_3857([-10.0, -10.0, 10.0, 10.0]),
        priority: 1,
    }]);

    let pts_body = serde_json::to_vec(&serde_json::json!({
        "type": "MultiPoint",
        "coordinates": [[0.0, 0.0]]
    }))
    .unwrap();
    let pq = parse_query(None);
    let (bytes, ct) = handle_mosaic_catalog_points(&engine, &catalog, &pq, &pts_body)
        .await
        .unwrap();
    assert_eq!(ct, "application/json");
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["values"][0][0].as_f64(), Some(42.0));

    // Non-native profile (samples=4).
    let line_in = serde_json::to_vec(&serde_json::json!({
        "type": "LineString",
        "coordinates": [[-5.0, 0.0], [5.0, 0.0]]
    }))
    .unwrap();
    let pq_samples = parse_query(Some("samples=4"));
    let (p_bytes, _) =
        handle_mosaic_catalog_profile(&engine, &catalog, &pq_samples, "samples=4", &line_in)
            .await
            .unwrap();
    let p_json: serde_json::Value = serde_json::from_slice(&p_bytes).unwrap();
    assert_eq!(p_json["values"].as_array().map(Vec::len), Some(4));
    assert_eq!(p_json["values"][0][0].as_f64(), Some(42.0));

    // NativeGrid profile inside mosaic bounds.
    let pq_native = parse_query(Some("mode=native"));
    let (nat_bytes, _) =
        handle_mosaic_catalog_profile(&engine, &catalog, &pq_native, "mode=native", &line_in)
            .await
            .unwrap();
    let nat_json: serde_json::Value = serde_json::from_slice(&nat_bytes).unwrap();
    assert!(nat_json["values"].as_array().is_some_and(|v| !v.is_empty()));
    assert!((nat_json["values"][0][0].as_f64().unwrap() - 42.0).abs() < 1e-12);

    // NativeGrid profile outside mosaic bounds returns NotFound.
    let line_out = serde_json::to_vec(&serde_json::json!({
        "type": "LineString",
        "coordinates": [[50.0, 50.0], [55.0, 55.0]]
    }))
    .unwrap();
    let err =
        handle_mosaic_catalog_profile(&engine, &catalog, &pq_native, "mode=native", &line_out)
            .await
            .unwrap_err();
    assert!(
        matches!(err, TilerError::OutOfBounds(ref msg) if msg.contains("completely outside mosaic bounds")),
        "expected OutOfBounds outside mosaic bounds, got {err:?}"
    );

    // Empty catalog also hits the mosaic-bounds NotFound branch directly.
    let empty_catalog = InMemoryCatalog::new(vec![]);
    let empty_err =
        handle_mosaic_catalog_profile(&engine, &empty_catalog, &pq_native, "mode=native", &line_in)
            .await
            .unwrap_err();
    assert!(
        matches!(empty_err, TilerError::OutOfBounds(ref msg) if msg.contains("completely outside mosaic bounds")),
        "expected OutOfBounds outside mosaic bounds, got {empty_err:?}"
    );
}

#[tokio::test]
async fn zarr_points_and_profile_helpers_sample_memory_store_end_to_end() {
    let (store, meta, geo) = build_memory_zarr_fixture();
    let bands = vec![("temp".to_string(), None)];
    let src = ZarrSampleSource {
        store: &store,
        array_prefix: "temp",
        meta: &meta,
        x_axis: 1,
        y_axis: 0,
        geo: &geo,
        bands: &bands,
        complex_mode: None,
    };

    // Top-left pixel center is (-7.5, 7.5) -> row=0, col=0 -> value = 1.0.
    // Second row, third col center is (2.5, 2.5) -> row=1, col=2 -> value = 13.0.
    let pts_body = serde_json::to_vec(&serde_json::json!({
        "type": "MultiPoint",
        "coordinates": [[-7.5, 7.5], [2.5, 2.5]]
    }))
    .unwrap();
    let doc = handle_zarr_points_from_parts(
        &src,
        None,
        ResampleMode::Nearest,
        false,
        None,
        Some("b1*2"),
        &pts_body,
    )
    .await
    .unwrap();
    assert_eq!(doc["values"][0][0].as_f64(), Some(2.0));
    assert_eq!(doc["values"][1][0].as_f64(), Some(26.0));

    // Invalid body fails before store access.
    assert!(matches!(
        handle_zarr_points_from_parts(&src, None, ResampleMode::Nearest, false, None, None, b"bad")
            .await,
        Err(TilerError::BadRequest(_))
    ));

    // prepare_zarr_profile + finish_zarr_profile: both NativeGrid and Count(4).
    let line_body = serde_json::to_vec(&serde_json::json!({
        "type": "LineString",
        "coordinates": [[-7.5, 7.5], [7.5, 7.5]]
    }))
    .unwrap();
    let (prof_native, rs_native, ds_native) = prepare_zarr_profile(
        ProfileParams {
            sampling: ProfileSampling::NativeGrid,
            resample: ResampleMode::Nearest,
        },
        None,
        &geo,
        4,
        4,
        &line_body,
    )
    .unwrap();
    assert_eq!(rs_native, ResampleMode::Nearest);
    assert!(ds_native.is_none());
    let res_native = finish_zarr_profile(&src, &prof_native, rs_native, false, None, None)
        .await
        .unwrap();
    assert!(
        res_native["values"]
            .as_array()
            .is_some_and(|v| !v.is_empty())
    );

    let (prof_geo, rs_geo, ds_geo) = prepare_zarr_profile(
        ProfileParams {
            sampling: ProfileSampling::FixedSamples(4),
            resample: ResampleMode::Nearest,
        },
        None,
        &geo,
        4,
        4,
        &line_body,
    )
    .unwrap();
    assert!(ds_geo.is_some_and(|d| d > 0.0));
    let res_geo = finish_zarr_profile(&src, &prof_geo, rs_geo, false, None, None)
        .await
        .unwrap();
    assert_eq!(res_geo["values"].as_array().map(Vec::len), Some(4));
    assert_eq!(res_geo["values"][0][0].as_f64(), Some(1.0));
}

async fn post_samples(
    engine: &Arc<TileEngine>,
    uri: &str,
    body: &'static str,
) -> serde_json::Value {
    use crate::http::test_support::send_req;
    let (status, _, bytes) = send_req(
        engine,
        hyper::Method::POST,
        uri,
        &[("content-type", "application/json")],
        body,
    )
    .await;
    assert_eq!(status, hyper::StatusCode::OK, "{uri} {bytes:?}");
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn analytics_exact_integer_nodata_3142() {
    use serde_json::json;
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let even = 1_u64 << 53;
    for format in [1, 2] {
        let pixels = [even, even + 1]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>();
        let tif = TempTestFile::write_bytes(
            "wide",
            "tif",
            &cogzilla_tiff::fixture::GeoTiffBuilder::new(2, 1)
                .build_raw_ifd(1, 64, format, &pixels),
        );
        let item = TempFile::new_json(&json!({
            "type":"Feature","stac_version":"1.0.0","id":"wide","geometry":null,
            "bbox":[0,0,2,1],"properties":{"datetime":"2024-01-01T00:00:00Z"},"links":[],
            "assets":{"red":{"href":tif.url(),"type":"image/tiff","roles":["data"]}}
        }));
        let mosaic = TempFile::new_json(&json!({
            "mosaicjson":"0.0.3","version":"1.0.0","minzoom":0,"maxzoom":4,
            "quadkey_zoom":0,"bounds":[0,0,2,1],"tiles":{"":[tif.url()]}
        }));
        for (prefix, query) in [
            ("cog", tif.url()),
            ("stac", format!("{}&assets=red", item.url())),
            ("mosaicjson", mosaic.url()),
        ] {
            for (route, body) in [
                ("points", r#"{"coordinates":[[0.5,0.5],[1.5,0.5]]}"#),
                (
                    "profile",
                    r#"{"type":"LineString","coordinates":[[0.5,0.5],[1.5,0.5]]}"#,
                ),
            ] {
                let cases = if prefix == "cog" {
                    [
                        (even + 1, json!([[even], [null]])),
                        (even, json!([[null], [even + 1]])),
                    ]
                } else {
                    [
                        (even + 1, json!([[even as f64], [null]])),
                        (even, json!([[null], [even as f64]])),
                    ]
                };
                for (nd, expected) in cases {
                    let uri = format!(
                        "/{prefix}/{route}?url={query}&nodata={nd}&samples=2&resampling=nearest"
                    );
                    let result = post_samples(&engine, &uri, body).await;
                    assert_eq!(result["values"], expected, "{uri} format={format} {result}");
                }
            }
        }
    }
}

#[tokio::test]
async fn mosaic_empty_bidx_3142() {
    use serde_json::json;
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let mosaic = TempFile::new_json(&json!({
        "mosaicjson":"0.0.3","version":"1.0.0","minzoom":1,"maxzoom":4,
        "quadkey_zoom":1,"bounds":[0,0,2,1],"tiles":{"1":["missing.tif"]}
    }));
    let uri = format!("/mosaicjson/points?url={}&bidx=2&bidx=1", mosaic.url());
    let result = post_samples(&engine, &uri, r#"{"coordinates":[[-10,-10]]}"#).await;
    assert_eq!(result["band_names"], json!(["b2", "b1"]));
    assert_eq!(result["values"], json!([[null, null]]));
}
