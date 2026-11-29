//! End-to-end integration tests for `cogzilla-server bake` (#801) across COG, STAC,
//! STAC-GeoParquet / JSON mosaic, and Zarr pipelines, round-tripping every baked archive through
//! `/pmtiles/*` (#718).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_parquet::compact::{CompactType, CompactWriter};
use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};
use cogzilla_pmtiles::PmTilesHeader;
use cogzilla_server::TileEngine;
use cogzilla_server::bake::{BakeArgs, run_bake};
use cogzilla_server::geotiff::{encode_geotiff_f32, encode_geotiff_rgba};
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use serde_json::{Value, json};

struct TestDir(PathBuf);

impl TestDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "cogzilla_bake_801_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(64 * 1024 * 1024))
}

async fn get_bytes(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Bytes) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, bytes)
}

async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Value) {
    let (st, bytes) = get_bytes(engine, uri).await;
    let val = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (st, val)
}

fn pct_encode_url(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn write_rgba_geotiff(
    path: &Path,
    w: u32,
    h: u32,
    bounds_wgs84: [f64; 4],
    pixel_fn: impl Fn(u32, u32) -> [u8; 4],
) {
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            let px = pixel_fn(x, y);
            rgba[off..off + 4].copy_from_slice(&px);
        }
    }
    let bytes = encode_geotiff_rgba(w, h, &rgba, bounds_wgs84, 4326, true);
    fs::write(path, bytes).unwrap();
}

fn write_f32_geotiff(
    path: &Path,
    w: u32,
    h: u32,
    bounds_wgs84: [f64; 4],
    pixel_fn: impl Fn(u32, u32) -> f32,
) {
    let mut raw = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            raw.extend_from_slice(&pixel_fn(x, y).to_le_bytes());
        }
    }
    let bytes = encode_geotiff_f32(w, h, &Bytes::from(raw), bounds_wgs84, 4326, true);
    fs::write(path, bytes).unwrap();
}

fn write_v3_coord_1d(dir: &Path, name: &str, axis: &str, values: &[f64]) {
    let var_dir = dir.join(name);
    fs::create_dir_all(var_dir.join("c")).unwrap();
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [values.len()],
        "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [values.len()] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": [axis],
        "attributes": { "_ARRAY_DIMENSIONS": [axis] }
    });
    fs::write(var_dir.join("zarr.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    let mut raw = Vec::with_capacity(values.len() * 8);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(var_dir.join("c/0"), raw).unwrap();
}

fn write_v3_array_f32(dir: &Path, name: &str, w: usize, h: usize, values: &[f32]) {
    let var_dir = dir.join(name);
    let chunk_path = var_dir.join("c/0/0");
    fs::create_dir_all(chunk_path.parent().unwrap()).unwrap();
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [h, w],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [h, w] } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["y", "x"],
        "attributes": { "_ARRAY_DIMENSIONS": ["y", "x"] }
    });
    fs::write(var_dir.join("zarr.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(chunk_path, raw).unwrap();
}

fn build_stac_geoparquet(specs: &[([f64; 4], &str)]) -> Vec<u8> {
    let wrap_v1 = |num_values: usize, raw: &[u8], comp: &[u8]| -> (Vec<u8>, usize, usize) {
        let mut hdr = CompactWriter::new();
        let mut last = 0;
        hdr.write_i32_field(&mut last, 1, 0);
        hdr.write_i32_field(&mut last, 2, raw.len() as i32);
        hdr.write_i32_field(&mut last, 3, comp.len() as i32);
        hdr.write_field_hdr(&mut last, 5, CompactType::Struct);
        let mut dh = 0;
        hdr.write_i32_field(&mut dh, 1, num_values as i32);
        hdr.write_i32_field(&mut dh, 2, Encoding::Plain as i32);
        hdr.write_i32_field(&mut dh, 3, Encoding::Rle as i32);
        hdr.write_i32_field(&mut dh, 4, Encoding::Rle as i32);
        hdr.write_stop();
        hdr.write_stop();
        let mut page = hdr.buf;
        page.extend_from_slice(comp);
        let clen = page.len();
        (page, raw.len(), clen)
    };
    let req_f64_page = |vals: &[f64]| {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(vals.len(), &raw, &comp)
    };
    let map_str_page = |entries: &[&[&str]], max_def: u16| {
        let mut reps = Vec::new();
        let mut raw_vals = Vec::new();
        for row_items in entries {
            for (ei, s) in row_items.iter().enumerate() {
                reps.push(if ei == 0 { 0u8 } else { 1u8 });
                raw_vals.extend_from_slice(&(s.len() as u32).to_le_bytes());
                raw_vals.extend_from_slice(s.as_bytes());
            }
        }
        let mut raw = Vec::new();
        let mut rep_bits = 0u8;
        for (i, &r) in reps.iter().enumerate() {
            rep_bits |= (r & 1) << i;
        }
        let rep_rle = [0x03u8, rep_bits];
        raw.extend_from_slice(&(rep_rle.len() as u32).to_le_bytes());
        raw.extend_from_slice(&rep_rle);
        let def_rle = [((reps.len() as u8) << 1), max_def as u8];
        raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
        raw.extend_from_slice(&def_rle);
        raw.extend_from_slice(&raw_vals);
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(reps.len(), &raw, &comp)
    };

    struct ColOut {
        pt: PhysicalType,
        path: Vec<&'static str>,
        off: i64,
        uncomp: usize,
        comp: usize,
        nvals: usize,
        min_v: Option<Vec<u8>>,
        max_v: Option<Vec<u8>>,
    }

    let mut pfile = Vec::from(*PARQUET_MAGIC);
    let mut all_rg_cols: Vec<Vec<ColOut>> = Vec::with_capacity(specs.len());
    let mut overall_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];

    for (bb, visual_href) in specs {
        overall_bbox[0] = overall_bbox[0].min(bb[0]);
        overall_bbox[1] = overall_bbox[1].min(bb[1]);
        overall_bbox[2] = overall_bbox[2].max(bb[2]);
        overall_bbox[3] = overall_bbox[3].max(bb[3]);
        let mut cols = Vec::new();
        for (name, val) in [("xmin", bb[0]), ("ymin", bb[1]), ("xmax", bb[2]), ("ymax", bb[3])] {
            let off = pfile.len() as i64;
            let (pg, u, c) = req_f64_page(&[val]);
            pfile.extend_from_slice(&pg);
            cols.push(ColOut {
                pt: PhysicalType::Double,
                path: vec!["bbox", name],
                off,
                uncomp: u,
                comp: c,
                nvals: 1,
                min_v: Some(val.to_le_bytes().to_vec()),
                max_v: Some(val.to_le_bytes().to_vec()),
            });
        }
        let assets = ["visual"];
        let hrefs = [*visual_href];
        let koff = pfile.len() as i64;
        let (kpg, ku, kc) = map_str_page(&[&assets], 2);
        pfile.extend_from_slice(&kpg);
        cols.push(ColOut {
            pt: PhysicalType::ByteArray,
            path: vec!["assets", "key_value", "key"],
            off: koff,
            uncomp: ku,
            comp: kc,
            nvals: 1,
            min_v: None,
            max_v: None,
        });
        let hoff = pfile.len() as i64;
        let (hpg, hu, hc) = map_str_page(&[&hrefs], 3);
        pfile.extend_from_slice(&hpg);
        cols.push(ColOut {
            pt: PhysicalType::ByteArray,
            path: vec!["assets", "key_value", "value", "href"],
            off: hoff,
            uncomp: hu,
            comp: hc,
            nvals: 1,
            min_v: None,
            max_v: None,
        });
        all_rg_cols.push(cols);
    }

    let mut fmd = CompactWriter::new();
    let mut fl = 0;
    fmd.write_i32_field(&mut fl, 1, 2);
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 11);
    let write_group = |w: &mut CompactWriter, name: &str, rep: Repetition, kids: i32| {
        let mut l = 0;
        w.write_i32_field(&mut l, 3, rep as i32);
        w.write_str_field(&mut l, 4, name);
        w.write_i32_field(&mut l, 5, kids);
        w.write_stop();
    };
    let write_leaf = |w: &mut CompactWriter, name: &str, pt: PhysicalType, rep: Repetition| {
        let mut l = 0;
        w.write_i32_field(&mut l, 1, pt as i32);
        w.write_i32_field(&mut l, 3, rep as i32);
        w.write_str_field(&mut l, 4, name);
        w.write_stop();
    };
    write_group(&mut fmd, "schema", Repetition::Required, 2);
    write_group(&mut fmd, "bbox", Repetition::Required, 4);
    write_leaf(&mut fmd, "xmin", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "ymin", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "xmax", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "ymax", PhysicalType::Double, Repetition::Required);
    write_group(&mut fmd, "assets", Repetition::Optional, 1);
    write_group(&mut fmd, "key_value", Repetition::Repeated, 2);
    write_leaf(&mut fmd, "key", PhysicalType::ByteArray, Repetition::Required);
    write_group(&mut fmd, "value", Repetition::Optional, 1);
    write_leaf(&mut fmd, "href", PhysicalType::ByteArray, Repetition::Required);

    fmd.write_i64_field(&mut fl, 3, specs.len() as i64);
    fmd.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd.write_list_header(CompactType::Struct, all_rg_cols.len());
    for rg_cols in &all_rg_cols {
        let mut rl = 0;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rg_cols.len());
        for c in rg_cols {
            let mut cc = 0;
            fmd.write_i64_field(&mut cc, 2, c.off);
            fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
            let mut cm = 0;
            fmd.write_i32_field(&mut cm, 1, c.pt as i32);
            fmd.write_field_hdr(&mut cm, 2, CompactType::List);
            fmd.write_list_header(CompactType::I32, 1);
            fmd.write_i32(Encoding::Plain as i32);
            fmd.write_field_hdr(&mut cm, 3, CompactType::List);
            fmd.write_list_header(CompactType::Binary, c.path.len());
            for seg in &c.path {
                fmd.write_binary(seg.as_bytes());
            }
            fmd.write_i32_field(&mut cm, 4, CompressionCodec::Zstd as i32);
            fmd.write_i64_field(&mut cm, 5, c.nvals as i64);
            fmd.write_i64_field(&mut cm, 6, c.uncomp as i64);
            fmd.write_i64_field(&mut cm, 7, c.comp as i64);
            fmd.write_i64_field(&mut cm, 9, c.off);
            if let (Some(mn), Some(mx)) = (&c.min_v, &c.max_v) {
                fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
                let mut st = 0;
                fmd.write_binary_field(&mut st, 5, mx);
                fmd.write_binary_field(&mut st, 6, mn);
                fmd.write_stop();
            }
            fmd.write_stop();
            fmd.write_stop();
        }
        fmd.write_i64_field(&mut rl, 2, 128);
        fmd.write_i64_field(&mut rl, 3, 1);
        fmd.write_stop();
    }
    let geo_json = json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Polygon"],
                "crs": { "id": { "authority": "OGC", "code": "CRS84" }, "name": "WGS 84 (CRS84)" },
                "bbox": overall_bbox
            }
        }
    });
    fmd.write_field_hdr(&mut fl, 5, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 1);
    let mut kl = 0;
    fmd.write_str_field(&mut kl, 1, "geo");
    fmd.write_str_field(&mut kl, 2, &geo_json.to_string());
    fmd.write_stop();
    fmd.write_stop();

    pfile.extend_from_slice(&fmd.buf);
    pfile.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
    pfile.extend_from_slice(PARQUET_MAGIC);
    pfile
}

fn lonlat_to_xyz(lon: f64, lat: f64, z: u8) -> (u32, u32) {
    let n = (1u64 << z) as f64;
    let x = (((lon + 180.0) / 360.0) * n).floor().clamp(0.0, n - 1.0) as u32;
    let lat_rad = lat.to_radians();
    let y = (((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0) * n)
        .floor()
        .clamp(0.0, n - 1.0) as u32;
    (x, y)
}

#[tokio::test]
async fn bake_cog_rgb_webp_and_jpeg_skips_sparse_holes_and_roundtrips_via_pmtiles() {
    let td = TestDir::new("cog_rgb");
    let tif_path = td.path().join("half_empty.tif");
    // Bounds [0.0, 0.0, 20.0, 20.0]; left half valid RGB, right half alpha=0 (transparent).
    write_rgba_geotiff(&tif_path, 64, 64, [0.0, 0.0, 20.0, 20.0], |x, y| {
        if x < 32 {
            [(x * 4) as u8, (y * 4) as u8, 180, 255]
        } else {
            [0, 0, 0, 0]
        }
    });

    // 1. Dry-run verifies subtree pruning without writing output file.
    let dry_out = td.path().join("dry.pmtiles");
    let dry_report = run_bake(BakeArgs {
        urls: vec![tif_path.to_string_lossy().into_owned()],
        output: Some(dry_out.clone()),
        zooms: Some("0..5".into()),
        quiet: true,
        dry_run: true,
        ..Default::default()
    })
    .await
    .unwrap();
    assert!(dry_report.dry_run);
    assert!(!dry_out.exists());
    assert!(dry_report.pruned_tiles > 0);
    assert!(dry_report.candidate_tiles > 0);

    // 2. Bake WebP and JPEG archives; verify transparent right-half tiles are omitted as sparse holes!
    for (fmt, ext, expected_ct) in [("webp", "webp", "image/webp"), ("jpeg", "jpg", "image/jpeg")] {
        let out_pm = td.path().join(format!("rgb_{fmt}.pmtiles"));
        let report = run_bake(BakeArgs {
            urls: vec![tif_path.to_string_lossy().into_owned()],
            output: Some(out_pm.clone()),
            zooms: Some("3..5".into()),
            format: fmt.into(),
            quality: Some(85),
            quiet: true,
            ..Default::default()
        })
        .await
        .unwrap();
        assert!(!report.dry_run);
        assert!(report.skipped_empty_tiles > 0, "expected empty right-half tiles skipped for {fmt}");
        assert!(report.rendered_tiles > 0);

        let raw_bytes = fs::read(&out_pm).unwrap();
        let hdr = PmTilesHeader::parse(&raw_bytes).unwrap();
        assert_eq!(hdr.min_zoom, 3);
        assert_eq!(hdr.max_zoom, 5);

        let engine = test_engine();
        let url_q = pct_encode_url(&out_pm.to_string_lossy());
        let (st_info, info) = get_json(&engine, &format!("/pmtiles/info?url={url_q}")).await;
        assert_eq!(st_info, StatusCode::OK);
        assert_eq!(info["minzoom"], 3);
        assert_eq!(info["maxzoom"], 5);

        let (st_tj, tj) = get_json(&engine, &format!("/pmtiles/tilejson.json?url={url_q}")).await;
        assert_eq!(st_tj, StatusCode::OK);
        assert_eq!(tj["tilejson"], "3.0.0");

        // Tile inside left half (lon=5.0, lat=10.0) at z=5 must exist (200 OK, passthrough-compatible).
        let (tx, ty) = lonlat_to_xyz(5.0, 10.0, 5);
        let (st_ok, tile_bytes) = get_bytes(
            &engine,
            &format!("/pmtiles/tiles/5/{tx}/{ty}.{ext}?url={url_q}"),
        )
        .await;
        assert_eq!(st_ok, StatusCode::OK, "expected {expected_ct} tile for {fmt}");
        assert!(!tile_bytes.is_empty());

        // Tile strictly in transparent right half (lon=18.0, lat=10.0) at z=5 must be 204 No Content hole!
        let (hx, hy) = lonlat_to_xyz(18.0, 10.0, 5);
        let (st_hole, _) = get_bytes(
            &engine,
            &format!("/pmtiles/tiles/5/{hx}/{hy}.{ext}?url={url_q}"),
        )
        .await;
        assert_eq!(st_hole, StatusCode::NO_CONTENT, "expected 204 hole for {fmt} on transparent region");

        // Out-of-bounds tile returns 404.
        let (ox, oy) = lonlat_to_xyz(-100.0, -40.0, 5);
        let (st_oob, _) = get_bytes(
            &engine,
            &format!("/pmtiles/tiles/5/{ox}/{oy}.{ext}?url={url_q}"),
        )
        .await;
        assert_eq!(st_oob, StatusCode::NOT_FOUND);
    }
}

#[tokio::test]
async fn bake_cog_dem_terrarium_and_shaded_relief_roundtrips_via_pmtiles_and_point() {
    let td = TestDir::new("cog_dem");
    let dem_path = td.path().join("dem.tif");
    // Sloped DEM over [10.0, 10.0, 14.0, 14.0] with elevation 500..=1500 m.
    write_f32_geotiff(&dem_path, 64, 64, [10.0, 10.0, 14.0, 14.0], |x, y| {
        500.0 + (x as f32) * 10.0 + (y as f32) * 5.0
    });

    // 1. Terrarium archive -> `/pmtiles/*` info, dynamic `?algorithm=hillshade`, and `/pmtiles/point`
    let terr_pm = td.path().join("dem_terrarium.pmtiles");
    let terr_report = run_bake(BakeArgs {
        urls: vec![dem_path.to_string_lossy().into_owned()],
        output: Some(terr_pm.clone()),
        zooms: Some("6..8".into()),
        format: "png".into(),
        algorithm: Some("terrarium".into()),
        quiet: true,
        ..Default::default()
    })
    .await
    .unwrap();
    assert!(terr_report.rendered_tiles > 0);

    let engine = test_engine();
    let url_q = pct_encode_url(&terr_pm.to_string_lossy());
    let (st_info, info) = get_json(&engine, &format!("/pmtiles/info?url={url_q}")).await;
    assert_eq!(st_info, StatusCode::OK);
    assert_eq!(info["terrain_encoding"], "terrarium");

    let (tx, ty) = lonlat_to_xyz(12.0, 12.0, 8);
    let (st_raw, raw_png) = get_bytes(&engine, &format!("/pmtiles/tiles/8/{tx}/{ty}.png?url={url_q}")).await;
    assert_eq!(st_raw, StatusCode::OK);
    assert_eq!(&raw_png[0..4], b"\x89PNG");

    let (st_hs, hs_png) = get_bytes(
        &engine,
        &format!("/pmtiles/tiles/8/{tx}/{ty}.png?url={url_q}&algorithm=hillshade"),
    )
    .await;
    assert_eq!(st_hs, StatusCode::OK);
    assert_eq!(&hs_png[0..4], b"\x89PNG");
    assert_ne!(raw_png, hs_png);

    let (st_pt, pt_json) = get_json(&engine, &format!("/pmtiles/point/12.0,12.0?url={url_q}")).await;
    assert_eq!(st_pt, StatusCode::OK);
    let elev = pt_json["values"][0].as_f64().unwrap();
    assert!(
        (elev - 980.0).abs() < 40.0,
        "expected Terrarium point elevation near ~980 m, got {elev}"
    );

    // 2. Shaded relief WebP archive -> `/pmtiles/*`
    let sr_pm = td.path().join("dem_shaded_relief.pmtiles");
    let sr_report = run_bake(BakeArgs {
        urls: vec![dem_path.to_string_lossy().into_owned()],
        output: Some(sr_pm.clone()),
        zooms: Some("6..8".into()),
        format: "webp".into(),
        algorithm: Some("shaded_relief".into()),
        colormap: Some("terrain".into()),
        rescale: vec!["500,1500".into()],
        quiet: true,
        ..Default::default()
    })
    .await
    .unwrap();
    assert!(sr_report.rendered_tiles > 0);
    let sr_url_q = pct_encode_url(&sr_pm.to_string_lossy());
    let (st_sr, sr_webp) = get_bytes(&engine, &format!("/pmtiles/tiles/8/{tx}/{ty}.webp?url={sr_url_q}")).await;
    assert_eq!(st_sr, StatusCode::OK);
    assert_eq!(&sr_webp[0..4], b"RIFF");
}

#[tokio::test]
async fn bake_cog_constant_region_deduplicates_tiles_and_uses_batch_fast_path() {
    let td = TestDir::new("cog_dedup");
    let flat_tif = td.path().join("flat.tif");
    // Large constant value across [0.0, 0.0, 45.0, 45.0] -> all interior z=6 tiles are identical!
    write_f32_geotiff(&flat_tif, 64, 64, [0.0, 0.0, 45.0, 45.0], |_, _| 42.0);

    let out_pm = td.path().join("flat_dedup.pmtiles");
    let report = run_bake(BakeArgs {
        urls: vec![flat_tif.to_string_lossy().into_owned()],
        output: Some(out_pm.clone()),
        zooms: Some("6..6".into()),
        format: "png".into(),
        bidx: vec!["1".into()],
        rescale: vec!["0,100".into()],
        colormap: Some("viridis".into()),
        quiet: true,
        ..Default::default()
    })
    .await
    .unwrap();

    assert!(report.rendered_tiles > 10);
    assert!(
        report.writer_stats.deduplicated_tiles > 0,
        "expected constant interior tiles to deduplicate"
    );
    assert!(
        report.writer_stats.tile_contents_count < report.rendered_tiles,
        "unique stored payloads ({}) should be far fewer than addressed tiles ({})",
        report.writer_stats.tile_contents_count,
        report.rendered_tiles
    );
    let hdr = report.header.unwrap();
    assert!(hdr.tile_entries_count < hdr.addressed_tiles_count);
}

#[tokio::test]
async fn bake_stac_item_expression_roundtrips_via_pmtiles() {
    let td = TestDir::new("stac");
    let red_tif = td.path().join("red.tif");
    let nir_tif = td.path().join("nir.tif");
    let bounds = [20.0, 20.0, 24.0, 24.0];
    write_f32_geotiff(&red_tif, 32, 32, bounds, |_, _| 100.0);
    write_f32_geotiff(&nir_tif, 32, 32, bounds, |x, _| 150.0 + (x as f32) * 5.0);

    let stac_path = td.path().join("item.json");
    let item = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "synthetic-ndvi-item",
        "bbox": bounds,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[20.0, 20.0], [24.0, 20.0], [24.0, 24.0], [20.0, 24.0], [20.0, 20.0]]]
        },
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "red": { "href": red_tif.to_string_lossy(), "type": "image/tiff; application=geotiff" },
            "nir": { "href": nir_tif.to_string_lossy(), "type": "image/tiff; application=geotiff" }
        }
    });
    fs::write(&stac_path, serde_json::to_vec_pretty(&item).unwrap()).unwrap();

    let out_pm = td.path().join("stac_ndvi.pmtiles");
    let report = run_bake(BakeArgs {
        stac: Some(stac_path.to_string_lossy().into_owned()),
        assets: vec!["red,nir".into()],
        expression: Some("(b2-b1)/(b2+b1)".into()),
        rescale: vec!["-1,1".into()],
        colormap: Some("viridis".into()),
        zooms: Some("6..8".into()),
        format: "png".into(),
        output: Some(out_pm.clone()),
        quiet: true,
        ..Default::default()
    })
    .await
    .unwrap();
    assert!(report.rendered_tiles > 0);

    let engine = test_engine();
    let url_q = pct_encode_url(&out_pm.to_string_lossy());
    let (st_info, info) = get_json(&engine, &format!("/pmtiles/info?url={url_q}")).await;
    assert_eq!(st_info, StatusCode::OK);
    assert_eq!(info["metadata"]["name"], "synthetic-ndvi-item");

    let (tx, ty) = lonlat_to_xyz(22.0, 22.0, 8);
    let (st_t, tile) = get_bytes(&engine, &format!("/pmtiles/tiles/8/{tx}/{ty}.png?url={url_q}")).await;
    assert_eq!(st_t, StatusCode::OK);
    assert_eq!(&tile[0..4], b"\x89PNG");
}

#[tokio::test]
async fn bake_geoparquet_mosaic_and_json_mosaic_roundtrip_via_pmtiles() {
    let td = TestDir::new("mosaic");
    let left_tif = td.path().join("left.tif");
    let right_tif = td.path().join("right.tif");
    let bb_left = [-10.0, 10.0, -6.0, 14.0];
    let bb_right = [6.0, 10.0, 10.0, 14.0];
    write_rgba_geotiff(&left_tif, 32, 32, bb_left, |_, _| [220, 40, 40, 255]);
    write_rgba_geotiff(&right_tif, 32, 32, bb_right, |_, _| [40, 40, 220, 255]);

    // 1. STAC-GeoParquet mosaic catalog
    let pq_path = td.path().join("catalog.parquet");
    let pq_bytes = build_stac_geoparquet(&[
        (bb_left, &left_tif.to_string_lossy()),
        (bb_right, &right_tif.to_string_lossy()),
    ]);
    fs::write(&pq_path, pq_bytes).unwrap();

    let pq_pm = td.path().join("geoparquet_mosaic.pmtiles");
    let pq_report = run_bake(BakeArgs {
        mosaic: Some(format!("my_mosaic={}", pq_path.display())),
        output: Some(pq_pm.clone()),
        zooms: Some("5..7".into()),
        format: "webp".into(),
        quiet: true,
        ..Default::default()
    })
    .await
    .unwrap();
    assert!(pq_report.rendered_tiles > 0);
    assert!(pq_report.skipped_empty_tiles > 0, "gap between left/right scenes should be skipped");

    let engine = test_engine();
    let url_q = pct_encode_url(&pq_pm.to_string_lossy());
    let (lx, ly) = lonlat_to_xyz(-8.0, 12.0, 7);
    let (st_l, left_webp) = get_bytes(&engine, &format!("/pmtiles/tiles/7/{lx}/{ly}.webp?url={url_q}")).await;
    assert_eq!(st_l, StatusCode::OK);
    assert_eq!(&left_webp[0..4], b"RIFF");

    // Gap at lon=0.0, lat=12.0 must be a 204 sparse hole!
    let (gx, gy) = lonlat_to_xyz(0.0, 12.0, 7);
    let (st_gap, _) = get_bytes(&engine, &format!("/pmtiles/tiles/7/{gx}/{gy}.webp?url={url_q}")).await;
    assert_eq!(st_gap, StatusCode::NO_CONTENT);

    // 2. STAC FeatureCollection JSON mosaic catalog
    let json_cat = td.path().join("catalog.json");
    let fc = json!({
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "bbox": bb_left,
                "assets": { "visual": { "href": left_tif.to_string_lossy() } }
            },
            {
                "type": "Feature",
                "bbox": bb_right,
                "assets": { "visual": { "href": right_tif.to_string_lossy() } }
            }
        ]
    });
    fs::write(&json_cat, serde_json::to_vec_pretty(&fc).unwrap()).unwrap();
    let json_pm = td.path().join("json_mosaic.pmtiles");
    let json_report = run_bake(BakeArgs {
        mosaic: Some(json_cat.to_string_lossy().into_owned()),
        output: Some(json_pm.clone()),
        zooms: Some("6..7".into()),
        format: "png".into(),
        quiet: true,
        ..Default::default()
    })
    .await
    .unwrap();
    assert!(json_report.rendered_tiles > 0);
}

#[tokio::test]
async fn bake_zarr_v3_terrarium_and_colormap_roundtrips_via_pmtiles() {
    let td = TestDir::new("zarr");
    let store_dir = td.path().join("dem.zarr");
    fs::create_dir_all(&store_dir).unwrap();
    let root_meta = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": { "crs": "EPSG:4326" }
    });
    fs::write(store_dir.join("zarr.json"), serde_json::to_vec_pretty(&root_meta).unwrap()).unwrap();

    // 32x32 grid over [30.0..=34.0] lon x [30.0..=34.0] lat (top-to-bottom).
    let w = 32usize;
    let h = 32usize;
    let xs: Vec<f64> = (0..w).map(|i| 30.0 + (i as f64) * (4.0 / (w - 1) as f64)).collect();
    let ys: Vec<f64> = (0..h).map(|j| 34.0 - (j as f64) * (4.0 / (h - 1) as f64)).collect();
    write_v3_coord_1d(&store_dir, "x", "x", &xs);
    write_v3_coord_1d(&store_dir, "y", "y", &ys);
    let mut vals = Vec::with_capacity(w * h);
    for r in 0..h {
        for c in 0..w {
            vals.push(200.0 + (r as f32) * 15.0 + (c as f32) * 10.0);
        }
    }
    write_v3_array_f32(&store_dir, "elev", w, h, &vals);

    // 1. Zarr -> Terrarium PMTiles
    let zarr_pm = td.path().join("zarr_terrarium.pmtiles");
    let z_report = run_bake(BakeArgs {
        zarr: Some(store_dir.to_string_lossy().into_owned()),
        variable: Some("elev".into()),
        algorithm: Some("terrarium".into()),
        zooms: Some("6..8".into()),
        format: "png".into(),
        output: Some(zarr_pm.clone()),
        quiet: true,
        ..Default::default()
    })
    .await
    .unwrap();
    assert!(z_report.rendered_tiles > 0);

    let engine = test_engine();
    let url_q = pct_encode_url(&zarr_pm.to_string_lossy());
    let (st_info, info) = get_json(&engine, &format!("/pmtiles/info?url={url_q}")).await;
    assert_eq!(st_info, StatusCode::OK);
    assert_eq!(info["terrain_encoding"], "terrarium");

    let (tx, ty) = lonlat_to_xyz(32.0, 32.0, 8);
    let (st_t, tile) = get_bytes(&engine, &format!("/pmtiles/tiles/8/{tx}/{ty}.png?url={url_q}")).await;
    assert_eq!(st_t, StatusCode::OK);
    assert_eq!(&tile[0..4], b"\x89PNG");

    let (st_pt, pt) = get_json(&engine, &format!("/pmtiles/point/32.0,32.0?url={url_q}")).await;
    assert_eq!(st_pt, StatusCode::OK);
    let elev = pt["values"][0].as_f64().unwrap();
    assert!((elev - 600.0).abs() < 60.0, "expected Zarr Terrarium ~600m, got {elev}");

    // 2. Zarr -> auto rescale + colormap WebP PMTiles
    let zarr_cmap_pm = td.path().join("zarr_viridis.pmtiles");
    let z_cmap_report = run_bake(BakeArgs {
        zarr: Some(store_dir.to_string_lossy().into_owned()),
        variable: Some("elev".into()),
        rescale: vec!["auto".into()],
        colormap: Some("viridis".into()),
        zooms: Some("6..7".into()),
        format: "webp".into(),
        output: Some(zarr_cmap_pm.clone()),
        quiet: true,
        ..Default::default()
    })
    .await
    .unwrap();
    assert!(z_cmap_report.rendered_tiles > 0);
}
