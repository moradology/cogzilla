#![cfg(test)]
//! Unit tests for virtual Zarr, Kerchunk JSON, and Kerchunk Parquet HTTP serving.

use super::tests::{spawn_mock_http_server, zarr_get, zarr_req};
use super::*;
use crate::engine::TileEngine;
use cogzilla_tiler::deps::zarr::hdf5_fletcher32;
use cogzilla_tiler::deps::zarr::hierarchy::BoxFuture;
use hyper::{Method, StatusCode};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

fn fletcher_bytes(vals: &[f32]) -> Vec<u8> {
    let mut b: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    b.extend_from_slice(&hdf5_fletcher32(&b).to_le_bytes());
    b
}

fn fletcher_zlib(vals: &[f32]) -> Vec<u8> {
    cogzilla_tiler::deps::codec::compress_zlib(&fletcher_bytes(vals)).unwrap()
}

fn lat_lon_32() -> (Vec<u8>, Vec<u8>) {
    let lat = (0..32).map(|r| 31.0f64 - (r as f64) * 2.0).flat_map(f64::to_le_bytes).collect();
    let lon = (0..32).map(|c| -31.0f64 + (c as f64) * 2.0).flat_map(f64::to_le_bytes).collect();
    (lat, lon)
}

fn b64(data: &[u8]) -> String {
    const TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for ch in data.chunks(3) {
        let n = ((ch[0] as usize) << 16) | ((*ch.get(1).unwrap_or(&0) as usize) << 8) | (*ch.get(2).unwrap_or(&0) as usize);
        out.push(TAB[(n >> 18) & 63] as char);
        out.push(TAB[(n >> 12) & 63] as char);
        out.push(if ch.len() > 1 { TAB[(n >> 6) & 63] as char } else { '=' });
        out.push(if ch.len() > 2 { TAB[n & 63] as char } else { '=' });
    }
    out
}

#[tokio::test]
async fn virtual_zarr_coalesces_adjacent_http_byteranges_under_default_config_and_blocks_file_pivot() {
    use cogzilla_tiler::deps::zarr::{
        ArrayMeta, ChunkKeyEncoding, ChunkLocation, CodecSpec, Endianness,
        VirtualChunkResolver, VirtualZarrStore, ZarrError, ZarrStore, ZarrVersion, read_chunk_window,
    };

    let c0 = fletcher_bytes(&[11.0, 22.0, 33.0, 44.0]);
    let c1 = fletcher_bytes(&[55.0, 66.0, 77.0, 88.0]);
    let blob = [c0.as_slice(), c1.as_slice()].concat();

    let range_requests = Arc::new(AtomicU64::new(0));
    let rr = Arc::clone(&range_requests);
    let (addr, _, srv) = spawn_mock_http_server(
        move |_| HashMap::from([("/granule.nc".into(), blob)]),
        None,
        move |_, _, rng| {
            if rng.is_some() { rr.fetch_add(1, Ordering::Relaxed); }
        },
    )
    .await;

    struct RemoteResolver { data_uri: Arc<str>, c0_len: u64, c1_len: u64 }
    impl VirtualChunkResolver for RemoteResolver {
        fn resolve_chunk<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
            let loc = match key {
                "t/0.0" => Some(ChunkLocation::ByteRange { uri: Arc::clone(&self.data_uri), offset: 0, length: self.c0_len }),
                "t/0.1" => Some(ChunkLocation::ByteRange { uri: Arc::clone(&self.data_uri), offset: self.c0_len, length: self.c1_len }),
                "t/evil" => Some(ChunkLocation::ByteRange { uri: Arc::from("file:///etc/passwd"), offset: 0, length: 16 }),
                _ => None,
            };
            Box::pin(async move { Ok(loc) })
        }
    }

    let io = Arc::new(cogzilla_tiler::deps::io::CogStore::new(8 * 1024 * 1024));
    let caches = Arc::new(cogzilla_tiler::zarr::ZarrCaches::new());
    let server_store = ServerZarrStore::from_url(&format!("http://{addr}/manifest.json"), io, caches).unwrap();
    let vstore = VirtualZarrStore::new(
        server_store,
        RemoteResolver { data_uri: Arc::from(format!("http://{addr}/granule.nc")), c0_len: c0.len() as u64, c1_len: c1.len() as u64 },
        true,
    );
    let meta = ArrayMeta {
        version: ZarrVersion::V2, shape: vec![2, 4], chunk_shape: vec![2, 2],
        dtype: cogzilla_tiler::deps::raster::SampleType::Float32, string_dtype: None, endianness: Endianness::Little,
        fill_value: None, codecs: vec![CodecSpec { name: "fletcher32".into(), configuration: Value::Null }],
            fill_value_typed: None,
        chunk_key: ChunkKeyEncoding::V2 { separator: '.' }, dimension_names: None,
        attributes: std::collections::BTreeMap::new(),
        unreadable: None,
        cf_unsigned: false,
    };

    let blocks = read_chunk_window(&vstore, "t", &meta, 0, 0, 4, 2).await.unwrap();
    assert_eq!(blocks.blocks.len(), 2);
    assert_eq!(blocks.blocks[0].as_ref().unwrap().data.get_f32(0), 11.0);
    assert_eq!(blocks.blocks[1].as_ref().unwrap().data.get_f32(3), 88.0);
    assert_eq!(range_requests.load(Ordering::Relaxed), 1, "adjacent ByteRange chunks must coalesce into 1 Range GET");

    // Remote->local SSRF pivot must return 403 even when COGZILLA_ALLOWED_URL_PREFIXES is unset.
    for evil in ["file:///etc/passwd", "/etc/passwd"] {
        let err = vstore.get_external_ranges(evil, &[(0, 16)]).await.unwrap_err();
        assert_eq!(classify_zarr_error(&err).status(), StatusCode::FORBIDDEN, "{evil}");
    }
    srv.abort();
}

#[tokio::test]
async fn kerchunk_json_serves_info_tiles_point_with_fletcher32_and_range_coalescing() {
    let mut quads = [Vec::with_capacity(256), Vec::with_capacity(256), Vec::with_capacity(256), Vec::with_capacity(256)];
    for r in 0..32usize {
        for c in 0..32usize {
            let (x, y) = (c as f32 / 31.0, r as f32 / 31.0);
            let v = 10.0 + 70.0 * (0.5 + 0.5 * ((x * 4.5).sin() * (y * 3.8).cos())) + 20.0 * (1.0 - y);
            quads[(usize::from(r >= 16) << 1) | usize::from(c >= 16)].push(v);
        }
    }
    quads[1][15 * 16] = 35.0; // Known sample at (lon=1.0, lat=1.0)
    let [c0, c1, c2_inline, c3_whole] = quads.each_ref().map(|q| fletcher_zlib(q));
    let nc_blob = [c0.as_slice(), c1.as_slice()].concat();
    let (lat_bytes, lon_bytes) = lat_lon_32();

    let (manifest_gets, granule_range_gets) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let (mg, gr) = (Arc::clone(&manifest_gets), Arc::clone(&granule_range_gets));
    let (addr, _, srv) = spawn_mock_http_server(
        move |addr| {
            let manifest = serde_json::json!({
                "version": 1,
                "templates": { "cdn": format!("http://{addr}/netcdf") },
                "refs": {
                    ".zgroup": r#"{"zarr_format":2}"#,
                    "lat/.zarray": r#"{"zarr_format":2,"shape":[32],"chunks":[32],"dtype":"<f8","fill_value":null,"order":"C","compressor":null}"#,
                    "lat/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lat"],"units":"degrees_north"}"#,
                    "lat/0": format!("base64:{}", b64(&lat_bytes)),
                    "lon/.zarray": r#"{"zarr_format":2,"shape":[32],"chunks":[32],"dtype":"<f8","fill_value":null,"order":"C","compressor":null}"#,
                    "lon/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lon"],"units":"degrees_east"}"#,
                    "lon/0": format!("base64:{}", b64(&lon_bytes)),
                    "temp/.zarray": r#"{"zarr_format":2,"shape":[32,32],"chunks":[16,16],"dtype":"<f4","fill_value":"NaN","order":"C","dimension_separator":".","filters":[{"id":"fletcher32"}],"compressor":{"id":"zlib","level":6}}"#,
                    "temp/.zattrs": r#"{"_ARRAY_DIMENSIONS":["lat","lon"],"units":"K"}"#,
                    "temp/0.0": ["{{cdn}}/granule.nc", 0, c0.len()],
                    "temp/0.1": ["{{cdn}}/granule.nc", c0.len(), c1.len()],
                    "temp/1.0": format!("base64:{}", b64(&c2_inline)),
                    "temp/1.1": ["./whole_c3.bin"]
                }
            });
            HashMap::from([
                ("/refs.json".into(), serde_json::to_vec(&manifest).unwrap()),
                ("/netcdf/granule.nc".into(), nc_blob),
                ("/whole_c3.bin".into(), c3_whole),
            ])
        },
        Some("kc-v1"),
        move |method, path, rng| {
            if path == "/refs.json" && method == "GET" { mg.fetch_add(1, Ordering::Relaxed); }
            if path == "/netcdf/granule.nc" && rng.is_some() { gr.fetch_add(1, Ordering::Relaxed); }
        },
    )
    .await;

    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let manifest_url = format!("http://{addr}/refs.json");

    // 1) /zarr/info (cold open parses refs.json once)
    let (st, _, info_b) = zarr_get(&engine, &format!("/zarr/info?url={manifest_url}&variable=temp")).await;
    assert_eq!(st, StatusCode::OK);
    let info_json: Value = serde_json::from_slice(&info_b).unwrap();
    assert_eq!((&info_json["width"], &info_json["height"], &info_json["dtype"]), (&json!(32), &json!(32), &json!("float32")));

    // 2) preview hits ZarrHierarchyCache (0 manifest re-GETs) and coalesces [c0, c1] into 1 Range GET
    let (st, _, tile_b) = zarr_get(&engine, &format!("/zarr/preview/256x256.png?url={manifest_url}&variable=temp&colormap=viridis&rescale=0,100")).await;
    assert_eq!(st, StatusCode::OK);
    assert!(tile_b.starts_with(b"\x89PNG\r\n\x1a\n"), "valid PNG preview");
    if let Ok(demo_path) = std::env::var("COGZILLA_WRITE_KERCHUNK_PREVIEW") {
        let _ = std::fs::write(demo_path, &tile_b);
    }

    // 3) /zarr/point/1.0,1.0 -> reads pixel temp[lat=1.0, lon=1.0] = 35.0
    let (st, _, pt_b) = zarr_get(&engine, &format!("/zarr/point/1.0,1.0?url={manifest_url}&variable=temp")).await;
    assert_eq!(st, StatusCode::OK);
    let pt_json: Value = serde_json::from_slice(&pt_b).unwrap();
    assert_eq!(pt_json["values"][0], json!(35.0));

    // 4) Focal operators on /zarr/bbox + 400 rejection on /zarr/{point,points,profile}
    let (st, _, zb_b) = zarr_get(&engine, &format!("/zarr/bbox/-1.0,-1.0,1.0,1.0/16x16.npy?url={manifest_url}&variable=temp&expression=focal_max(b1,2)&return_mask=false")).await;
    assert_eq!(st, StatusCode::OK);
    let zb_hdr = usize::from(u16::from_le_bytes([zb_b[8], zb_b[9]]));
    assert_eq!(zb_b.len() - (10 + zb_hdr), 16 * 16 * 4);

    for (method, uri, body) in [
        (Method::GET, format!("/zarr/point/1.0,1.0?url={manifest_url}&variable=temp&expression=focal_max(b1,2)"), ""),
        (Method::POST, format!("/zarr/points?url={manifest_url}&variable=temp&expression=focal_mean(b1,2)"), r#"{"type":"Point","coordinates":[1.0,1.0]}"#),
        (Method::POST, format!("/zarr/profile?url={manifest_url}&variable=temp&expression=grad(b1)"), r#"{"type":"LineString","coordinates":[[0.0,0.0],[1.0,1.0]]}"#),
    ] {
        let hdr = (!body.is_empty()).then_some(("content-type", "application/json"));
        let (st, _, _) = zarr_req(&engine, method, &uri, hdr, Bytes::from(body)).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{uri}");
    }

    assert_eq!(manifest_gets.load(Ordering::Relaxed), 1, "refs.json must be downloaded only once");
    assert_eq!(granule_range_gets.load(Ordering::Relaxed), 1, "adjacent granule.nc chunks must coalesce into 1 Range GET");
    srv.abort();
}

#[tokio::test]
async fn kerchunk_parquet_serves_info_preview_and_coalesces_single_rowgroup() {
    use cogzilla_parquet::compact::{CompactType, CompactWriter};
    use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};

    fn wrap_v1(num_values: usize, raw: &[u8], comp: &[u8]) -> (Vec<u8>, usize, usize) {
        let mut hdr = CompactWriter::new();
        let (mut last, mut dh) = (0, 0);
        hdr.write_i32_field(&mut last, 1, 0);
        hdr.write_i32_field(&mut last, 2, raw.len() as i32);
        hdr.write_i32_field(&mut last, 3, comp.len() as i32);
        hdr.write_field_hdr(&mut last, 5, CompactType::Struct);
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
    }
    fn opt_bytes(vals: &[Option<&[u8]>]) -> (Vec<u8>, usize, usize) {
        let bits = vals.iter().enumerate().fold(0u8, |b, (i, v)| b | (u8::from(v.is_some()) << i));
        let mut raw = vec![2, 0, 0, 0, 0x03, bits];
        for v in vals.iter().flatten() {
            raw.extend_from_slice(&(v.len() as u32).to_le_bytes());
            raw.extend_from_slice(v);
        }
        wrap_v1(vals.len(), &raw, &cogzilla_tiler::deps::codec::compress_zstd(&raw, 3).unwrap())
    }
    fn req_i64(vals: &[i64]) -> (Vec<u8>, usize, usize) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        wrap_v1(vals.len(), &raw, &cogzilla_tiler::deps::codec::compress_zstd(&raw, 3).unwrap())
    }

    let mk_chunk = |r0: usize, c0: usize| {
        let vals: Vec<f32> = (0..16)
            .flat_map(|dr| (0..16).map(move |dc| 20.0 + 60.0 * (0.5 + 0.5 * (((c0 + dc) as f32 / 31.0 * 5.0).cos() * ((r0 + dr) as f32 / 31.0 * 4.0).sin()))))
            .collect();
        fletcher_zlib(&vals)
    };
    let chunks = [mk_chunk(0, 0), mk_chunk(0, 16), mk_chunk(16, 0), mk_chunk(16, 16)];
    let mut nc_blob = Vec::new();
    let mut offs = [0i64; 4];
    for (i, ch) in chunks.iter().enumerate() {
        offs[i] = nc_blob.len() as i64;
        nc_blob.extend_from_slice(ch);
    }

    let (parq_reqs, parq_rg0_touched, rg0_end_cell) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)), Arc::new(AtomicUsize::new(0)));
    let (pq_c, rg0_c, rg0_end_set, rg0_end_rd) = (Arc::clone(&parq_reqs), Arc::clone(&parq_rg0_touched), Arc::clone(&rg0_end_cell), Arc::clone(&rg0_end_cell));
    let (lat_bytes, lon_bytes) = lat_lon_32();

    let (addr, _, srv) = spawn_mock_http_server(
        move |addr| {
            let nc_uri = format!("http://{addr}/netcdf/pq_granule.nc");
            let rows: Vec<_> = (0..4).map(|i| (nc_uri.as_str(), offs[i], chunks[i].len() as i64, None::<&[u8]>)).collect();
            let mut pfile = Vec::from(*PARQUET_MAGIC);
            let mut rgs_meta = Vec::new();
            for (rg_i, rg) in rows.chunks(2).enumerate() {
                let mut cols = Vec::new();
                for (pt, name, page) in [
                    (PhysicalType::ByteArray, "path", opt_bytes(&[Some(rg[0].0.as_bytes()), Some(rg[1].0.as_bytes())])),
                    (PhysicalType::Int64, "offset", req_i64(&[rg[0].1, rg[1].1])),
                    (PhysicalType::Int64, "size", req_i64(&[rg[0].2, rg[1].2])),
                    (PhysicalType::ByteArray, "raw", opt_bytes(&[rg[0].3, rg[1].3])),
                ] {
                    let off = pfile.len() as i64;
                    pfile.extend_from_slice(&page.0);
                    cols.push((pt, name, off, page.1, page.2));
                }
                if rg_i == 0 {
                    rg0_end_set.store(pfile.len(), Ordering::Relaxed);
                    pfile.resize(pfile.len() + 96 * 1024, 0u8); // Pad 96 KiB so speculative 64 KiB suffix stays above RG0
                }
                rgs_meta.push(cols);
            }
            let mut fmd = CompactWriter::new();
            let (mut fl, mut sl) = (0, 0);
            fmd.write_i32_field(&mut fl, 1, 2);
            fmd.write_field_hdr(&mut fl, 2, CompactType::List);
            fmd.write_list_header(CompactType::Struct, 5);
            fmd.write_str_field(&mut sl, 4, "schema");
            fmd.write_i32_field(&mut sl, 5, 4);
            fmd.write_stop();
            for (name, pt, rep) in [
                ("path", PhysicalType::ByteArray, Repetition::Optional),
                ("offset", PhysicalType::Int64, Repetition::Required),
                ("size", PhysicalType::Int64, Repetition::Required),
                ("raw", PhysicalType::ByteArray, Repetition::Optional),
            ] {
                let mut s = 0;
                fmd.write_i32_field(&mut s, 1, pt as i32);
                fmd.write_i32_field(&mut s, 3, rep as i32);
                fmd.write_str_field(&mut s, 4, name);
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut fl, 3, 4);
            fmd.write_field_hdr(&mut fl, 4, CompactType::List);
            fmd.write_list_header(CompactType::Struct, rgs_meta.len());
            for rg_cols in &rgs_meta {
                let mut rl = 0;
                fmd.write_field_hdr(&mut rl, 1, CompactType::List);
                fmd.write_list_header(CompactType::Struct, rg_cols.len());
                for &(pt, name, off, uncomp, comp) in rg_cols {
                    let (mut cc, mut cm) = (0, 0);
                    fmd.write_i64_field(&mut cc, 2, off);
                    fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
                    fmd.write_i32_field(&mut cm, 1, pt as i32);
                    fmd.write_field_hdr(&mut cm, 2, CompactType::List);
                    fmd.write_list_header(CompactType::I32, 1);
                    fmd.write_i32(Encoding::Plain as i32);
                    fmd.write_field_hdr(&mut cm, 3, CompactType::List);
                    fmd.write_list_header(CompactType::Binary, 1);
                    fmd.write_binary(name.as_bytes());
                    fmd.write_i32_field(&mut cm, 4, CompressionCodec::Zstd as i32);
                    fmd.write_i64_field(&mut cm, 5, 2);
                    fmd.write_i64_field(&mut cm, 6, uncomp as i64);
                    fmd.write_i64_field(&mut cm, 7, comp as i64);
                    fmd.write_i64_field(&mut cm, 9, off);
                    fmd.write_stop();
                    fmd.write_stop();
                }
                fmd.write_i64_field(&mut rl, 2, 128);
                fmd.write_i64_field(&mut rl, 3, 2);
                fmd.write_stop();
            }
            fmd.write_stop();
            pfile.extend_from_slice(&fmd.buf);
            pfile.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
            pfile.extend_from_slice(PARQUET_MAGIC);

            let zmeta = json!({
                "zarr_consolidated_format": 1, "record_size": 100000,
                "metadata": {
                    ".zgroup": { "zarr_format": 2 },
                    "lat/.zarray": { "zarr_format": 2, "shape": [32], "chunks": [32], "dtype": "<f8", "fill_value": null, "order": "C", "compressor": null },
                    "lat/.zattrs": { "_ARRAY_DIMENSIONS": ["lat"], "units": "degrees_north" },
                    "lon/.zarray": { "zarr_format": 2, "shape": [32], "chunks": [32], "dtype": "<f8", "fill_value": null, "order": "C", "compressor": null },
                    "lon/.zattrs": { "_ARRAY_DIMENSIONS": ["lon"], "units": "degrees_east" },
                    "sst/.zarray": { "zarr_format": 2, "shape": [32, 32], "chunks": [16, 16], "dtype": "<f4", "fill_value": "NaN", "order": "C", "dimension_separator": ".", "filters": [{"id": "fletcher32"}], "compressor": {"id": "zlib", "level": 6} },
                    "sst/.zattrs": { "_ARRAY_DIMENSIONS": ["lat", "lon"], "units": "degC" }
                }
            });
            HashMap::from([
                ("/store.parq/.zmetadata".into(), serde_json::to_vec(&zmeta).unwrap()),
                ("/store.parq/lat/0".into(), lat_bytes),
                ("/store.parq/lon/0".into(), lon_bytes),
                ("/store.parq/sst/refs.0.parq".into(), pfile),
                ("/netcdf/pq_granule.nc".into(), nc_blob),
            ])
        },
        Some("pq-v1"),
        move |method, path, rng| {
            if method != "HEAD" && path.ends_with(".parq") {
                if let Some((s, _)) = rng {
                    if path.contains("/sst/") { pq_c.fetch_add(1, Ordering::Relaxed); }
                    if s < rg0_end_rd.load(Ordering::Relaxed) { rg0_c.fetch_add(1, Ordering::Relaxed); }
                } else {
                    pq_c.fetch_add(1, Ordering::Relaxed);
                    rg0_c.fetch_add(1, Ordering::Relaxed);
                }
            }
        },
    )
    .await;

    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let store_url = format!("http://{addr}/store.parq");

    // 1) /zarr/info (opens .zmetadata with ZERO Parquet file reads!)
    let (st, _, _) = zarr_get(&engine, &format!("/zarr/info?url={store_url}&variable=sst")).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(parq_reqs.load(Ordering::Relaxed), 0, "opening Kerchunk Parquet /info must fetch 0 Parquet files");

    // 2) Render southern-half bbox strictly inside RowGroup 1 (chunks 1.0 & 1.1)!
    let (st, _, bbox_png) = zarr_get(&engine, &format!("/zarr/bbox/-32,-32,32,-6/256x104.png?url={store_url}&variable=sst&colormap=plasma&rescale=20,80")).await;
    assert_eq!(st, StatusCode::OK, "body={}", String::from_utf8_lossy(&bbox_png));
    assert!(bbox_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    if let Ok(p) = std::env::var("COGZILLA_WRITE_PARQUET_PREVIEW") {
        let _ = std::fs::write(p, &bbox_png);
    }
    assert_eq!(parq_rg0_touched.load(Ordering::Relaxed), 0, "RowGroup 0 must NOT be read");
    assert!(parq_reqs.load(Ordering::Relaxed) <= 2, "expected <= 2 Range GETs, got {}", parq_reqs.load(Ordering::Relaxed));
    srv.abort();
}
