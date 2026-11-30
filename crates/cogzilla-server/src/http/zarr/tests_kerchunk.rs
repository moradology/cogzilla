#![cfg(test)]
//! Unit tests for virtual Zarr, Kerchunk JSON, and Kerchunk Parquet HTTP serving.

use super::*;
use crate::engine::TileEngine;
use cogzilla_zarr::hierarchy::BoxFuture;
use hyper::{Method, Request, StatusCode};
use serde_json::Value;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[tokio::test]
async fn virtual_zarr_coalesces_adjacent_http_byteranges_under_default_config_and_blocks_file_pivot() {
    use cogzilla_zarr::{
        ArrayMeta, ChunkKeyEncoding, ChunkLocation, CodecSpec, Endianness,
        VirtualChunkResolver, VirtualZarrStore, ZarrError, ZarrStore, ZarrVersion,
        hdf5_fletcher32, read_chunk_window,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // Construct a single NetCDF4-like remote payload with two contiguous fletcher32-protected chunks.
    let c0_vals: [f32; 4] = [11.0, 22.0, 33.0, 44.0];
    let c1_vals: [f32; 4] = [55.0, 66.0, 77.0, 88.0];
    let mk = |vs: [f32; 4]| {
        let mut b: Vec<u8> = vs.iter().flat_map(|v| v.to_le_bytes()).collect();
        b.extend_from_slice(&hdf5_fletcher32(&b).to_le_bytes());
        b
    };
    let c0 = mk(c0_vals);
    let c1 = mk(c1_vals);
    let mut blob = Vec::new();
    blob.extend_from_slice(&c0);
    blob.extend_from_slice(&c1);
    let blob = Arc::new(blob);

    let range_requests = Arc::new(AtomicU64::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let blob_srv = Arc::clone(&blob);
    let rr_srv = Arc::clone(&range_requests);
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let blob_h = Arc::clone(&blob_srv);
            let rr_h = Arc::clone(&rr_srv);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = sock.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let mut range_hdr = None;
                    for line in req_str.lines() {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("range")
                        {
                            range_hdr = Some(v.trim().to_string());
                        }
                    }
                    let (status, body) = if let Some(r) = range_hdr {
                        rr_h.fetch_add(1, Ordering::Relaxed);
                        let spec = r.strip_prefix("bytes=").unwrap();
                        let (s_str, e_str) = spec.split_once('-').unwrap();
                        let s: usize = s_str.parse().unwrap();
                        let e: usize = e_str.parse::<usize>().unwrap().min(blob_h.len() - 1);
                        (
                            format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                blob_h.len(),
                                e - s + 1
                            ),
                            blob_h[s..=e].to_vec(),
                        )
                    } else {
                        (
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", blob_h.len()),
                            blob_h.as_ref().clone(),
                        )
                    };
                    if sock.write_all(status.as_bytes()).await.is_err()
                        || sock.write_all(&body).await.is_err()
                    {
                        break;
                    }
                }
            });
        }
    });

    struct RemoteResolver {
        data_uri: Arc<str>,
        c0_len: u64,
        c1_len: u64,
    }
    impl VirtualChunkResolver for RemoteResolver {
        fn resolve_chunk<'a>(
            &'a self,
            key: &'a str,
        ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
            let loc = match key {
                "t/0.0" => Some(ChunkLocation::ByteRange {
                    uri: Arc::clone(&self.data_uri),
                    offset: 0,
                    length: self.c0_len,
                }),
                "t/0.1" => Some(ChunkLocation::ByteRange {
                    uri: Arc::clone(&self.data_uri),
                    offset: self.c0_len,
                    length: self.c1_len,
                }),
                "t/evil" => Some(ChunkLocation::ByteRange {
                    uri: Arc::from("file:///etc/passwd"),
                    offset: 0,
                    length: 16,
                }),
                _ => None,
            };
            Box::pin(async move { Ok(loc) })
        }
    }

    // Default CogStore (COGZILLA_RANGE_COALESCE_MS = 0): batch coalescing still collapses adjacent chunks!
    let io = Arc::new(cogzilla_io::CogStore::new(8 * 1024 * 1024));
    let server_store = ServerZarrStore::from_url(&format!("http://{addr}/manifest.json"), io, Arc::clone(server_zarr_caches())).unwrap();
    let data_uri: Arc<str> = Arc::from(format!("http://{addr}/granule.nc"));
    let vstore = VirtualZarrStore::new(
        server_store,
        RemoteResolver {
            data_uri,
            c0_len: c0.len() as u64,
            c1_len: c1.len() as u64,
        },
        true,
    );

    let meta = ArrayMeta {
        version: ZarrVersion::V2,
        shape: vec![2, 4],
        chunk_shape: vec![2, 2],
        dtype: cogzilla_raster::SampleType::Float32,
        string_dtype: None,
        endianness: Endianness::Little,
        fill_value: None,
        codecs: vec![CodecSpec {
            name: "fletcher32".into(),
            configuration: Value::Null,
        }],
        chunk_key: ChunkKeyEncoding::V2 { separator: '.' },
        dimension_names: None,
        attributes: std::collections::BTreeMap::new(),
        order_f: false,
    };

    let blocks = read_chunk_window(&vstore, "t", &meta, 0, 0, 4, 2).await.unwrap();
    assert_eq!(blocks.blocks.len(), 2);
    assert_eq!(blocks.blocks[0].as_ref().unwrap().data.get_f32(0), 11.0);
    assert_eq!(blocks.blocks[1].as_ref().unwrap().data.get_f32(3), 88.0);
    assert_eq!(
        range_requests.load(Ordering::Relaxed),
        1,
        "adjacent virtual ByteRange chunks must coalesce into 1 HTTP Range GET even with default COGZILLA_RANGE_COALESCE_MS=0"
    );

    // Remote->local SSRF pivot must return 403 even when COGZILLA_ALLOWED_URL_PREFIXES is unset.
    let err = vstore.get_external_ranges("file:///etc/passwd", &[(0, 16)]).await.unwrap_err();
    assert_eq!(classify_zarr_error(&err).status(), StatusCode::FORBIDDEN);
    let err_local = vstore.get_external_ranges("/etc/passwd", &[(0, 16)]).await.unwrap_err();
    assert_eq!(classify_zarr_error(&err_local).status(), StatusCode::FORBIDDEN);

    srv.abort();
}

#[tokio::test]
async fn kerchunk_json_serves_info_tiles_point_with_fletcher32_and_range_coalescing() {
    use cogzilla_zarr::hdf5_fletcher32;
    use http_body_util::BodyExt;
    use std::collections::HashMap;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn b64(data: &[u8]) -> String {
        const TAB: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
        for chunk in data.chunks(3) {
            let b0 = chunk[0] as usize;
            let b1 = *chunk.get(1).unwrap_or(&0) as usize;
            let b2 = *chunk.get(2).unwrap_or(&0) as usize;
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TAB[(n >> 18) & 63] as char);
            out.push(TAB[(n >> 12) & 63] as char);
            out.push(if chunk.len() > 1 { TAB[(n >> 6) & 63] as char } else { '=' });
            out.push(if chunk.len() > 2 { TAB[n & 63] as char } else { '=' });
        }
        out
    }

    let mk_f32_fletcher_zlib = |vals: &[f32]| {
        let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        raw.extend_from_slice(&hdf5_fletcher32(&raw).to_le_bytes());
        cogzilla_codec::compress_zlib(&raw).unwrap()
    };
    // 32x32 virtual NetCDF4/HDF5 SST field tiled into four 16x16 chunks with varied Kerchunk
    // backing forms (2x coalesced ByteRange in granule.nc, 1x inline base64, 1x WholeObject).
    let mut q0 = Vec::with_capacity(256);
    let mut q1 = Vec::with_capacity(256);
    let mut q2 = Vec::with_capacity(256);
    let mut q3 = Vec::with_capacity(256);
    for r in 0..32usize {
        for c in 0..32usize {
            let x = (c as f32) / 31.0;
            let y = (r as f32) / 31.0;
            let v = 10.0
                + 70.0 * (0.5 + 0.5 * ((x * 4.5).sin() * (y * 3.8).cos()))
                + 20.0 * (1.0 - y);
            match (r < 16, c < 16) {
                (true, true) => q0.push(v),
                (true, false) => q1.push(v),
                (false, true) => q2.push(v),
                (false, false) => q3.push(v),
            }
        }
    }
    // Known sample at (lon=1.0, lat=1.0) -> col=16, row=15 -> q1[15*16 + 0] = q1[240].
    q1[15 * 16] = 35.0;

    let c0 = mk_f32_fletcher_zlib(&q0);
    let c1 = mk_f32_fletcher_zlib(&q1);
    let c2_inline = mk_f32_fletcher_zlib(&q2);
    let c3_whole = mk_f32_fletcher_zlib(&q3);

    let mut nc_blob = Vec::new();
    nc_blob.extend_from_slice(&c0);
    nc_blob.extend_from_slice(&c1);

    let lat_bytes: Vec<u8> = (0..32)
        .map(|r| 31.0f64 - (r as f64) * 2.0)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let lon_bytes: Vec<u8> = (0..32)
        .map(|c| -31.0f64 + (c as f64) * 2.0)
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let manifest = serde_json::json!({
        "version": 1,
        "templates": {
            "cdn": format!("http://{addr}/netcdf")
        },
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
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();

    let mut routes: HashMap<String, Vec<u8>> = HashMap::new();
    routes.insert("/refs.json".into(), manifest_bytes);
    routes.insert("/netcdf/granule.nc".into(), nc_blob);
    routes.insert("/whole_c3.bin".into(), c3_whole);
    let routes = Arc::new(routes);

    let manifest_gets = Arc::new(AtomicU64::new(0));
    let granule_range_gets = Arc::new(AtomicU64::new(0));

    let routes_srv = Arc::clone(&routes);
    let mg_srv = Arc::clone(&manifest_gets);
    let gr_srv = Arc::clone(&granule_range_gets);
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let routes_h = Arc::clone(&routes_srv);
            let mg_h = Arc::clone(&mg_srv);
            let gr_h = Arc::clone(&gr_srv);
            tokio::spawn(async move {
                let mut buf = [0u8; 8192];
                while let Ok(n) = sock.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let mut lines = req_str.lines();
                    let first = lines.next().unwrap_or("");
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let path = parts.next().unwrap_or("/");
                    let mut range_hdr = None;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("range")
                        {
                            range_hdr = Some(v.trim().to_string());
                        }
                    }
                    let (hdr, body) = if let Some(blob) = routes_h.get(path) {
                        if path == "/refs.json" && method == "GET" {
                            mg_h.fetch_add(1, Ordering::Relaxed);
                        }
                        if method == "HEAD" {
                            (
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"kc-v1\"\r\n\r\n",
                                    blob.len()
                                ),
                                Vec::new(),
                            )
                        } else if let Some(r) = range_hdr {
                            if path == "/netcdf/granule.nc" {
                                gr_h.fetch_add(1, Ordering::Relaxed);
                            }
                            let spec = r.strip_prefix("bytes=").unwrap();
                            let (s_str, e_str) = spec.split_once('-').unwrap();
                            let s: usize = s_str.parse().unwrap();
                            let e: usize = e_str.parse::<usize>().unwrap().min(blob.len() - 1);
                            (
                                format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                    blob.len(),
                                    e - s + 1
                                ),
                                blob[s..=e].to_vec(),
                            )
                        } else {
                            (
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"kc-v1\"\r\n\r\n",
                                    blob.len()
                                ),
                                blob.clone(),
                            )
                        }
                    } else {
                        (
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(),
                            Vec::new(),
                        )
                    };
                    if sock.write_all(hdr.as_bytes()).await.is_err()
                        || (!body.is_empty() && sock.write_all(&body).await.is_err())
                    {
                        break;
                    }
                }
            });
        }
    });

    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let manifest_url = format!("http://{addr}/refs.json");

    // 1) /zarr/info (cold open parses refs.json once)
    let r_info = super::super::handle_request(
        engine.clone(),
        Request::builder()
            .uri(format!("/zarr/info?url={manifest_url}&variable=temp"))
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(r_info.status(), StatusCode::OK);
    let info_bytes = r_info.into_body().collect().await.unwrap().to_bytes();
    let info_json: Value = serde_json::from_slice(&info_bytes).unwrap();
    assert_eq!(info_json["width"], serde_json::json!(32));
    assert_eq!(info_json["height"], serde_json::json!(32));
    assert_eq!(info_json["dtype"], "float32");

    // 2) /zarr/tiles/WebMercatorQuad/1/0/0.png -> hits ZarrHierarchyCache (0 manifest re-GETs!)
    // and coalesces granule.nc [c0, c1] adjacent byte ranges into 1 HTTP Range GET!
    let r_tile = super::super::handle_request(
        engine.clone(),
        Request::builder()
            .uri(format!(
                "/zarr/preview/256x256.png?url={manifest_url}&variable=temp&colormap=viridis&rescale=0,100"
            ))
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(r_tile.status(), StatusCode::OK);
    let tile_bytes = r_tile.into_body().collect().await.unwrap().to_bytes();
    assert!(tile_bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "valid PNG preview");
    if let Ok(demo_path) = std::env::var("COGZILLA_WRITE_KERCHUNK_PREVIEW") {
        let _ = std::fs::write(demo_path, &tile_bytes);
    }

    // 3) /zarr/point/1.0,1.0 -> reads pixel temp[lat=1.0, lon=1.0] = q1[15, 0] = 35.0
    let r_pt = super::super::handle_request(
        engine.clone(),
        Request::builder()
            .uri(format!("/zarr/point/1.0,1.0?url={manifest_url}&variable=temp"))
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(r_pt.status(), StatusCode::OK);
    let pt_bytes = r_pt.into_body().collect().await.unwrap().to_bytes();
    let pt_json: Value = serde_json::from_slice(&pt_bytes).unwrap();
    assert_eq!(pt_json["values"][0], serde_json::json!(35.0));

    // 4) Focal operators on /zarr/bbox & /zarr/tiles + 400 rejection on /zarr/{point,points,profile}
    let r_zb = super::super::handle_request(
        engine.clone(),
        Request::builder()
            .uri(format!("/zarr/bbox/-1.0,-1.0,1.0,1.0/16x16.npy?url={manifest_url}&variable=temp&expression=focal_max(b1,2)&return_mask=false"))
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(r_zb.status(), StatusCode::OK);
    let zb_bytes = r_zb.into_body().collect().await.unwrap().to_bytes();
    let zb_hdr = usize::from(u16::from_le_bytes([zb_bytes[8], zb_bytes[9]]));
    assert_eq!(zb_bytes.len() - (10 + zb_hdr), 16 * 16 * 4);

    let r_zp_err = super::super::handle_request(
        engine.clone(),
        Request::builder()
            .uri(format!("/zarr/point/1.0,1.0?url={manifest_url}&variable=temp&expression=focal_max(b1,2)"))
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(r_zp_err.status(), StatusCode::BAD_REQUEST);

    let r_zpts_err = super::super::handle_request(
        engine.clone(),
        Request::builder()
            .method(Method::POST)
            .uri(format!("/zarr/points?url={manifest_url}&variable=temp&expression=focal_mean(b1,2)"))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(r#"{"type":"Point","coordinates":[1.0,1.0]}"#)))
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(r_zpts_err.status(), StatusCode::BAD_REQUEST);

    let r_zprof_err = super::super::handle_request(
        engine.clone(),
        Request::builder()
            .method(Method::POST)
            .uri(format!("/zarr/profile?url={manifest_url}&variable=temp&expression=grad(b1)"))
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(r#"{"type":"LineString","coordinates":[[0.0,0.0],[1.0,1.0]]}"#)))
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(r_zprof_err.status(), StatusCode::BAD_REQUEST);

    assert_eq!(
        manifest_gets.load(Ordering::Relaxed),
        1,
        "refs.json must be downloaded and parsed only once across info + tile + point"
    );
    assert_eq!(
        granule_range_gets.load(Ordering::Relaxed),
        1,
        "adjacent granule.nc chunks must coalesce into 1 Range GET and stay cached for point"
    );

    eprintln!("KERCHUNK_INFO_JSON={info_json}");
    eprintln!("KERCHUNK_POINT_JSON={pt_json}");
    eprintln!("KERCHUNK_PNG_BYTES={}", tile_bytes.len());

    srv.abort();
}

#[tokio::test]
async fn kerchunk_parquet_serves_info_preview_and_coalesces_single_rowgroup() {
    use cogzilla_parquet::compact::{CompactType, CompactWriter};
    use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};
    use cogzilla_zarr::hdf5_fletcher32;
    use http_body_util::BodyExt;
    use std::collections::HashMap;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn wrap_v1(num_values: usize, raw: &[u8], comp: &[u8]) -> (Vec<u8>, usize, usize) {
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
    }

    fn opt_bytes(vals: &[Option<&[u8]>]) -> (Vec<u8>, usize, usize) {
        let mut raw = Vec::new();
        let mut bits = 0u8;
        for (i, v) in vals.iter().enumerate() {
            if v.is_some() {
                bits |= 1 << i;
            }
        }
        let def_rle = [0x03u8, bits];
        raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
        raw.extend_from_slice(&def_rle);
        for v in vals.iter().flatten() {
            raw.extend_from_slice(&(v.len() as u32).to_le_bytes());
            raw.extend_from_slice(v);
        }
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(vals.len(), &raw, &comp)
    }

    fn req_i64(vals: &[i64]) -> (Vec<u8>, usize, usize) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
        wrap_v1(vals.len(), &raw, &comp)
    }

    // Build 32x32 field into four 16x16 fletcher32+zlib chunks across 2 Parquet RowGroups:
    // RG0 = [0.0, 0.1] (padded far away from RG1 so we assert RG0 byte range is NEVER touched),
    // RG1 = [1.0, 1.1] stored inside granule.nc!
    let mk_chunk = |r0: usize, c0: usize| {
        let mut vals = Vec::with_capacity(256);
        for dr in 0..16usize {
            for dc in 0..16usize {
                let x = (c0 + dc) as f32 / 31.0;
                let y = (r0 + dr) as f32 / 31.0;
                vals.push(20.0 + 60.0 * (0.5 + 0.5 * ((x * 5.0).cos() * (y * 4.0).sin())));
            }
        }
        let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        raw.extend_from_slice(&hdf5_fletcher32(&raw).to_le_bytes());
        cogzilla_codec::compress_zlib(&raw).unwrap()
    };
    let q0 = mk_chunk(0, 0);
    let q1 = mk_chunk(0, 16);
    let q2 = mk_chunk(16, 0);
    let q3 = mk_chunk(16, 16);

    let mut nc_blob = Vec::new();
    let off_q0 = 0i64;
    nc_blob.extend_from_slice(&q0);
    let off_q1 = nc_blob.len() as i64;
    nc_blob.extend_from_slice(&q1);
    let off_q2 = nc_blob.len() as i64;
    nc_blob.extend_from_slice(&q2);
    let off_q3 = nc_blob.len() as i64;
    nc_blob.extend_from_slice(&q3);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let nc_uri = format!("http://{addr}/netcdf/pq_granule.nc");

    let rows = [
        (nc_uri.as_str(), off_q0, q0.len() as i64, None),
        (nc_uri.as_str(), off_q1, q1.len() as i64, None),
        (nc_uri.as_str(), off_q2, q2.len() as i64, None),
        (nc_uri.as_str(), off_q3, q3.len() as i64, None),
    ];
    let mut pfile = Vec::from(*PARQUET_MAGIC);
    let mut rgs_meta = Vec::new();
    let mut rg0_end = 0usize;
    for (rg_i, rg_slice) in rows.chunks(2).enumerate() {
        let mut cols_meta = Vec::new();
        let p_off = pfile.len() as i64;
        let p_page = opt_bytes(&[Some(rg_slice[0].0.as_bytes()), Some(rg_slice[1].0.as_bytes())]);
        pfile.extend_from_slice(&p_page.0);
        cols_meta.push((PhysicalType::ByteArray, "path", p_off, p_page.1, p_page.2));

        let o_off = pfile.len() as i64;
        let o_page = req_i64(&[rg_slice[0].1, rg_slice[1].1]);
        pfile.extend_from_slice(&o_page.0);
        cols_meta.push((PhysicalType::Int64, "offset", o_off, o_page.1, o_page.2));

        let s_off = pfile.len() as i64;
        let s_page = req_i64(&[rg_slice[0].2, rg_slice[1].2]);
        pfile.extend_from_slice(&s_page.0);
        cols_meta.push((PhysicalType::Int64, "size", s_off, s_page.1, s_page.2));

        let r_off = pfile.len() as i64;
        let r_page = opt_bytes(&[rg_slice[0].3, rg_slice[1].3]);
        pfile.extend_from_slice(&r_page.0);
        cols_meta.push((PhysicalType::ByteArray, "raw", r_off, r_page.1, r_page.2));

        if rg_i == 0 {
            rg0_end = pfile.len();
            // Pad 96 KiB between RG0 and RG1 so speculative 64 KiB suffix open stays strictly
            // above RG0 and only covers RG1 + footer (or proves RG0 bytes are never requested!).
            pfile.resize(pfile.len() + 96 * 1024, 0u8);
        }
        rgs_meta.push(cols_meta);
    }

    let mut fmd = CompactWriter::new();
    let mut fl = 0;
    fmd.write_i32_field(&mut fl, 1, 2);
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 5);
    let mut sl = 0;
    fmd.write_str_field(&mut sl, 4, "schema");
    fmd.write_i32_field(&mut sl, 5, 4);
    fmd.write_stop();
    for (name, pt, rep) in [
        ("path", PhysicalType::ByteArray, Repetition::Optional),
        ("offset", PhysicalType::Int64, Repetition::Required),
        ("size", PhysicalType::Int64, Repetition::Required),
        ("raw", PhysicalType::ByteArray, Repetition::Optional),
    ] {
        let mut sl = 0;
        fmd.write_i32_field(&mut sl, 1, pt as i32);
        fmd.write_i32_field(&mut sl, 3, rep as i32);
        fmd.write_str_field(&mut sl, 4, name);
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
            let mut cc = 0;
            fmd.write_i64_field(&mut cc, 2, off);
            fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
            let mut cm = 0;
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

    let lat_bytes: Vec<u8> = (0..32)
        .map(|r| 31.0f64 - (r as f64) * 2.0)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let lon_bytes: Vec<u8> = (0..32)
        .map(|c| -31.0f64 + (c as f64) * 2.0)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut c_lat = Vec::new();
    for &b in &lat_bytes { c_lat.push(b); }
    let mut c_lon = Vec::new();
    for &b in &lon_bytes { c_lon.push(b); }

    let zmeta = serde_json::json!({
        "zarr_consolidated_format": 1,
        "record_size": 100000,
        "metadata": {
            ".zgroup": { "zarr_format": 2 },
            "lat/.zarray": { "zarr_format": 2, "shape": [32], "chunks": [32], "dtype": "<f8", "fill_value": null, "order": "C", "compressor": null },
            "lat/.zattrs": { "_ARRAY_DIMENSIONS": ["lat"], "units": "degrees_north" },
            "lon/.zarray": { "zarr_format": 2, "shape": [32], "chunks": [32], "dtype": "<f8", "fill_value": null, "order": "C", "compressor": null },
            "lon/.zattrs": { "_ARRAY_DIMENSIONS": ["lon"], "units": "degrees_east" },
            "sst/.zarray": {
                "zarr_format": 2, "shape": [32, 32], "chunks": [16, 16],
                "dtype": "<f4", "fill_value": "NaN", "order": "C", "dimension_separator": ".",
                "filters": [{"id": "fletcher32"}], "compressor": {"id": "zlib", "level": 6}
            },
            "sst/.zattrs": { "_ARRAY_DIMENSIONS": ["lat", "lon"], "units": "degC" }
        }
    });

    let mut routes: HashMap<String, Vec<u8>> = HashMap::new();
    routes.insert("/store.parq/.zmetadata".into(), serde_json::to_vec(&zmeta).unwrap());
    routes.insert("/store.parq/lat/0".into(), c_lat);
    routes.insert("/store.parq/lon/0".into(), c_lon);
    routes.insert("/store.parq/sst/refs.0.parq".into(), pfile);
    routes.insert("/netcdf/pq_granule.nc".into(), nc_blob);
    let routes = Arc::new(routes);

    let parq_reqs = Arc::new(AtomicU64::new(0));
    let parq_rg0_touched = Arc::new(AtomicU64::new(0));
    let routes_srv = Arc::clone(&routes);
    let pq_srv = Arc::clone(&parq_reqs);
    let rg0_srv = Arc::clone(&parq_rg0_touched);

    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let routes_h = Arc::clone(&routes_srv);
            let pq_h = Arc::clone(&pq_srv);
            let rg0_h = Arc::clone(&rg0_srv);
            tokio::spawn(async move {
                let mut buf = [0u8; 8192];
                while let Ok(n) = sock.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let mut lines = req_str.lines();
                    let first = lines.next().unwrap_or("");
                    let mut parts = first.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let path = parts.next().unwrap_or("/");
                    let mut range_hdr = None;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("range")
                        {
                            range_hdr = Some(v.trim().to_string());
                        }
                    }
                    let (hdr, body) = if let Some(blob) = routes_h.get(path) {
                        if method == "HEAD" {
                            (
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"pq-v1\"\r\n\r\n",
                                    blob.len()
                                ),
                                Vec::new(),
                            )
                        } else if let Some(r) = range_hdr {
                            if path.contains("/sst/") && path.ends_with(".parq") {
                                pq_h.fetch_add(1, Ordering::Relaxed);
                            }
                            let spec = r.strip_prefix("bytes=").unwrap();
                            let (s, e) = if let Some(suf) = spec.strip_prefix('-') {
                                let tail_len: usize = suf.parse().unwrap();
                                (blob.len().saturating_sub(tail_len), blob.len() - 1)
                            } else {
                                let (s_str, e_str) = spec.split_once('-').unwrap();
                                let s: usize = s_str.parse().unwrap();
                                let e: usize = e_str.parse::<usize>().unwrap().min(blob.len() - 1);
                                (s, e)
                            };
                            if path.ends_with(".parq") && s < rg0_end {
                                rg0_h.fetch_add(1, Ordering::Relaxed);
                            }
                            (
                                format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                    blob.len(),
                                    e - s + 1
                                ),
                                blob[s..=e].to_vec(),
                            )
                        } else {
                            if path.ends_with(".parq") {
                                pq_h.fetch_add(1, Ordering::Relaxed);
                                rg0_h.fetch_add(1, Ordering::Relaxed);
                            }
                            (
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"pq-v1\"\r\n\r\n",
                                    blob.len()
                                ),
                                blob.clone(),
                            )
                        }
                    } else {
                        (
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(),
                            Vec::new(),
                        )
                    };
                    if sock.write_all(hdr.as_bytes()).await.is_err()
                        || (!body.is_empty() && sock.write_all(&body).await.is_err())
                    {
                        break;
                    }
                }
            });
        }
    });

    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let store_url = format!("http://{addr}/store.parq");

    // 1) /zarr/info (opens .zmetadata with ZERO Parquet file reads!)
    let r_info = super::super::handle_request(
        engine.clone(),
        Request::builder()
            .uri(format!("/zarr/info?url={store_url}&variable=sst"))
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(r_info.status(), StatusCode::OK);
    assert_eq!(
        parq_reqs.load(Ordering::Relaxed),
        0,
        "opening Kerchunk Parquet /info must fetch 0 Parquet files"
    );

    // 2) Render southern-half bbox (-32,-32,32,-6) strictly inside RowGroup 1 (chunks 1.0 & 1.1)!
    let r_bbox = super::super::handle_request(
        engine.clone(),
        Request::builder()
            .uri(format!(
                "/zarr/bbox/-32,-32,32,-6/256x104.png?url={store_url}&variable=sst&colormap=plasma&rescale=20,80"
            ))
            .body(Full::new(Bytes::new()))
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(r_bbox.status(), StatusCode::OK);
    let bbox_png = r_bbox.into_body().collect().await.unwrap().to_bytes();
    assert!(bbox_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    if let Ok(p) = std::env::var("COGZILLA_WRITE_PARQUET_PREVIEW") {
        let _ = std::fs::write(p, &bbox_png);
    }

    // Only 1 suffix footer GET + 1 coalesced RowGroup 1 GET on refs.0.parq, and RG0 untouched!
    assert_eq!(parq_rg0_touched.load(Ordering::Relaxed), 0, "RowGroup 0 must NOT be read");
    assert!(
        parq_reqs.load(Ordering::Relaxed) <= 2,
        "expected <= 2 Range GETs (1 suffix footer + 1 coalesced RowGroup), got {}",
        parq_reqs.load(Ordering::Relaxed)
    );

    eprintln!("PARQUET_ZARR_RANGE_GETS={}", parq_reqs.load(Ordering::Relaxed));
    eprintln!("PARQUET_ZARR_PNG_BYTES={}", bbox_png.len());

    srv.abort();
}

