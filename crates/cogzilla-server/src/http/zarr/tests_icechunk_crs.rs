#![cfg(test)]
//! Unit tests for Icechunk HTTP versioning/caching/ETag/security and projected Zarr CRSs.

use super::*;
use crate::engine::TileEngine;
use hyper::header::ETAG;
use hyper::{Request, StatusCode};
use serde_json::Value;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// Compact back-to-front FlatBuffer encoder for HTTP Icechunk v1 tests.
struct TestFb {
    buf: Vec<u8>,
    head: usize,
}

impl TestFb {
    fn new() -> Self {
        let cap = 64 * 1024;
        Self { buf: vec![0u8; cap], head: cap }
    }
    fn dist(&self) -> usize { self.buf.len() - self.head }
    fn align(&mut self, a: usize) {
        while !self.dist().is_multiple_of(a) {
            self.head -= 1;
            self.buf[self.head] = 0;
        }
    }
    fn push_raw(&mut self, b: &[u8]) -> usize {
        self.head -= b.len();
        self.buf[self.head..self.head + b.len()].copy_from_slice(b);
        self.dist()
    }
    fn finish(mut self, root: usize) -> Vec<u8> {
        self.align(4);
        let slot = self.dist() + 4;
        let rel = (slot - root) as u32;
        self.push_raw(&rel.to_le_bytes());
        self.buf[self.head..].to_vec()
    }
    fn push_str(&mut self, s: &str) -> usize {
        self.align(4);
        let pad = (4 - ((s.len() + 1) % 4)) % 4;
        for _ in 0..pad {
            self.head -= 1;
            self.buf[self.head] = 0;
        }
        self.push_raw(&[0]);
        self.push_raw(s.as_bytes());
        self.push_raw(&(s.len() as u32).to_le_bytes())
    }
    fn push_bytes(&mut self, b: &[u8]) -> usize {
        self.align(4);
        let pad = (4 - (b.len() % 4)) % 4;
        for _ in 0..pad {
            self.head -= 1;
            self.buf[self.head] = 0;
        }
        self.push_raw(b);
        self.push_raw(&(b.len() as u32).to_le_bytes())
    }
    fn push_u32_vec(&mut self, v: &[u32]) -> usize {
        self.align(4);
        for &x in v.iter().rev() { self.push_raw(&x.to_le_bytes()); }
        self.push_raw(&(v.len() as u32).to_le_bytes())
    }
    fn push_struct_vec(&mut self, items: &[&[u8]]) -> usize {
        self.align(4);
        for it in items.iter().rev() { self.push_raw(it); }
        self.push_raw(&(items.len() as u32).to_le_bytes())
    }
    fn push_table_vec(&mut self, targets: &[usize]) -> usize {
        self.align(4);
        for &t in targets.iter().rev() {
            let rel = (self.dist() + 4 - t) as u32;
            self.push_raw(&rel.to_le_bytes());
        }
        self.push_raw(&(targets.len() as u32).to_le_bytes())
    }
    fn push_table(&mut self, max_vt: usize, fields: &[(usize, Vec<u8>, Option<usize>)]) -> usize {
        let mut foffs = std::collections::HashMap::new();
        let mut cur = 4usize;
        for (vt, data, ind) in fields {
            if ind.is_some() {
                cur = cur.div_ceil(4) * 4;
                foffs.insert(*vt, cur);
                cur += 4;
            } else {
                if data.len() >= 8 { cur = cur.div_ceil(8) * 8; }
                else if data.len() >= 4 { cur = cur.div_ceil(4) * 4; }
                foffs.insert(*vt, cur);
                cur += data.len();
            }
        }
        let tlen = cur.div_ceil(8) * 8;
        self.align(8);
        self.head -= tlen;
        let tp = self.head;
        let td = self.dist();
        self.buf[tp..tp + tlen].fill(0);
        for (vt, data, ind) in fields {
            let off = foffs[vt];
            if let Some(t) = ind {
                let rel = (td - off - *t) as u32;
                self.buf[tp + off..tp + off + 4].copy_from_slice(&rel.to_le_bytes());
            } else {
                self.buf[tp + off..tp + off + data.len()].copy_from_slice(data);
            }
        }
        let vtl = max_vt + 2;
        self.align(4);
        let mut vtb = Vec::with_capacity(vtl);
        vtb.extend_from_slice(&(vtl as u16).to_le_bytes());
        vtb.extend_from_slice(&(tlen as u16).to_le_bytes());
        for vt in (4..vtl).step_by(2) {
            vtb.extend_from_slice(&(foffs.get(&vt).copied().unwrap_or(0) as u16).to_le_bytes());
        }
        let vd = self.push_raw(&vtb);
        let rel_vt = (vd as isize - td as isize) as i32;
        self.buf[tp..tp + 4].copy_from_slice(&rel_vt.to_le_bytes());
        td
    }
}

fn wrap_ic_zstd(file_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(39 + payload.len());
    out.extend_from_slice("ICE\u{1f9ca}CHUNK".as_bytes());
    out.extend_from_slice(b"cogzilla-test           ");
    out.push(1);
    out.push(file_type);
    out.push(1);
    out.extend_from_slice(&cogzilla_codec::compress_zstd(payload, 3).unwrap());
    out
}

#[allow(clippy::type_complexity)]
fn build_ic_manifest(
    mid: [u8; 12],
    arr_chunks: Vec<(
        [u8; 8],
        Vec<(Vec<u32>, Option<Vec<u8>>, Option<([u8; 12], u64, u64)>, Option<(String, u64, u64)>)>,
    )>,
) -> Vec<u8> {
    let mut fb = TestFb::new();
    let mut am_tabs = Vec::with_capacity(arr_chunks.len());
    for (node_id, chunks) in arr_chunks {
        let mut ctabs = Vec::new();
        for (idx, inline, native, virt) in chunks {
            let ip = fb.push_u32_vec(&idx);
            let tab = if let Some(b) = inline {
                let dp = fb.push_bytes(&b);
                fb.push_table(6, &[(4, vec![], Some(ip)), (6, vec![], Some(dp))])
            } else if let Some((cid, off, len)) = native {
                fb.push_table(12, &[(4, vec![], Some(ip)), (8, off.to_le_bytes().into(), None), (10, len.to_le_bytes().into(), None), (12, cid.into(), None)])
            } else {
                let (loc, off, len) = virt.unwrap();
                let lp = fb.push_str(&loc);
                fb.push_table(14, &[(4, vec![], Some(ip)), (8, off.to_le_bytes().into(), None), (10, len.to_le_bytes().into(), None), (14, vec![], Some(lp))])
            };
            ctabs.push(tab);
        }
        let cvec = fb.push_table_vec(&ctabs);
        am_tabs.push(fb.push_table(6, &[(4, node_id.into(), None), (6, vec![], Some(cvec))]));
    }
    let avec = fb.push_table_vec(&am_tabs);
    let root = fb.push_table(6, &[(4, mid.into(), None), (6, vec![], Some(avec))]);
    wrap_ic_zstd(2, &fb.finish(root))
}

fn build_ic_snapshot(
    sid: [u8; 12],
    lat_id: [u8; 8],
    lon_id: [u8; 8],
    elev_id: [u8; 8],
    w: u64,
    h: u64,
    lat_json: &[u8],
    lon_json: &[u8],
    elev_json: &[u8],
    mid: [u8; 12],
) -> Vec<u8> {
    let mut fb = TestFb::new();
    let rp = fb.push_str("/");
    let rud = fb.push_bytes(br#"{"attributes":{}}"#);
    let gt = fb.push_table(4, &[]);
    let mut ntabs = vec![fb.push_table(
        12,
        &[(4, vec![0; 8], None), (6, vec![], Some(rp)), (8, vec![], Some(rud)), (10, vec![2], None), (12, vec![], Some(gt))],
    )];

    let mut push_arr = |nid: [u8; 8], path: &str, shape: &[u64], dims: &[&str], ud_bytes: &[u8]| {
        let mut dim_bytes = Vec::new();
        for &s in shape {
            let mut d = [0u8; 16];
            d[..8].copy_from_slice(&s.to_le_bytes());
            d[8..12].copy_from_slice(&1u32.to_le_bytes());
            dim_bytes.push(d);
        }
        let dim_slices: Vec<&[u8]> = dim_bytes.iter().map(|d| d.as_slice()).collect();
        let svec = fb.push_struct_vec(&dim_slices);
        let mut dn_tabs = Vec::new();
        for &nm in dims {
            let ns = fb.push_str(nm);
            dn_tabs.push(fb.push_table(4, &[(4, vec![], Some(ns))]));
        }
        let dvec = fb.push_table_vec(&dn_tabs);
        let mut e_bytes = Vec::new();
        for _ in shape {
            let mut e = [0u8; 8];
            e[4..8].copy_from_slice(&1u32.to_le_bytes());
            e_bytes.push(e);
        }
        let ex_slices: Vec<&[u8]> = e_bytes.iter().map(|e| e.as_slice()).collect();
        let exv = fb.push_struct_vec(&ex_slices);
        let mr = fb.push_table(6, &[(4, mid.into(), None), (6, vec![], Some(exv))]);
        let mvec = fb.push_table_vec(&[mr]);
        let ad = fb.push_table(8, &[(4, vec![], Some(svec)), (6, vec![], Some(dvec)), (8, vec![], Some(mvec))]);
        let ap = fb.push_str(path);
        let aud = fb.push_bytes(ud_bytes);
        fb.push_table(12, &[(4, nid.into(), None), (6, vec![], Some(ap)), (8, vec![], Some(aud)), (10, vec![1], None), (12, vec![], Some(ad))])
    };

    ntabs.push(push_arr(lat_id, "/lat", &[h], &["lat"], lat_json));
    ntabs.push(push_arr(lon_id, "/lon", &[w], &["lon"], lon_json));
    ntabs.push(push_arr(elev_id, "/elev", &[h, w], &["lat", "lon"], elev_json));

    let nvec = fb.push_table_vec(&ntabs);
    let root = fb.push_table(8, &[(4, sid.into(), None), (8, vec![], Some(nvec))]);
    wrap_ic_zstd(1, &fb.finish(root))
}

#[tokio::test]
async fn icechunk_http_versioning_caching_etag_and_security() {
    use cogzilla_zarr::icechunk::encode_crockford;
    use http_body_util::BodyExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let real_rainier_path = std::env::var("COGZILLA_REAL_RAINIER_F32").ok();
    let dim: u64 = if real_rainier_path.is_some() { 256 } else { 16 };
    let n_px = (dim * dim) as usize;
    let raw_t0: Vec<u8> = if let Some(p) = real_rainier_path {
        let b = std::fs::read(p).unwrap();
        assert_eq!(b.len(), n_px * 4);
        b
    } else {
        (0..n_px).flat_map(|i| (500.0 + (i as f32) * 10.0).to_le_bytes()).collect()
    };
    let raw_t1: Vec<u8> = raw_t0
        .chunks_exact(4)
        .flat_map(|c| {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let v2 = if dim == 256 {
                if v >= 2200.0 { v } else { f32::NAN }
            } else {
                v + 200.0
            };
            v2.to_le_bytes()
        })
        .collect();

    let (west, south, east, north) = (-121.92_f64, 46.72_f64, -121.62_f64, 46.98_f64);
    let dx = (east - west) / (dim as f64);
    let dy = -(north - south) / (dim as f64);
    let lat_raw: Vec<u8> = (0..dim).flat_map(|r| (north + (r as f64 + 0.5) * dy).to_le_bytes()).collect();
    let lon_raw: Vec<u8> = (0..dim).flat_map(|c| (west + (c as f64 + 0.5) * dx).to_le_bytes()).collect();
    let lat_json = serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3, "node_type": "array", "shape": [dim], "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim] } },
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["lat"], "attributes": { "units": "degrees_north" }
    })).unwrap();
    let lon_json = serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3, "node_type": "array", "shape": [dim], "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim] } },
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["lon"], "attributes": { "units": "degrees_east" }
    })).unwrap();
    let meta_json = serde_json::to_vec(&serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [dim, dim],
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim, dim] } },
        "codecs": [
            { "name": "bytes", "configuration": { "endian": "little" } },
            { "name": "zstd", "configuration": { "level": 3 } }
        ],
        "dimension_names": ["lat", "lon"],
        "fill_value": "NaN",
        "attributes": { "units": "m" }
    }))
    .unwrap();

    let comp_t0 = cogzilla_codec::compress_zstd(&raw_t0, 3).unwrap();
    let comp_t1 = cogzilla_codec::compress_zstd(&raw_t1, 3).unwrap();

    let snap_t0 = [1u8; 12];
    let snap_t1 = [2u8; 12];
    let snap_t0_id = encode_crockford(&snap_t0);
    let snap_t1_id = encode_crockford(&snap_t1);
    let man0 = [10u8; 12];
    let man1 = [11u8; 12];
    let man0_id = encode_crockford(&man0);
    let man1_id = encode_crockford(&man1);
    let chk0 = [20u8; 12];
    let chk1 = [21u8; 12];
    let chk0_id = encode_crockford(&chk0);
    let chk1_id = encode_crockford(&chk1);
    let lat_id = [0xA1u8; 8];
    let lon_id = [0xA2u8; 8];
    let node_id = [0xAAu8; 8];

    let mut routes: std::collections::HashMap<String, Vec<u8>> = std::collections::HashMap::new();
    routes.insert(format!("/repo/snapshots/{snap_t0_id}"), build_ic_snapshot(snap_t0, lat_id, lon_id, node_id, dim, dim, &lat_json, &lon_json, &meta_json, man0));
    routes.insert(format!("/repo/snapshots/{snap_t1_id}"), build_ic_snapshot(snap_t1, lat_id, lon_id, node_id, dim, dim, &lat_json, &lon_json, &meta_json, man1));
    routes.insert(
        format!("/repo/manifests/{man0_id}"),
        build_ic_manifest(man0, vec![
            (lat_id, vec![(vec![0], Some(lat_raw.clone()), None, None)]),
            (lon_id, vec![(vec![0], Some(lon_raw.clone()), None, None)]),
            (node_id, vec![(vec![0, 0], None, Some((chk0, 0, comp_t0.len() as u64)), None)]),
        ]),
    );
    routes.insert(
        format!("/repo/manifests/{man1_id}"),
        build_ic_manifest(man1, vec![
            (lat_id, vec![(vec![0], Some(lat_raw.clone()), None, None)]),
            (lon_id, vec![(vec![0], Some(lon_raw.clone()), None, None)]),
            (node_id, vec![(vec![0, 0], None, Some((chk1, 0, comp_t1.len() as u64)), None)]),
        ]),
    );
    routes.insert(format!("/repo/chunks/{chk0_id}"), comp_t0);
    routes.insert(format!("/repo/chunks/{chk1_id}"), comp_t1);
    routes.insert("/repo/refs/tag.v1.0/ref.json".into(), format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes());
    routes.insert("/repo/refs/branch.main/ref.json".into(), format!(r#"{{"snapshot":"{snap_t1_id}"}}"#).into_bytes());

    // Also test SSRF pivot from remote Icechunk manifest -> file:///etc/passwd
    let snap_ssrf = [3u8; 12];
    let snap_ssrf_id = encode_crockford(&snap_ssrf);
    let man_ssrf = [12u8; 12];
    let man_ssrf_id = encode_crockford(&man_ssrf);
    routes.insert(format!("/repo/snapshots/{snap_ssrf_id}"), build_ic_snapshot(snap_ssrf, lat_id, lon_id, node_id, dim, dim, &lat_json, &lon_json, &meta_json, man_ssrf));
    routes.insert(
        format!("/repo/manifests/{man_ssrf_id}"),
        build_ic_manifest(man_ssrf, vec![
            (lat_id, vec![(vec![0], Some(lat_raw), None, None)]),
            (lon_id, vec![(vec![0], Some(lon_raw), None, None)]),
            (node_id, vec![(vec![0, 0], None, None, Some(("file:///etc/passwd".into(), 0, 16)))]),
        ]),
    );

    let routes = Arc::new(std::sync::Mutex::new(routes));
    let snap_t0_gets = Arc::new(AtomicU64::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let routes_s = Arc::clone(&routes);
    let s0_hits_s = Arc::clone(&snap_t0_gets);
    let t0_snap_path = format!("/repo/snapshots/{snap_t0_id}");

    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else { break; };
            let rh = Arc::clone(&routes_s);
            let s0h = Arc::clone(&s0_hits_s);
            let t0p = t0_snap_path.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = sock.read(&mut buf).await {
                    if n == 0 { break; }
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let mut lines = req.lines();
                    let first = lines.next().unwrap_or("");
                    let target = first.split_whitespace().nth(1).unwrap_or("/");
                    if target == t0p { s0h.fetch_add(1, Ordering::Relaxed); }
                    let mut rng = None;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':') && k.trim().eq_ignore_ascii_case("range") {
                            rng = Some(v.trim().to_string());
                        }
                    }
                    let blob_opt = rh.lock().unwrap().get(target).cloned();
                    let (hdr, body) = if let Some(blob) = blob_opt {
                        if let Some(r) = rng {
                            let (ss, ee) = r.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
                            let s: usize = ss.parse().unwrap();
                            let e: usize = ee.parse::<usize>().unwrap().min(blob.len() - 1);
                            (format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n", blob.len(), e - s + 1), blob[s..=e].to_vec())
                        } else {
                            (format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", blob.len()), blob)
                        }
                    } else {
                        ("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(), Vec::new())
                    };
                    if sock.write_all(hdr.as_bytes()).await.is_err() || (!body.is_empty() && sock.write_all(&body).await.is_err()) {
                        break;
                    }
                }
            });
        }
    });

    let engine = Arc::new(crate::TileEngine::new(8 * 1024 * 1024));
    let repo_url = format!("http://{addr}/repo");

    // 1) Tag v1.0 -> snapshot t0 (baseline Mt. Rainier DEM)
    let r_tag = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&tag=v1.0&variable=elev&colormap_name=terrain&rescale=500,4400")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    let st_t0 = r_tag.status();
    let etag_t0 = r_tag.headers().get(ETAG).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let png_t0 = r_tag.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(st_t0, StatusCode::OK, "r_tag failed: {}", String::from_utf8_lossy(&png_t0));

    // Switch to ?snapshot=<t0> -> reuses cached snapshot (ZERO additional snapshot GETs!), and
    // repeat request with If-None-Match returns 304 Not Modified cleanly with zero network traffic.
    let before_pinned = snap_t0_gets.load(Ordering::Relaxed);
    let r_pinned = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&snapshot={snap_t0_id}&variable=elev&colormap_name=terrain&rescale=500,4400"))
            .body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_pinned.status(), StatusCode::OK);
    let etag_pinned = r_pinned.headers().get(ETAG).unwrap().to_str().unwrap().to_string();
    assert_eq!(snap_t0_gets.load(Ordering::Relaxed), before_pinned, "pinned ?snapshot= must reuse cached snapshot without upstream GETs");
    let r_pinned_304 = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&snapshot={snap_t0_id}&variable=elev&colormap_name=terrain&rescale=500,4400"))
            .header("if-none-match", &etag_pinned)
            .body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_pinned_304.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(snap_t0_gets.load(Ordering::Relaxed), before_pinned);

    // 2) Branch main -> snapshot t1 (must yield distinct ETag & statistics!)
    let r_branch = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&branch=main&variable=elev&colormap_name=plasma&rescale=2200,4400")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    let st_t1 = r_branch.status();
    let etag_t1 = r_branch.headers().get(ETAG).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let png_t1 = r_branch.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(st_t1, StatusCode::OK, "r_branch failed: {}", String::from_utf8_lossy(&png_t1));
    assert_ne!(etag_t0, etag_t1);

    let r_stats0 = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/statistics?url={repo_url}&tag=v1.0&variable=elev")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    let r_stats1 = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/statistics?url={repo_url}&branch=main&variable=elev")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    let s0_json: Value = serde_json::from_slice(&r_stats0.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let s1_json: Value = serde_json::from_slice(&r_stats1.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_ne!(s0_json["b1"]["min"], s1_json["b1"]["min"]);

    // 3) Security & error semantics:
    // Mutual exclusion -> 400
    let r_excl = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/info?url={repo_url}&branch=main&snapshot={snap_t0_id}")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_excl.status(), StatusCode::BAD_REQUEST);
    // Traversal -> 400
    let r_trav = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/info?url={repo_url}&branch=../../etc")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_trav.status(), StatusCode::BAD_REQUEST);
    // Unlistable HTTP branch -> 501
    let r_501 = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/info?url={repo_url}&branch=dev")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_501.status(), StatusCode::NOT_IMPLEMENTED);
    // Remote->local file:// virtual chunk -> 403 Forbidden
    let r_403 = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/preview.png?url={repo_url}&snapshot={snap_ssrf_id}&variable=elev")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_403.status(), StatusCode::FORBIDDEN);

    // 4) Local filesystem branch sequence listing (refs/branch.main/<seq>.json lex-first wins)
    let local_repo = std::env::temp_dir().join("cogzilla_icechunk_local_repo_test");
    let _ = std::fs::remove_dir_all(&local_repo);
    std::fs::create_dir_all(local_repo.join("snapshots")).unwrap();
    std::fs::create_dir_all(local_repo.join("manifests")).unwrap();
    std::fs::create_dir_all(local_repo.join("chunks")).unwrap();
    std::fs::create_dir_all(local_repo.join("refs/branch.main")).unwrap();
    for (k, v) in routes.lock().unwrap().iter() {
        if let Some(rel) = k.strip_prefix("/repo/") {
            if rel.starts_with("refs/branch.") { continue; }
            let dest = local_repo.join(rel);
            std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
            std::fs::write(dest, v).unwrap();
        }
    }
    std::fs::write(local_repo.join("refs/branch.main/00000001.json"), format!(r#"{{"snapshot":"{snap_t1_id}"}}"#)).unwrap();
    std::fs::write(local_repo.join("refs/branch.main/00000002.json"), format!(r#"{{"snapshot":"{snap_t0_id}"}}"#)).unwrap();
    let r_local = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/info?url={}", local_repo.display())).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_local.status(), StatusCode::OK);
    let _ = std::fs::remove_dir_all(&local_repo);

    if let Ok(out_dir) = std::env::var("COGZILLA_ICECHUNK_PREVIEW_DIR") {
        std::fs::write(format!("{out_dir}/demo_714_t0.png"), &png_t0).unwrap();
        std::fs::write(format!("{out_dir}/demo_714_t1.png"), &png_t1).unwrap();
        eprintln!("ICECHUNK_TAG_ETAG={etag_t0}");
        eprintln!("ICECHUNK_BRANCH_ETAG={etag_t1}");
        eprintln!("ICECHUNK_T0_STATS={}", s0_json["b1"]);
        eprintln!("ICECHUNK_T1_STATS={}", s1_json["b1"]);
    }

    srv.abort();
}

fn write_test_zarr_v3(
    dir: &std::path::Path,
    gm_attrs: Value,
    x_vals: &[f64],
    y_vals: &[f64],
    x_units: Option<&str>,
    y_units: Option<&str>,
    data: &[f32],
) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir.join("gm")).unwrap();
    std::fs::create_dir_all(dir.join("x/c")).unwrap();
    std::fs::create_dir_all(dir.join("y/c")).unwrap();
    std::fs::create_dir_all(dir.join("band/c/0")).unwrap();

    let root = serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": {}});
    std::fs::write(dir.join("zarr.json"), serde_json::to_vec(&root).unwrap()).unwrap();

    let gm_meta = serde_json::json!({
        "zarr_format": 3, "node_type": "array", "shape": [],
        "data_type": "int32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
        "chunk_key_encoding": {"name": "default"},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0,
        "attributes": gm_attrs
    });
    std::fs::write(dir.join("gm/zarr.json"), serde_json::to_vec(&gm_meta).unwrap()).unwrap();

    let mut x_attrs = serde_json::Map::new();
    x_attrs.insert("axis".into(), serde_json::json!("X"));
    if let Some(u) = x_units {
        x_attrs.insert("units".into(), serde_json::json!(u));
    }
    let x_meta = serde_json::json!({
        "zarr_format": 3, "node_type": "array", "shape": [x_vals.len()],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [x_vals.len()]}},
        "chunk_key_encoding": {"name": "default"},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0,
        "dimension_names": ["x"],
        "attributes": x_attrs
    });
    std::fs::write(dir.join("x/zarr.json"), serde_json::to_vec(&x_meta).unwrap()).unwrap();
    let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("x/c/0"), x_bytes).unwrap();

    let mut y_attrs = serde_json::Map::new();
    y_attrs.insert("axis".into(), serde_json::json!("Y"));
    if let Some(u) = y_units {
        y_attrs.insert("units".into(), serde_json::json!(u));
    }
    let y_meta = serde_json::json!({
        "zarr_format": 3, "node_type": "array", "shape": [y_vals.len()],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [y_vals.len()]}},
        "chunk_key_encoding": {"name": "default"},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0,
        "dimension_names": ["y"],
        "attributes": y_attrs
    });
    std::fs::write(dir.join("y/zarr.json"), serde_json::to_vec(&y_meta).unwrap()).unwrap();
    let y_bytes: Vec<u8> = y_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("y/c/0"), y_bytes).unwrap();

    let b_meta = serde_json::json!({
        "zarr_format": 3, "node_type": "array", "shape": [y_vals.len(), x_vals.len()],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [y_vals.len(), x_vals.len()]}},
        "chunk_key_encoding": {"name": "default"},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": "NaN",
        "dimension_names": ["y", "x"],
        "attributes": {"grid_mapping": "gm"}
    });
    std::fs::write(dir.join("band/zarr.json"), serde_json::to_vec(&b_meta).unwrap()).unwrap();
    let b_bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("band/c/0/0"), b_bytes).unwrap();
}

#[tokio::test]
async fn zarr_info_point_tiles_support_geos_rad_m_omerc_rotated_pole_and_krovak() {
    use http_body_util::BodyExt;
    let base_tmp = std::env::temp_dir().join(format!("cogzilla_792_zarr_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_tmp);
    std::fs::create_dir_all(&base_tmp).unwrap();
    let engine = Arc::new(TileEngine::new(32 * 1024 * 1024));

    // 1. GOES-16 full-disk geostationary in radians (sweep="x")
    let n = 64usize;
    let span = 0.151_872 * 2.0;
    let dx = span / (n as f64);
    let x_rad: Vec<f64> = (0..n).map(|i| -0.151_872 + (i as f64 + 0.5) * dx).collect();
    let y_rad: Vec<f64> = (0..n).map(|i| 0.151_872 - (i as f64 + 0.5) * dx).collect();
    let d_geos: Vec<f32> = (0..(n * n)).map(|i| (i as f32) + 10.0).collect();
    let dir_geos_rad = base_tmp.join("geos_rad.zarr");
    write_test_zarr_v3(
        &dir_geos_rad,
        serde_json::json!({
            "grid_mapping_name": "geostationary",
            "perspective_point_height": 35_786_023.0,
            "longitude_of_projection_origin": -75.0,
            "sweep_angle_axis": "x",
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_222_101
        }),
        &x_rad,
        &y_rad,
        Some("rad"),
        Some("rad"),
        &d_geos,
    );
    let u_rad = dir_geos_rad.display().to_string();
    let r_info = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/info?url={u_rad}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_info.status(), StatusCode::OK);
    let info: Value = serde_json::from_slice(&r_info.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let wb = info["wgs84_bounds"].as_array().unwrap();
    assert!(wb[0].as_f64().unwrap() < -150.0 && wb[2].as_f64().unwrap() > 0.0, "wgs84_bounds={wb:?}");

    let r_pt = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/point/-75.0,0.0?url={u_rad}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_pt.status(), StatusCode::OK);

    // Horizon-straddling tile (z=4/8/7: lon 0..22.5E, lat 0..21.9N) renders cleanly with Earth+space mask
    let r_tile = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/tiles/WebMercatorQuad/4/8/7.npy?url={u_rad}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_tile.status(), StatusCode::OK);
    let npy = r_tile.into_body().collect().await.unwrap().to_bytes();
    let hdr = npy.iter().position(|&b| b == b'\n').unwrap() + 1;
    let payload = &npy[hdr..];
    let vals: Vec<f32> = payload.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    // Shape is [2, 256, 256]: band 0 = data, band 1 = mask (f32::MAX valid, f32::MIN space)
    let mask_plane = &vals[256 * 256..];
    let n_valid = mask_plane.iter().filter(|&&m| m > 0.0).count();
    assert!(n_valid > 0 && n_valid < 256 * 256, "expected Earth+space mix, got n_valid={n_valid}");

    // 2. Geostationary in metres (sweep="y")
    let x_m: Vec<f64> = x_rad.iter().map(|v| v * 35_785_831.0).collect();
    let y_m: Vec<f64> = y_rad.iter().map(|v| v * 35_785_831.0).collect();
    let dir_geos_m = base_tmp.join("geos_m.zarr");
    write_test_zarr_v3(
        &dir_geos_m,
        serde_json::json!({
            "grid_mapping_name": "geostationary",
            "perspective_point_height": 35_785_831.0,
            "longitude_of_projection_origin": 0.0,
            "sweep_angle_axis": "y"
        }),
        &x_m,
        &y_m,
        Some("m"),
        Some("m"),
        &d_geos,
    );
    let u_m = dir_geos_m.display().to_string();
    let r_pt_m = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/point/0.0,0.0?url={u_m}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_pt_m.status(), StatusCode::OK);

    // 3. Rotated pole with 0..360 rlon [331.75..363.25] covering Central Europe (10E, 50N)
    let rlon: Vec<f64> = (0..n).map(|i| 331.75 + i as f64 * 0.5).collect();
    let rlat: Vec<f64> = (0..n).map(|i| 15.0 - i as f64 * 0.5).collect();
    let dir_rot = base_tmp.join("rotated.zarr");
    write_test_zarr_v3(
        &dir_rot,
        serde_json::json!({
            "grid_mapping_name": "rotated_latitude_longitude",
            "grid_north_pole_latitude": 39.25,
            "grid_north_pole_longitude": -162.0,
            "north_pole_grid_longitude": 0.0
        }),
        &rlon,
        &rlat,
        Some("degrees"),
        Some("degrees"),
        &d_geos,
    );
    let u_rot = dir_rot.display().to_string();
    let r_pt_rot = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/point/10.0,50.0?url={u_rot}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_pt_rot.status(), StatusCode::OK);
    let r_tile_rot = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/tiles/WebMercatorQuad/5/16/10.png?url={u_rot}&variable=band&rescale=0,5000")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_tile_rot.status(), StatusCode::OK);

    // 4. Oblique Mercator (CF "oblique_mercator")
    let crs_om = cogzilla_proj::CrsModel::from_epsg(26931).unwrap();
    let (jx, jy) = crs_om.from_lonlat_deg(-134.42, 58.30);
    let x_om: Vec<f64> = (0..n).map(|i| jx - 16_000.0 + (i as f64 + 0.5) * 500.0).collect();
    let y_om: Vec<f64> = (0..n).map(|i| jy + 16_000.0 - (i as f64 + 0.5) * 500.0).collect();
    let dir_om = base_tmp.join("omerc.zarr");
    write_test_zarr_v3(
        &dir_om,
        serde_json::json!({
            "grid_mapping_name": "oblique_mercator",
            "latitude_of_projection_origin": 57.0,
            "longitude_of_projection_origin": -133.666_666_666_667,
            "azimuth_of_central_line": 323.130_102_361_111,
            "rectified_grid_angle": 323.130_102_361_111,
            "scale_factor_at_projection_origin": 0.9999,
            "false_easting": 5_000_000.0,
            "false_northing": -5_000_000.0,
            "no_uoff": true,
            "semi_major_axis": 6_378_137.0,
            "inverse_flattening": 298.257_222_101
        }),
        &x_om,
        &y_om,
        Some("m"),
        Some("m"),
        &d_geos,
    );
    let u_om = dir_om.display().to_string();
    let r_pt_om = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/point/-134.42,58.30?url={u_om}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_pt_om.status(), StatusCode::OK);

    // 5. Krovak (CF "krovak" with EPSG:5514 WKT) over Prague (14.42E, 50.08N)
    let crs_kr = cogzilla_proj::CrsModel::from_epsg(5514).unwrap();
    let (kx, ky) = crs_kr.from_lonlat_deg(14.42, 50.08);
    let x_kr: Vec<f64> = (0..n).map(|i| kx - 16_000.0 + (i as f64 + 0.5) * 500.0).collect();
    let y_kr: Vec<f64> = (0..n).map(|i| ky + 16_000.0 - (i as f64 + 0.5) * 500.0).collect();
    let dir_kr = base_tmp.join("krovak.zarr");
    write_test_zarr_v3(
        &dir_kr,
        serde_json::json!({
            "grid_mapping_name": "krovak",
            "crs_wkt": "PROJCRS[\"S-JTSK / Krovak East North\",ID[\"EPSG\",5514]]"
        }),
        &x_kr,
        &y_kr,
        Some("m"),
        Some("m"),
        &d_geos,
    );
    let u_kr = dir_kr.display().to_string();
    let r_pt_kr = super::super::handle_request(
        engine.clone(),
        Request::builder().uri(format!("/zarr/point/14.42,50.08?url={u_kr}&variable=band")).body(Full::new(Bytes::new())).unwrap(),
    ).await.unwrap();
    assert_eq!(r_pt_kr.status(), StatusCode::OK);

    let _ = std::fs::remove_dir_all(&base_tmp);
}
