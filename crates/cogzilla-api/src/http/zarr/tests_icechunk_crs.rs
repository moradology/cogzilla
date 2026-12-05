#![cfg(test)]
//! Unit tests for Icechunk HTTP versioning/caching/ETag/security and projected Zarr CRSs.

use super::tests::{read_npy_f32, spawn_mock_http_server, zarr_get, zarr_req};
use super::*;
use crate::engine::TileEngine;
use hyper::header::ETAG;
use hyper::{Method, StatusCode};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// Compact back-to-front FlatBuffer encoder for HTTP Icechunk v1 tests.
struct TestFb {
    buf: Vec<u8>,
    head: usize,
}

impl TestFb {
    fn new() -> Self { Self { buf: vec![0u8; 64 * 1024], head: 64 * 1024 } }
    fn dist(&self) -> usize { self.buf.len() - self.head }
    fn push_zeros(&mut self, n: usize) { self.head -= n; self.buf[self.head..self.head + n].fill(0); }
    fn align(&mut self, a: usize) { let rem = self.dist() % a; if rem != 0 { self.push_zeros(a - rem); } }
    fn push_raw(&mut self, b: &[u8]) -> usize {
        self.head -= b.len();
        self.buf[self.head..self.head + b.len()].copy_from_slice(b);
        self.dist()
    }
    fn finish(mut self, root: usize) -> Vec<u8> {
        self.align(4);
        let rel = (self.dist() + 4 - root) as u32;
        self.push_raw(&rel.to_le_bytes());
        self.buf[self.head..].to_vec()
    }
    fn push_str(&mut self, s: &str) -> usize {
        self.align(4);
        self.push_zeros((4 - ((s.len() + 1) % 4)) % 4);
        self.push_raw(&[0]);
        self.push_raw(s.as_bytes());
        self.push_raw(&(s.len() as u32).to_le_bytes())
    }
    fn push_bytes(&mut self, b: &[u8]) -> usize {
        self.align(4);
        self.push_zeros((4 - (b.len() % 4)) % 4);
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
        let mut foffs = HashMap::new();
        let mut cur = 4usize;
        for (vt, data, ind) in fields {
            let align = if ind.is_some() || data.len() >= 4 { if ind.is_none() && data.len() >= 8 { 8 } else { 4 } } else { 1 };
            cur = cur.div_ceil(align) * align;
            foffs.insert(*vt, cur);
            cur += if ind.is_some() { 4 } else { data.len() };
        }
        let tlen = cur.div_ceil(8) * 8;
        self.align(8);
        self.push_zeros(tlen);
        let (tp, td) = (self.head, self.dist());
        for (vt, data, ind) in fields {
            let off = foffs[vt];
            if let Some(t) = ind {
                self.buf[tp + off..tp + off + 4].copy_from_slice(&((td - off - *t) as u32).to_le_bytes());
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
        self.buf[tp..tp + 4].copy_from_slice(&((vd as isize - td as isize) as i32).to_le_bytes());
        td
    }
}

fn wrap_ic_zstd(file_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(39 + payload.len());
    out.extend_from_slice("ICE\u{1f9ca}CHUNK".as_bytes());
    out.extend_from_slice(b"cogzilla-test           ");
    out.extend_from_slice(&[1, file_type, 1]);
    out.extend_from_slice(&cogzilla_tiler::deps::codec::compress_zstd(payload, 3).unwrap());
    out
}

enum IcChunkRef {
    Inline(Vec<u8>),
    Native([u8; 12], u64, u64),
    Virtual(String, u64, u64),
}

type IcArrayChunks = ([u8; 8], Vec<(Vec<u32>, IcChunkRef)>);

fn build_ic_manifest(mid: [u8; 12], arr_chunks: Vec<IcArrayChunks>) -> Vec<u8> {
    let mut fb = TestFb::new();
    let am_tabs: Vec<usize> = arr_chunks
        .into_iter()
        .map(|(node_id, chunks)| {
            let ctabs: Vec<usize> = chunks
                .into_iter()
                .map(|(idx, cref)| {
                    let ip = fb.push_u32_vec(&idx);
                    match cref {
                        IcChunkRef::Inline(b) => {
                            let dp = fb.push_bytes(&b);
                            fb.push_table(6, &[(4, vec![], Some(ip)), (6, vec![], Some(dp))])
                        }
                        IcChunkRef::Native(cid, off, len) => fb.push_table(
                            12,
                            &[(4, vec![], Some(ip)), (8, off.to_le_bytes().into(), None), (10, len.to_le_bytes().into(), None), (12, cid.into(), None)],
                        ),
                        IcChunkRef::Virtual(loc, off, len) => {
                            let lp = fb.push_str(&loc);
                            fb.push_table(
                                14,
                                &[(4, vec![], Some(ip)), (8, off.to_le_bytes().into(), None), (10, len.to_le_bytes().into(), None), (14, vec![], Some(lp))],
                            )
                        }
                    }
                })
                .collect();
            let cvec = fb.push_table_vec(&ctabs);
            fb.push_table(6, &[(4, node_id.into(), None), (6, vec![], Some(cvec))])
        })
        .collect();
    let avec = fb.push_table_vec(&am_tabs);
    let root = fb.push_table(6, &[(4, mid.into(), None), (6, vec![], Some(avec))]);
    wrap_ic_zstd(2, &fb.finish(root))
}

struct IcSnapshotSpec<'a> {
    sid: [u8; 12],
    lat_id: [u8; 8],
    lon_id: [u8; 8],
    elev_id: [u8; 8],
    w: u64,
    h: u64,
    lat_json: &'a [u8],
    lon_json: &'a [u8],
    elev_json: &'a [u8],
    mid: [u8; 12],
}

fn build_ic_snapshot(spec: &IcSnapshotSpec<'_>) -> Vec<u8> {
    let IcSnapshotSpec { sid, lat_id, lon_id, elev_id, w, h, lat_json, lon_json, elev_json, mid } = *spec;
    let mut fb = TestFb::new();
    let (rp, rud, gt) = (fb.push_str("/"), fb.push_bytes(br#"{"attributes":{}}"#), fb.push_table(4, &[]));
    let mut ntabs = vec![fb.push_table(
        12,
        &[(4, vec![0; 8], None), (6, vec![], Some(rp)), (8, vec![], Some(rud)), (10, vec![2], None), (12, vec![], Some(gt))],
    )];
    let mut push_arr = |nid: [u8; 8], path: &str, shape: &[u64], dims: &[&str], ud_bytes: &[u8]| {
        let dim_bytes: Vec<[u8; 16]> = shape.iter().map(|&s| {
            let mut d = [0u8; 16];
            d[..8].copy_from_slice(&s.to_le_bytes());
            d[8..12].copy_from_slice(&1u32.to_le_bytes());
            d
        }).collect();
        let svec = fb.push_struct_vec(&dim_bytes.iter().map(|d| d.as_slice()).collect::<Vec<_>>());
        let dn_tabs: Vec<usize> = dims.iter().map(|&nm| { let ns = fb.push_str(nm); fb.push_table(4, &[(4, vec![], Some(ns))]) }).collect();
        let dvec = fb.push_table_vec(&dn_tabs);
        let e_bytes: Vec<[u8; 8]> = shape.iter().map(|_| [0, 0, 0, 0, 1, 0, 0, 0]).collect();
        let exv = fb.push_struct_vec(&e_bytes.iter().map(|e| e.as_slice()).collect::<Vec<_>>());
        let mr = fb.push_table(6, &[(4, mid.into(), None), (6, vec![], Some(exv))]);
        let mvec = fb.push_table_vec(&[mr]);
        let ad = fb.push_table(8, &[(4, vec![], Some(svec)), (6, vec![], Some(dvec)), (8, vec![], Some(mvec))]);
        let (ap, aud) = (fb.push_str(path), fb.push_bytes(ud_bytes));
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
    use cogzilla_tiler::deps::zarr::icechunk::encode_crockford;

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
            (if dim == 256 { if v >= 2200.0 { v } else { f32::NAN } } else { v + 200.0 }).to_le_bytes()
        })
        .collect();

    let (west, south, east, north) = (-121.92_f64, 46.72_f64, -121.62_f64, 46.98_f64);
    let (dx, dy) = ((east - west) / (dim as f64), -(north - south) / (dim as f64));
    let lat_raw: Vec<u8> = (0..dim).flat_map(|r| (north + (r as f64 + 0.5) * dy).to_le_bytes()).collect();
    let lon_raw: Vec<u8> = (0..dim).flat_map(|c| (west + (c as f64 + 0.5) * dx).to_le_bytes()).collect();
    let coord_json = |name: &str, units: &str| {
        serde_json::to_vec(&json!({
            "zarr_format": 3, "node_type": "array", "shape": [dim], "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim] } },
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": [name], "attributes": { "units": units }
        }))
        .unwrap()
    };
    let (lat_json, lon_json) = (coord_json("lat", "degrees_north"), coord_json("lon", "degrees_east"));
    let meta_json = serde_json::to_vec(&json!({
        "zarr_format": 3, "node_type": "array", "shape": [dim, dim], "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [dim, dim] } },
        "codecs": [
            { "name": "bytes", "configuration": { "endian": "little" } },
            { "name": "zstd", "configuration": { "level": 3 } }
        ],
        "dimension_names": ["lat", "lon"], "fill_value": "NaN", "attributes": { "units": "m" }
    }))
    .unwrap();

    let (comp_t0, comp_t1) = (cogzilla_tiler::deps::codec::compress_zstd(&raw_t0, 3).unwrap(), cogzilla_tiler::deps::codec::compress_zstd(&raw_t1, 3).unwrap());
    let (snap_t0, snap_t1, snap_ssrf) = ([1u8; 12], [2u8; 12], [3u8; 12]);
    let (man0, man1, man_ssrf) = ([10u8; 12], [11u8; 12], [12u8; 12]);
    let (chk0, chk1) = ([20u8; 12], [21u8; 12]);
    let (snap_t0_id, snap_t1_id, snap_ssrf_id) = (encode_crockford(&snap_t0), encode_crockford(&snap_t1), encode_crockford(&snap_ssrf));
    let (lat_id, lon_id, node_id) = ([0xA1u8; 8], [0xA2u8; 8], [0xAAu8; 8]);

    let snap_t0_gets = Arc::new(AtomicU64::new(0));
    let s0_hits = Arc::clone(&snap_t0_gets);
    let t0_snap_path = format!("/repo/snapshots/{snap_t0_id}");
    let t0_snap_path_srv = t0_snap_path.clone();

    let (addr, routes, srv) = spawn_mock_http_server(
        |_| {
            let mut r = HashMap::new();
            let mk_man = |mid: [u8; 12], elev_ref: IcChunkRef| {
                build_ic_manifest(mid, vec![
                    (lat_id, vec![(vec![0], IcChunkRef::Inline(lat_raw.clone()))]),
                    (lon_id, vec![(vec![0], IcChunkRef::Inline(lon_raw.clone()))]),
                    (node_id, vec![(vec![0, 0], elev_ref)]),
                ])
            };
            for (sid, sid_s, mid) in [(snap_t0, &snap_t0_id, man0), (snap_t1, &snap_t1_id, man1), (snap_ssrf, &snap_ssrf_id, man_ssrf)] {
                r.insert(format!("/repo/snapshots/{sid_s}"), build_ic_snapshot(&IcSnapshotSpec { sid, lat_id, lon_id, elev_id: node_id, w: dim, h: dim, lat_json: &lat_json, lon_json: &lon_json, elev_json: &meta_json, mid }));
            }
            r.insert(format!("/repo/manifests/{}", encode_crockford(&man0)), mk_man(man0, IcChunkRef::Native(chk0, 0, comp_t0.len() as u64)));
            r.insert(format!("/repo/manifests/{}", encode_crockford(&man1)), mk_man(man1, IcChunkRef::Native(chk1, 0, comp_t1.len() as u64)));
            r.insert(format!("/repo/manifests/{}", encode_crockford(&man_ssrf)), mk_man(man_ssrf, IcChunkRef::Virtual("file:///etc/passwd".into(), 0, 16)));
            r.insert(format!("/repo/chunks/{}", encode_crockford(&chk0)), comp_t0);
            r.insert(format!("/repo/chunks/{}", encode_crockford(&chk1)), comp_t1);
            r.insert("/repo/refs/tag.v1.0/ref.json".into(), format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes());
            r.insert("/repo/refs/branch.main/ref.json".into(), format!(r#"{{"snapshot":"{snap_t1_id}"}}"#).into_bytes());
            r
        },
        None,
        move |_, path, _| {
            if path == t0_snap_path_srv { s0_hits.fetch_add(1, Ordering::Relaxed); }
        },
    )
    .await;

    let engine = Arc::new(crate::TileEngine::new(8 * 1024 * 1024));
    let repo_url = format!("http://{addr}/repo");

    // 1) Tag v1.0 -> snapshot t0, then pinned ?snapshot=<t0> reuses cache & If-None-Match -> 304
    let (st_t0, hdrs_t0, png_t0) = zarr_get(&engine, &format!("/zarr/preview.png?url={repo_url}&tag=v1.0&variable=elev&colormap_name=terrain&rescale=500,4400")).await;
    assert_eq!(st_t0, StatusCode::OK, "r_tag failed: {}", String::from_utf8_lossy(&png_t0));
    let etag_t0 = hdrs_t0.get(ETAG).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();

    let before_pinned = snap_t0_gets.load(Ordering::Relaxed);
    let pinned_uri = format!("/zarr/preview.png?url={repo_url}&snapshot={snap_t0_id}&variable=elev&colormap_name=terrain&rescale=500,4400");
    let (st_p, hdrs_p, _) = zarr_get(&engine, &pinned_uri).await;
    assert_eq!(st_p, StatusCode::OK);
    let etag_pinned = hdrs_p.get(ETAG).unwrap().to_str().unwrap().to_string();
    assert_eq!(snap_t0_gets.load(Ordering::Relaxed), before_pinned, "pinned ?snapshot= must reuse cached snapshot");
    let (st_304, _, _) = zarr_req(&engine, Method::GET, &pinned_uri, Some(("if-none-match", &etag_pinned)), Bytes::new()).await;
    assert_eq!(st_304, StatusCode::NOT_MODIFIED);
    assert_eq!(snap_t0_gets.load(Ordering::Relaxed), before_pinned);

    // 2) Branch main -> snapshot t1 yields distinct ETag & statistics
    let (st_t1, hdrs_t1, png_t1) = zarr_get(&engine, &format!("/zarr/preview.png?url={repo_url}&branch=main&variable=elev&colormap_name=plasma&rescale=2200,4400")).await;
    assert_eq!(st_t1, StatusCode::OK, "r_branch failed: {}", String::from_utf8_lossy(&png_t1));
    let etag_t1 = hdrs_t1.get(ETAG).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    assert_ne!(etag_t0, etag_t1);

    let (_, _, s0_b) = zarr_get(&engine, &format!("/zarr/statistics?url={repo_url}&tag=v1.0&variable=elev")).await;
    let (_, _, s1_b) = zarr_get(&engine, &format!("/zarr/statistics?url={repo_url}&branch=main&variable=elev")).await;
    let (s0_json, s1_json): (Value, Value) = (serde_json::from_slice(&s0_b).unwrap(), serde_json::from_slice(&s1_b).unwrap());
    assert_ne!(s0_json["b1"]["min"], s1_json["b1"]["min"]);

    // 3) Security & error semantics: mutual exclusion (400), traversal (400), unlistable branch (501), SSRF file:// (403)
    for (uri, want) in [
        (format!("/zarr/info?url={repo_url}&branch=main&snapshot={snap_t0_id}"), StatusCode::BAD_REQUEST),
        (format!("/zarr/info?url={repo_url}&branch=../../etc"), StatusCode::BAD_REQUEST),
        (format!("/zarr/info?url={repo_url}&branch=dev"), StatusCode::NOT_IMPLEMENTED),
        (format!("/zarr/preview.png?url={repo_url}&snapshot={snap_ssrf_id}&variable=elev"), StatusCode::FORBIDDEN),
    ] {
        assert_eq!(zarr_get(&engine, &uri).await.0, want, "{uri}");
    }

    // 4) Local filesystem branch sequence listing (refs/branch.main/<seq>.json lex-first wins)
    let local_repo = std::env::temp_dir().join("cogzilla_icechunk_local_repo_test");
    let _ = std::fs::remove_dir_all(&local_repo);
    for sub in ["snapshots", "manifests", "chunks", "refs/branch.main"] {
        std::fs::create_dir_all(local_repo.join(sub)).unwrap();
    }
    for (k, v) in routes.iter() {
        if let Some(rel) = k.strip_prefix("/repo/") && !rel.starts_with("refs/branch.") {
            let dest = local_repo.join(rel);
            std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
            std::fs::write(dest, v).unwrap();
        }
    }
    // Start branch main at t0, read both branch and pinned t0, then advance branch head to t1
    // and verify branch observes t1 while pinned ?snapshot=t0 still reads t0's original bytes.
    std::fs::write(local_repo.join("refs/branch.main/00000002.json"), format!(r#"{{"snapshot":"{snap_t0_id}"}}"#)).unwrap();
    let local_url = local_repo.display().to_string();
    let (_, _, branch_before) = zarr_get(&engine, &format!("/zarr/statistics?url={local_url}&branch=main&variable=elev")).await;
    let (_, _, pinned_before) = zarr_get(&engine, &format!("/zarr/statistics?url={local_url}&snapshot={snap_t0_id}&variable=elev")).await;
    let branch_before_v: Value = serde_json::from_slice(&branch_before).unwrap();
    let pinned_before_v: Value = serde_json::from_slice(&pinned_before).unwrap();
    assert_eq!(branch_before_v["b1"]["min"], pinned_before_v["b1"]["min"]);

    std::fs::write(local_repo.join("refs/branch.main/00000001.json"), format!(r#"{{"snapshot":"{snap_t1_id}"}}"#)).unwrap();
    let (_, _, branch_after) = zarr_get(&engine, &format!("/zarr/statistics?url={local_url}&branch=main&variable=elev")).await;
    let (_, _, pinned_after) = zarr_get(&engine, &format!("/zarr/statistics?url={local_url}&snapshot={snap_t0_id}&variable=elev")).await;
    let branch_after_v: Value = serde_json::from_slice(&branch_after).unwrap();
    let pinned_after_v: Value = serde_json::from_slice(&pinned_after).unwrap();
    assert_ne!(branch_after_v["b1"]["min"], pinned_before_v["b1"]["min"], "branch head advance must reflect t1");
    assert_eq!(pinned_after_v["b1"]["min"], pinned_before_v["b1"]["min"], "pinned snapshot must stay on t0 after branch advance");
    assert_eq!(zarr_get(&engine, &format!("/zarr/info?url={local_url}")).await.0, StatusCode::OK);
    let _ = std::fs::remove_dir_all(&local_repo);

    if let Ok(out_dir) = std::env::var("COGZILLA_ICECHUNK_PREVIEW_DIR") {
        std::fs::write(format!("{out_dir}/demo_714_t0.png"), &png_t0).unwrap();
        std::fs::write(format!("{out_dir}/demo_714_t1.png"), &png_t1).unwrap();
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
    for sub in ["gm", "x/c", "y/c", "band/c/0"] {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
    }
    let write_json = |rel: &str, v: Value| std::fs::write(dir.join(rel), serde_json::to_vec(&v).unwrap()).unwrap();
    write_json("zarr.json", json!({"zarr_format": 3, "node_type": "group", "attributes": {}}));
    write_json("gm/zarr.json", super::test_fixtures::zarr_v3_array_meta(&[], "int32", &[], json!(0), gm_attrs));
    for (name, axis, vals, units) in [("x", "X", x_vals, x_units), ("y", "Y", y_vals, y_units)] {
        let mut attrs = serde_json::Map::from_iter([("axis".into(), json!(axis))]);
        if let Some(u) = units { attrs.insert("units".into(), json!(u)); }
        write_json(
            &format!("{name}/zarr.json"),
            super::test_fixtures::zarr_v3_array_meta(&[vals.len()], "float64", &[name], json!(0.0), Value::Object(attrs)),
        );
        std::fs::write(dir.join(format!("{name}/c/0")), vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    }
    write_json(
        "band/zarr.json",
        super::test_fixtures::zarr_v3_array_meta(&[y_vals.len(), x_vals.len()], "float32", &["y", "x"], json!("NaN"), json!({"grid_mapping": "gm"})),
    );
    std::fs::write(dir.join("band/c/0/0"), data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
}

#[tokio::test]
async fn zarr_info_point_tiles_support_geos_rad_m_omerc_rotated_pole_and_krovak() {
    let base_tmp = std::env::temp_dir().join(format!("cogzilla_792_zarr_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_tmp);
    std::fs::create_dir_all(&base_tmp).unwrap();
    let engine = Arc::new(TileEngine::new(32 * 1024 * 1024));

    let n = 64usize;
    let dx = 0.151_872 * 2.0 / (n as f64);
    let x_rad: Vec<f64> = (0..n).map(|i| -0.151_872 + (i as f64 + 0.5) * dx).collect();
    let y_rad: Vec<f64> = (0..n).map(|i| 0.151_872 - (i as f64 + 0.5) * dx).collect();
    let d_geos: Vec<f32> = (0..(n * n)).map(|i| (i as f32) + 10.0).collect();

    let (jx, jy) = cogzilla_tiler::deps::proj::CrsModel::from_epsg(26931).unwrap().from_lonlat_deg(-134.42, 58.30);
    let (kx, ky) = cogzilla_tiler::deps::proj::CrsModel::from_epsg(5514).unwrap().from_lonlat_deg(14.42, 50.08);
    let grid500 = |cx: f64, cy: f64| -> (Vec<f64>, Vec<f64>) {
        ((0..n).map(|i| cx - 16_000.0 + (i as f64 + 0.5) * 500.0).collect(),
         (0..n).map(|i| cy + 16_000.0 - (i as f64 + 0.5) * 500.0).collect())
    };
    let (x_om, y_om) = grid500(jx, jy);
    let (x_kr, y_kr) = grid500(kx, ky);
    let x_m: Vec<f64> = x_rad.iter().map(|v| v * 35_785_831.0).collect();
    let y_m: Vec<f64> = y_rad.iter().map(|v| v * 35_785_831.0).collect();
    let rlon: Vec<f64> = (0..n).map(|i| 331.75 + i as f64 * 0.5).collect();
    let rlat: Vec<f64> = (0..n).map(|i| 15.0 - i as f64 * 0.5).collect();

    type GridMappingCase<'a> = (&'a str, Value, &'a [f64], &'a [f64], &'a str, &'a str);
    let cases: [GridMappingCase<'_>; 5] = [
        ("geos_rad.zarr", json!({ "grid_mapping_name": "geostationary", "perspective_point_height": 35_786_023.0, "longitude_of_projection_origin": -75.0, "sweep_angle_axis": "x", "semi_major_axis": 6_378_137.0, "inverse_flattening": 298.257_222_101 }), &x_rad, &y_rad, "rad", "-75.0,0.0"),
        ("geos_m.zarr", json!({ "grid_mapping_name": "geostationary", "perspective_point_height": 35_785_831.0, "longitude_of_projection_origin": 0.0, "sweep_angle_axis": "y" }), &x_m, &y_m, "m", "0.0,0.0"),
        ("rotated.zarr", json!({ "grid_mapping_name": "rotated_latitude_longitude", "grid_north_pole_latitude": 39.25, "grid_north_pole_longitude": -162.0, "north_pole_grid_longitude": 0.0 }), &rlon, &rlat, "degrees", "10.0,50.0"),
        ("omerc.zarr", json!({ "grid_mapping_name": "oblique_mercator", "latitude_of_projection_origin": 57.0, "longitude_of_projection_origin": -133.666_666_666_667, "azimuth_of_central_line": 323.130_102_361_111, "rectified_grid_angle": 323.130_102_361_111, "scale_factor_at_projection_origin": 0.9999, "false_easting": 5_000_000.0, "false_northing": -5_000_000.0, "no_uoff": true, "semi_major_axis": 6_378_137.0, "inverse_flattening": 298.257_222_101 }), &x_om, &y_om, "m", "-134.42,58.30"),
        ("krovak.zarr", json!({ "grid_mapping_name": "krovak", "crs_wkt": "PROJCRS[\"S-JTSK / Krovak East North\",ID[\"EPSG\",5514]]" }), &x_kr, &y_kr, "m", "14.42,50.08"),
    ];
    for (name, gm, xs, ys, unit, pt) in cases {
        let dir = base_tmp.join(name);
        write_test_zarr_v3(&dir, gm, xs, ys, Some(unit), Some(unit), &d_geos);
        let u = dir.display().to_string();
        assert_eq!(zarr_get(&engine, &format!("/zarr/point/{pt}?url={u}&variable=band")).await.0, StatusCode::OK, "{name}");
        if name == "geos_rad.zarr" {
            let (st, _, body) = zarr_get(&engine, &format!("/zarr/info?url={u}&variable=band")).await;
            assert_eq!(st, StatusCode::OK);
            let wb = serde_json::from_slice::<Value>(&body).unwrap()["wgs84_bounds"].as_array().unwrap().clone();
            assert!(wb[0].as_f64().unwrap() < -150.0 && wb[2].as_f64().unwrap() > 0.0, "wgs84_bounds={wb:?}");
            // Horizon-straddling tile (z=4/8/7) renders cleanly with Earth+space mask
            let (st_t, _, npy) = zarr_get(&engine, &format!("/zarr/tiles/WebMercatorQuad/4/8/7.npy?url={u}&variable=band")).await;
            assert_eq!(st_t, StatusCode::OK);
            let n_valid = read_npy_f32(&npy)[256 * 256..].iter().filter(|&&m| m > 0.0).count();
            assert!(n_valid > 0 && n_valid < 256 * 256, "expected Earth+space mix, got n_valid={n_valid}");
        } else if name == "rotated.zarr" {
            assert_eq!(zarr_get(&engine, &format!("/zarr/tiles/WebMercatorQuad/5/16/10.png?url={u}&variable=band&rescale=0,5000")).await.0, StatusCode::OK);
        }
    }
    let _ = std::fs::remove_dir_all(&base_tmp);
}

#[tokio::test]
async fn reopen_same_icechunk_snapshot_after_config_yaml_change_sees_updated_config_1703() {
    use cogzilla_tiler::deps::zarr::ZarrStore as _;
    use cogzilla_tiler::deps::zarr::icechunk::{IcechunkRef, encode_crockford};
    use cogzilla_tiler::zarr::{ZarrCaches, open_store_and_hierarchy_with_ref};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let snap_bytes_id = [7u8; 12];
    let man_bytes_id = [17u8; 12];
    let (lat_id, lon_id, elev_id) = ([0xB1u8; 8], [0xB2u8; 8], [0xB3u8; 8]);
    let snap_id = encode_crockford(&snap_bytes_id);
    let man_id = encode_crockford(&man_bytes_id);

    let coord_json = |name: &str| {
        serde_json::to_vec(&json!({
            "zarr_format": 3, "node_type": "array", "shape": [2], "data_type": "float64",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2] } },
            "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
            "dimension_names": [name]
        }))
        .unwrap()
    };
    let lat_json = coord_json("lat");
    let lon_json = coord_json("lon");
    let elev_json = serde_json::to_vec(&json!({
        "zarr_format": 3, "node_type": "array", "shape": [2, 2], "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["lat", "lon"], "fill_value": "NaN"
    }))
    .unwrap();

    let snapshot_payload = build_ic_snapshot(&IcSnapshotSpec {
        sid: snap_bytes_id,
        lat_id,
        lon_id,
        elev_id,
        w: 2,
        h: 2,
        lat_json: &lat_json,
        lon_json: &lon_json,
        elev_json: &elev_json,
        mid: man_bytes_id,
    });
    let manifest_payload = build_ic_manifest(
        man_bytes_id,
        vec![(
            elev_id,
            vec![(
                vec![0, 0],
                IcChunkRef::Virtual("https://v2.example/chunk.bin".into(), 0, 16),
            )],
        )],
    );

    let config_state = Arc::new(std::sync::Mutex::new((
        "\"cfg-v1\"".to_string(),
        b"virtual_chunk_containers:\n  - url_prefix: https://v1.example/\n".to_vec(),
    )));
    let mut static_objects: HashMap<String, Vec<u8>> = HashMap::new();
    static_objects.insert(format!("/ice/snapshots/{snap_id}"), snapshot_payload);
    static_objects.insert(format!("/ice/manifests/{man_id}"), manifest_payload);
    let objects = Arc::new(static_objects);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let cfg_srv = Arc::clone(&config_state);
    let objs_srv = Arc::clone(&objects);
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let cfg_srv = Arc::clone(&cfg_srv);
            let objs_srv = Arc::clone(&objs_srv);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 4096];
                let n = match sock.read(&mut buf).await {
                    Ok(n) if n > 0 => n,
                    _ => return,
                };
                let req = String::from_utf8_lossy(&buf[..n]);
                let first = req.lines().next().unwrap_or("");
                let mut parts = first.split_whitespace();
                let method = parts.next().unwrap_or("GET");
                let path = parts.next().unwrap_or("/");
                if path == "/ice/config.yaml" {
                    let (etag, body) = cfg_srv.lock().unwrap().clone();
                    let send_body = if method == "HEAD" { Vec::new() } else { body };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nETag: {etag}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        send_body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.write_all(&send_body).await;
                    return;
                }
                if let Some(body) = objs_srv.get(path) {
                    let send_body = if method == "HEAD" { &[][..] } else { body.as_slice() };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        send_body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.write_all(send_body).await;
                    return;
                }
                let _ = sock
                    .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await;
            });
        }
    });

    let mut store = cogzilla_tiler::deps::io::CogStore::new(1024 * 1024);
    store.remote_cache_ttl = std::time::Duration::ZERO;
    let caches = Arc::new(ZarrCaches::default());
    let repo_url = format!("http://{addr}/ice");
    let ice_ref = IcechunkRef::Snapshot(snap_id.clone());

    // 1. Open snapshot with config.yaml allowing only https://v1.example/.
    //    The manifest's virtual chunk points to https://v2.example/chunk.bin -> Forbidden!
    let (adapter1, _h1, val1) =
        open_store_and_hierarchy_with_ref(&store, &caches, &repo_url, &ice_ref)
            .await
            .expect("initial Icechunk open");
    let res1 = adapter1
        .virtual_resolver()
        .expect("Icechunk virtual resolver")
        .resolve_chunk("elev/c/0/0")
        .await;
    assert!(
        matches!(res1, Err(cogzilla_tiler::deps::zarr::ZarrError::Forbidden(_))),
        "v2 chunk must be forbidden under v1 config.yaml, got {res1:?}"
    );

    // 2. Update mutable config.yaml in place WITHOUT changing snapshot_id.
    *config_state.lock().unwrap() = (
        "\"cfg-v2\"".to_string(),
        b"virtual_chunk_containers:\n  - url_prefix: https://v2.example/\n".to_vec(),
    );

    // 3. Reopen the EXACT same snapshot_id with the same `caches`: must NOT serve stale
    //    config.yaml from `remote_chunks` or a stale `caches.hierarchies` entry.
    let (adapter2, _h2, val2) =
        open_store_and_hierarchy_with_ref(&store, &caches, &repo_url, &ice_ref)
            .await
            .expect("reopen Icechunk snapshot after config.yaml change");
    assert_ne!(val1, val2, "validator must reflect updated config.yaml");
    let res2 = adapter2
        .virtual_resolver()
        .expect("Icechunk virtual resolver")
        .resolve_chunk("elev/c/0/0")
        .await
        .expect("v2 chunk must be allowed under updated config.yaml");
    assert!(
        matches!(
            res2,
            Some(cogzilla_tiler::deps::zarr::ChunkLocation::ByteRange { ref uri, .. })
                if uri.as_ref() == "https://v2.example/chunk.bin"
        ),
        "expected resolved virtual chunk for v2.example, got {res2:?}"
    );

    srv.abort();
}

/// Regression (#1703, Wave 2 BLOCKER #8): warming an allowed Icechunk virtual chunk through the
/// full read/decoded-cache path and then revoking container access in `config.yaml` for the exact
/// same `snapshot_id` MUST deny access instead of serving a stale decoded-chunk cache hit.
#[tokio::test]
async fn icechunk_revoked_config_does_not_hit_stale_decoded_chunk_cache_1703() {
    use cogzilla_tiler::deps::zarr::icechunk::{IcechunkRef, encode_crockford};
    use cogzilla_tiler::deps::zarr::read_chunk_window;
    use cogzilla_tiler::zarr::{ZarrCaches, open_store_and_hierarchy_with_ref};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let chunk_url = format!("http://{addr}/vcc/chunk.bin");
    let chunk_bytes: Vec<u8> = [42.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();

    let snap_bytes_id = [0x21u8; 12];
    let man_bytes_id = [0x31u8; 12];
    let snap_id = encode_crockford(&snap_bytes_id);
    let man_id = encode_crockford(&man_bytes_id);
    let lat_id = [0x01u8; 8];
    let lon_id = [0x02u8; 8];
    let elev_id = [0x03u8; 8];

    let lat_json = serde_json::to_vec(&json!({
        "zarr_format": 3, "node_type": "array", "shape": [2], "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2] } },
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["lat"], "fill_value": "NaN"
    }))
    .unwrap();
    let lon_json = serde_json::to_vec(&json!({
        "zarr_format": 3, "node_type": "array", "shape": [2], "data_type": "float64",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2] } },
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["lon"], "fill_value": "NaN"
    }))
    .unwrap();
    let elev_json = serde_json::to_vec(&json!({
        "zarr_format": 3, "node_type": "array", "shape": [2, 2], "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": ["lat", "lon"], "fill_value": "NaN"
    }))
    .unwrap();

    let snap_bytes = build_ic_snapshot(&IcSnapshotSpec {
        sid: snap_bytes_id,
        lat_id,
        lon_id,
        elev_id,
        w: 2,
        h: 2,
        lat_json: &lat_json,
        lon_json: &lon_json,
        elev_json: &elev_json,
        mid: man_bytes_id,
    });
    let man_bytes = build_ic_manifest(
        man_bytes_id,
        vec![(
            elev_id,
            vec![(
                vec![0, 0],
                IcChunkRef::Virtual(chunk_url.clone(), 0, chunk_bytes.len() as u64),
            )],
        )],
    );

    // Start with config.yaml ALLOWING http://<addr>/vcc/
    let config_state: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(
        format!("virtual_chunk_containers:\n  - url_prefix: http://{addr}/vcc/\n").into_bytes(),
    ));

    let snap_path = format!("/ice/snapshots/{snap_id}");
    let man_path = format!("/ice/manifests/{man_id}");
    let snap_clone = snap_bytes.clone();
    let man_clone = man_bytes.clone();
    let chunk_clone = chunk_bytes.clone();
    let cfg_clone = Arc::clone(&config_state);
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let snap_p = snap_path.clone();
            let man_p = man_path.clone();
            let snap_c = snap_clone.clone();
            let man_c = man_clone.clone();
            let chunk_c = chunk_clone.clone();
            let cfg_c = Arc::clone(&cfg_clone);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first = req.lines().next().unwrap_or("");
                let mut parts = first.split_whitespace();
                let method = parts.next().unwrap_or("GET");
                let path = parts.next().unwrap_or("/");

                let reply: Option<Vec<u8>> = if path == snap_p {
                    Some(snap_c)
                } else if path == man_p {
                    Some(man_c)
                } else if path == "/ice/config.yaml" {
                    Some(cfg_c.lock().unwrap().clone())
                } else if path == "/vcc/chunk.bin" {
                    Some(chunk_c)
                } else {
                    None
                };

                if let Some(body) = reply {
                    let send_body = if method == "HEAD" { &[][..] } else { &body[..] };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.write_all(send_body).await;
                    return;
                }
                let _ = sock
                    .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await;
            });
        }
    });

    let mut store = cogzilla_tiler::deps::io::CogStore::new(1024 * 1024);
    store.remote_cache_ttl = std::time::Duration::ZERO;
    let caches = Arc::new(ZarrCaches::default());
    let repo_url = format!("http://{addr}/ice");
    let ice_ref = IcechunkRef::Snapshot(snap_id.clone());

    // 1. Open allowed snapshot and read chunk through the full decoded-chunk cache path.
    let (adapter1, h1, val1) =
        open_store_and_hierarchy_with_ref(&store, &caches, &repo_url, &ice_ref)
            .await
            .expect("initial allowed Icechunk open");
    let meta1 = h1.array("elev").expect("elev array");
    let blocks1 = read_chunk_window(&adapter1, "elev", meta1, 0, 0, 2, 2)
        .await
        .expect("allowed read must succeed and warm decoded cache");
    assert_eq!(
        blocks1.blocks[0].as_ref().unwrap().data.as_f32_slice(),
        Some(&[42.0f32; 4][..])
    );
    assert!(
        !caches.decoded_chunks.is_empty(),
        "decoded chunk cache must be warmed after allowed read"
    );

    // 2. Revoke container access in config.yaml for the EXACT same snapshot_id.
    *config_state.lock().unwrap() =
        b"virtual_chunk_containers:\n  - url_prefix: https://other-only.example/\n".to_vec();

    // 3. Reopen the same snapshot_id and read the same chunk again: MUST be denied (Forbidden),
    //    NOT served from the stale decoded-chunk cache!
    let (adapter2, h2, val2) =
        open_store_and_hierarchy_with_ref(&store, &caches, &repo_url, &ice_ref)
            .await
            .expect("reopen after config.yaml revocation");
    assert_ne!(val1, val2, "config revocation must change Icechunk validator");
    let meta2 = h2.array("elev").expect("elev array");
    let err = read_chunk_window(&adapter2, "elev", meta2, 0, 0, 2, 2)
        .await
        .expect_err("revoked virtual chunk container must fail instead of hitting decoded cache");
    assert!(
        matches!(err, cogzilla_tiler::deps::zarr::ZarrError::Forbidden(_)),
        "expected Forbidden after config revocation, got {err:?}"
    );

    srv.abort();
}
