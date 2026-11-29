//! Integration tests for #787:
//! - RPC00B sensor model parsing & projection across Tag 50844, Tag 42112 (`GDAL_METADATA` `domain="RPC"` + `RPC_PIXEL_IS_AREA`), `.RPB` sidecars, and STAC `rpc:*` properties
//! - Geographic routes (`/cog/{info,info.geojson,bounds,validate,tiles,bbox,feature,preview,point,points,statistics}`, `/stac/*`)
//! - Constant-height orthorectification (`?rpc_height=`, default `HEIGHT_OFF`)
//! - Live DEM-assisted orthorectification (`?dem_url=` + `?rpc_height_offset=`, including steep-relief adaptive `Exact2D` accuracy < 0.05 px)
//! - Dual-georeferenced imagery default GeoTransform preservation vs `?rpc=true`
//! - SSRF `COGZILLA_ALLOWED_URL_PREFIXES` `403 Forbidden` enforcement on `?dem_url=`
//! - Preservation of `400 Bad Request` + `/cog/validate` warning on corrupt/zero-scale RPC TIFFs (`sweep40_mm1` parity).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_proj::RpcModel;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use cogzilla_tiff::RpcCoeffs;
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};
use serde_json::{Value, json};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_test_787_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::new(64 * 1024 * 1024))
}

async fn send_req(
    engine: &Arc<TileEngine>,
    method: &str,
    uri: &str,
    body: Option<Bytes>,
) -> (StatusCode, Option<String>, Bytes) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .body(Full::new(body.unwrap_or_default()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, ct, bytes)
}

async fn send_json(engine: &Arc<TileEngine>, method: &str, uri: &str, body: Option<Bytes>) -> (StatusCode, Value) {
    let (status, _, bytes) = send_req(engine, method, uri, body).await;
    let val = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, val)
}

fn parse_npy_f32(bytes: &[u8]) -> Vec<f32> {
    assert!(bytes.starts_with(b"\x93NUMPY"), "expected NPY magic header");
    let major = bytes[6];
    let (hdr_len, start) = if major == 1 {
        let n = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (n, 10 + n)
    } else {
        let n = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (n, 12 + n)
    };
    let hdr = std::str::from_utf8(&bytes[start - hdr_len..start]).unwrap();
    assert!(hdr.contains("'<f4'") || hdr.contains("'float32'"), "expected f32 NPY header, got {hdr}");
    bytes[start..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Build an oblique non-linear RPC00B coefficient set covering roughly
/// `lon in [-122.30, -122.20]`, `lat in [37.70, 37.80]` on a `128x128` image
/// with height-dependent parallax (`+0.4 * h_norm` in `samp`) and slight quadratic warp (`+0.05 * l * p`).
fn sample_oblique_rpc(pixel_is_area: bool) -> RpcCoeffs {
    let mut line_num_coeff = [0.0f64; 20];
    line_num_coeff[2] = -1.0; // -p (north at line 0)
    line_num_coeff[4] = 0.05; // +0.05 * l * p oblique twist
    let mut line_den_coeff = [0.0f64; 20];
    line_den_coeff[0] = 1.0;

    let mut samp_num_coeff = [0.0f64; 20];
    samp_num_coeff[1] = 1.0; // +l (east at samp 127)
    samp_num_coeff[3] = 0.4; // +0.4 * h off-nadir terrain relief shift!
    samp_num_coeff[4] = -0.04; // -0.04 * l * p oblique twist
    let mut samp_den_coeff = [0.0f64; 20];
    samp_den_coeff[0] = 1.0;

    RpcCoeffs {
        err_bias: 0.5,
        err_rand: 0.25,
        line_off: 63.5,
        samp_off: 63.5,
        lat_off: 37.75,
        long_off: -122.25,
        height_off: 100.0,
        line_scale: 63.5,
        samp_scale: 63.5,
        lat_scale: 0.05,
        long_scale: 0.05,
        height_scale: 500.0,
        line_num_coeff,
        line_den_coeff,
        samp_num_coeff,
        samp_den_coeff,
        pixel_is_area,
    }
}

fn rpc_to_92_doubles(rpc: &RpcCoeffs) -> [f64; 92] {
    let mut out = [0.0f64; 92];
    out[0] = rpc.err_bias;
    out[1] = rpc.err_rand;
    out[2] = rpc.line_off;
    out[3] = rpc.samp_off;
    out[4] = rpc.lat_off;
    out[5] = rpc.long_off;
    out[6] = rpc.height_off;
    out[7] = rpc.line_scale;
    out[8] = rpc.samp_scale;
    out[9] = rpc.lat_scale;
    out[10] = rpc.long_scale;
    out[11] = rpc.height_scale;
    out[12..32].copy_from_slice(&rpc.line_num_coeff);
    out[32..52].copy_from_slice(&rpc.line_den_coeff);
    out[52..72].copy_from_slice(&rpc.samp_num_coeff);
    out[72..92].copy_from_slice(&rpc.samp_den_coeff);
    out
}

fn format_coeff20(c: &[f64; 20]) -> String {
    c.iter()
        .map(|v| format!("{v}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn rpc_to_gdal_metadata_xml(rpc: &RpcCoeffs) -> String {
    let area_item = if rpc.pixel_is_area {
        "\n  <Item name=\"RPC_PIXEL_IS_AREA\" domain=\"RPC\">YES</Item>"
    } else {
        ""
    };
    format!(
        "<GDALMetadata>\n\
  <Item name=\"ERR_BIAS\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"ERR_RAND\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"LINE_OFF\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"SAMP_OFF\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"LAT_OFF\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"LONG_OFF\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"HEIGHT_OFF\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"LINE_SCALE\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"SAMP_SCALE\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"LAT_SCALE\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"LONG_SCALE\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"HEIGHT_SCALE\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"LINE_NUM_COEFF\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"LINE_DEN_COEFF\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"SAMP_NUM_COEFF\" domain=\"RPC\">{}</Item>\n\
  <Item name=\"SAMP_DEN_COEFF\" domain=\"RPC\">{}</Item>{area_item}\n\
</GDALMetadata>\0",
        rpc.err_bias,
        rpc.err_rand,
        rpc.line_off,
        rpc.samp_off,
        rpc.lat_off,
        rpc.long_off,
        rpc.height_off,
        rpc.line_scale,
        rpc.samp_scale,
        rpc.lat_scale,
        rpc.long_scale,
        rpc.height_scale,
        format_coeff20(&rpc.line_num_coeff),
        format_coeff20(&rpc.line_den_coeff),
        format_coeff20(&rpc.samp_num_coeff),
        format_coeff20(&rpc.samp_den_coeff),
    )
}

fn format_rpb_rpc00a(rpc: &RpcCoeffs) -> String {
    // Convert RPC00B back to RPC00A ordering before formatting `.rpb` to test RPC00A permutation!
    // rpc00b[i] = rpc00a[RPC00A_TO_B[i]]
    const RPC00A_TO_B: [usize; 20] = [
        0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 7, 11, 14, 17, 12, 15, 18, 13, 16, 19,
    ];
    let to_a = |b: &[f64; 20]| -> [f64; 20] {
        let mut a = [0.0f64; 20];
        for (i, &src_idx) in RPC00A_TO_B.iter().enumerate() {
            a[src_idx] = b[i];
        }
        a
    };
    let fmt_list = |vals: [f64; 20]| -> String {
        vals.iter()
            .map(|v| format!("\t\t{v}"))
            .collect::<Vec<_>>()
            .join(",\n")
    };
    format!(
        "satId = \"TEST\";\n\
specId = \"RPC00A\";\n\
BEGIN_GROUP = IMAGE\n\
\terrBias = {};\n\
\terrRand = {};\n\
\tlineOffset = {};\n\
\tsampOffset = {};\n\
\tlatOffset = {};\n\
\tlongOffset = {};\n\
\theightOffset = {};\n\
\tlineScale = {};\n\
\tsampScale = {};\n\
\tlatScale = {};\n\
\tlongScale = {};\n\
\theightScale = {};\n\
\tlineNumCoef = (\n{}\n\t);\n\
\tlineDenCoef = (\n{}\n\t);\n\
\tsampNumCoef = (\n{}\n\t);\n\
\tsampDenCoef = (\n{}\n\t);\n\
END_GROUP = IMAGE\n\
END;\n",
        rpc.err_bias,
        rpc.err_rand,
        rpc.line_off,
        rpc.samp_off,
        rpc.lat_off,
        rpc.long_off,
        rpc.height_off,
        rpc.line_scale,
        rpc.samp_scale,
        rpc.lat_scale,
        rpc.long_scale,
        rpc.height_scale,
        fmt_list(to_a(&rpc.line_num_coeff)),
        fmt_list(to_a(&rpc.line_den_coeff)),
        fmt_list(to_a(&rpc.samp_num_coeff)),
        fmt_list(to_a(&rpc.samp_den_coeff)),
    )
}

/// Write a pure-Rust uncompressed tiled Float32 COG-ordered TIFF with optional GeoTransform (EPSG:4326),
/// optional Tag 42112 (`GDAL_METADATA`), and optional Tag 50844 (`RPCCoefficientTag`).
#[allow(clippy::too_many_arguments)]
fn write_f32_tiled_cog(
    path: &Path,
    width: u32,
    height: u32,
    geo_4326: Option<[f64; 4]>, // [origin_lon, origin_lat, px_w_deg, px_h_deg]
    gdal_metadata: Option<&str>,
    tag_50844: Option<&[f64; 92]>,
    pixel_val: impl Fn(u32, u32) -> f32,
) {
    let tile_w = 64u32.min(width);
    let tile_h = 64u32.min(height);
    let ntx = width.div_ceil(tile_w);
    let nty = height.div_ceil(tile_h);
    let num_tiles = (ntx * nty) as usize;
    let tile_bytes = (tile_w * tile_h * 4) as usize;

    let num_tags: u16 = 12
        + if geo_4326.is_some() { 3 } else { 0 }
        + u16::from(gdal_metadata.is_some())
        + u16::from(tag_50844.is_some());

    let extra_start = 8u32 + 2 + u32::from(num_tags) * 12 + 4;
    let mut cur = extra_start;
    let offsets_off = cur;
    cur += (num_tiles as u32) * 4;
    let counts_off = cur;
    cur += (num_tiles as u32) * 4;

    let geo_offs = if geo_4326.is_some() {
        let scale_off = cur;
        cur += 24;
        let tie_off = cur;
        cur += 48;
        let gk_off = cur;
        cur += 32;
        Some((scale_off, tie_off, gk_off))
    } else {
        None
    };

    let meta_off = gdal_metadata.map(|s| {
        let off = cur;
        cur += s.len() as u32;
        off
    });
    let rpc_off = tag_50844.map(|_| {
        let off = cur;
        cur += 92 * 8;
        off
    });
    let data_start = cur;

    let mut tile_offsets = Vec::with_capacity(num_tiles);
    let mut tile_counts = Vec::with_capacity(num_tiles);
    let mut payloads = Vec::with_capacity(num_tiles * tile_bytes);
    let mut tile_cur = data_start;

    for ty in 0..nty {
        for tx in 0..ntx {
            tile_offsets.push(tile_cur);
            tile_counts.push(tile_bytes as u32);
            tile_cur += tile_bytes as u32;
            for py in 0..tile_h {
                for px in 0..tile_w {
                    let gx = tx * tile_w + px;
                    let gy = ty * tile_h + py;
                    let v = if gx < width && gy < height {
                        pixel_val(gx, gy)
                    } else {
                        f32::NAN
                    };
                    payloads.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }

    let mut buf = Vec::with_capacity(tile_cur as usize);
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&num_tags.to_le_bytes());

    let push_entry = |b: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&ty.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&val.to_le_bytes());
    };

    // Strict ascending tag order:
    push_entry(&mut buf, 256, 4, 1, width);
    push_entry(&mut buf, 257, 4, 1, height);
    push_entry(&mut buf, 258, 3, 1, 32);
    push_entry(&mut buf, 259, 3, 1, 1);
    push_entry(&mut buf, 262, 3, 1, 1);
    push_entry(&mut buf, 277, 3, 1, 1);
    push_entry(&mut buf, 284, 3, 1, 1);
    push_entry(&mut buf, 322, 4, 1, tile_w);
    push_entry(&mut buf, 323, 4, 1, tile_h);
    push_entry(
        &mut buf,
        324,
        4,
        num_tiles as u32,
        if num_tiles == 1 {
            tile_offsets[0]
        } else {
            offsets_off
        },
    );
    push_entry(
        &mut buf,
        325,
        4,
        num_tiles as u32,
        if num_tiles == 1 {
            tile_counts[0]
        } else {
            counts_off
        },
    );
    push_entry(&mut buf, 339, 3, 1, 3); // Float32
    if let Some((scale_off, tie_off, gk_off)) = geo_offs {
        push_entry(&mut buf, 33550, 12, 3, scale_off);
        push_entry(&mut buf, 33922, 12, 6, tie_off);
        push_entry(&mut buf, 34735, 3, 16, gk_off);
    }
    if let (Some(s), Some(off)) = (gdal_metadata, meta_off) {
        assert!(s.len() > 4);
        push_entry(&mut buf, 42112, 2, s.len() as u32, off);
    }
    if tag_50844.is_some()
        && let Some(off) = rpc_off
    {
        push_entry(&mut buf, 50844, 12, 92, off);
    }
    buf.extend_from_slice(&0u32.to_le_bytes());

    for off in &tile_offsets {
        buf.extend_from_slice(&off.to_le_bytes());
    }
    for cnt in &tile_counts {
        buf.extend_from_slice(&cnt.to_le_bytes());
    }
    if let Some([origin_lon, origin_lat, px_w, px_h]) = geo_4326 {
        for v in [px_w, px_h, 0.0f64] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [0.0f64, 0.0, 0.0, origin_lon, origin_lat, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let gks: [u16; 16] = [
            1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326,
        ];
        for k in gks {
            buf.extend_from_slice(&k.to_le_bytes());
        }
    }
    if let Some(s) = gdal_metadata {
        buf.extend_from_slice(s.as_bytes());
    }
    if let Some(arr) = tag_50844 {
        for v in arr {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    assert_eq!(buf.len() as u32, data_start);
    buf.extend_from_slice(&payloads);
    std::fs::write(path, buf).unwrap();
}

/// Bilinear value of synthetic continuous pattern `col * 100.0 + row` matches exact floating `(u, v)`.
fn pattern_at(col: u32, row: u32) -> f32 {
    (col as f32) * 100.0 + (row as f32)
}

#[tokio::test]
async fn rpc_tag_50844_cog_endpoints_constant_height_and_accuracy() {
    let dir = temp_dir("tag50844");
    let rpc = sample_oblique_rpc(false);
    let arr92 = rpc_to_92_doubles(&rpc);
    let tiff_path = dir.join("rpc_50844.tif");
    write_f32_tiled_cog(&tiff_path, 128, 128, None, None, Some(&arr92), pattern_at);

    let engine = test_engine();
    let u = tiff_path.to_string_lossy();

    // 1. /cog/info, /cog/info.geojson, /cog/bounds, /cog/validate
    let (st, info) = send_json(&engine, "GET", &format!("/cog/info?url={u}"), None).await;
    assert_eq!(st, StatusCode::OK, "info body={info}");
    assert_eq!(info["crs"], json!("http://www.opengis.net/def/crs/EPSG/0/4326"));
    let b0: Vec<f64> = info["bounds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(b0.len(), 4);
    assert!(info["minzoom"].as_u64().unwrap() <= info["maxzoom"].as_u64().unwrap());

    // Changing ?rpc_height=500 shifts bounds West because samp = ... + 0.4 * h_norm!
    let (st, info_hi) = send_json(&engine, "GET", &format!("/cog/info?url={u}&rpc_height=500"), None).await;
    assert_eq!(st, StatusCode::OK);
    let b_hi: Vec<f64> = info_hi["bounds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert!(
        (b_hi[0] - b0[0]).abs() > 0.01,
        "rpc_height parallax must shift bounds: default={b0:?}, h500={b_hi:?}"
    );

    let (st, igj) = send_json(&engine, "GET", &format!("/cog/info.geojson?url={u}"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(igj["type"], json!("Feature"));
    assert_eq!(igj["geometry"]["type"], json!("Polygon"));

    let (st, jb) = send_json(&engine, "GET", &format!("/cog/bounds?url={u}"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(jb["bounds"], info["bounds"]);

    let (st, val) = send_json(&engine, "GET", &format!("/cog/validate?url={u}"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(val["COG"], json!(true), "validate={val}");
    assert!(val["GEO"]["BoundingBox"].is_array());
    assert_eq!(val["GEO"]["CRS"], json!("EPSG:4326"));

    // 2. /cog/point (nearest-neighbor) & POST /cog/points (bilinear) exact comparison against RPC00B forward
    let model = RpcModel::new(rpc.clone()).unwrap();
    let lon = -122.255;
    let lat = 37.752;
    let (st, pt0) = send_json(&engine, "GET", &format!("/cog/point/{lon},{lat}?url={u}"), None).await;
    assert_eq!(st, StatusCode::OK, "pt0={pt0}");
    let v0 = pt0["values"][0].as_f64().unwrap();
    let (u_exp, v_exp) = model.forward_to_ifd_uv(lon, lat, 100.0, 1.0, 1.0);
    let expected0_nearest = (u_exp + 0.5).floor() * 100.0 + (v_exp + 0.5).floor();
    assert!(
        (v0 - expected0_nearest).abs() < 1e-3,
        "point nearest mismatch at default height: got {v0}, expected {expected0_nearest}"
    );

    let (st, pt500) = send_json(
        &engine,
        "GET",
        &format!("/cog/point/{lon},{lat}?url={u}&rpc_height=500"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "pt500={pt500}");
    let v500 = pt500["values"][0].as_f64().unwrap();
    let (u_500, v_500) = model.forward_to_ifd_uv(lon, lat, 500.0, 1.0, 1.0);
    let expected500_nearest = (u_500 + 0.5).floor() * 100.0 + (v_500 + 0.5).floor();
    assert!(
        (v500 - expected500_nearest).abs() < 1e-3,
        "point nearest mismatch at rpc_height=500: got {v500}, expected {expected500_nearest}"
    );
    assert!((v500 - v0).abs() > 1000.0, "expected strong parallax shift between h=100 and h=500");

    // Batch POST /cog/points supports bilinear resampling (< 0.05 px)
    let (st, pts_bi) = send_json(
        &engine,
        "POST",
        &format!("/cog/points?url={u}&rpc_height=500&resampling=bilinear"),
        Some(Bytes::from(json!({ "coordinates": [[lon, lat]] }).to_string())),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "pts_bi={pts_bi}");
    let v_bi = pts_bi["values"][0][0].as_f64().unwrap();
    let expected500_bi = u_500 * 100.0 + v_500;
    assert!(
        (v_bi - expected500_bi).abs() < 0.05,
        "POST /cog/points bilinear mismatch: got {v_bi}, expected {expected500_bi}"
    );

    // 3. /cog/bbox/128x128.npy accuracy < 0.05 px across interior (native ~1:1 scale avoids downsampling centroid shift)
    let bbox = [-122.28, 37.72, -122.22, 37.78];
    let (st, _, npy_bytes) = send_req(
        &engine,
        "GET",
        &format!(
            "/cog/bbox/{},{},{},{}/128x128.npy?url={u}&rpc_height=300&resampling=bilinear&return_mask=false",
            bbox[0], bbox[1], bbox[2], bbox[3]
        ),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let arr = parse_npy_f32(&npy_bytes);
    assert_eq!(arr.len(), 128 * 128);
    let dx = (bbox[2] - bbox[0]) / 128.0;
    let dy = (bbox[3] - bbox[1]) / 128.0;
    let mut max_px_err = 0.0f64;
    let mut checked = 0usize;
    for row in 4..124 {
        let py = bbox[3] - (row as f64 + 0.5) * dy;
        for col in 4..124 {
            let px = bbox[0] + (col as f64 + 0.5) * dx;
            let (eu, ev) = model.forward_to_ifd_uv(px, py, 300.0, 1.0, 1.0);
            if eu > 1.5 && eu < 125.5 && ev > 1.5 && ev < 125.5 {
                let expected = eu * 100.0 + ev;
                let got = arr[row * 128 + col] as f64;
                // Pattern slope wrt samp is 100 -> diff/100 bounds pixel error conservatively
                let err_px = (got - expected).abs() / 100.0;
                max_px_err = max_px_err.max(err_px);
                checked += 1;
            }
        }
    }
    assert!(checked > 4000, "too few interior pixels checked: {checked}");
    assert!(
        max_px_err < 0.05,
        "max pixel error on constant-height bbox was {max_px_err:.5} px (must be < 0.05 px)"
    );

    // 4. /cog/tiles (WebMercatorQuad + WorldCRS84Quad + out-of-bounds 404), /cog/statistics
    let (st_crs84, ct_crs84, png_crs84) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WorldCRS84Quad/11/657/594.png?url={u}&rescale=0,13000"),
        None,
    )
    .await;
    assert_eq!(st_crs84, StatusCode::OK);
    assert_eq!(ct_crs84.as_deref(), Some("image/png"));
    assert!(!png_crs84.is_empty());

    let (st_wm, _, png_wm) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WebMercatorQuad/12/657/1583.png?url={u}&rescale=0,13000"),
        None,
    )
    .await;
    assert_eq!(st_wm, StatusCode::OK);
    assert!(!png_wm.is_empty());

    let (st_oob, _) = send_json(
        &engine,
        "GET",
        &format!("/cog/tiles/WebMercatorQuad/12/2000/1583.png?url={u}"),
        None,
    )
    .await;
    assert_eq!(st_oob, StatusCode::NOT_FOUND);

    let (st_stat, stats) = send_json(&engine, "GET", &format!("/cog/statistics?url={u}"), None).await;
    assert_eq!(st_stat, StatusCode::OK);
    assert!(stats["b1"]["max"].as_f64().unwrap() > 10000.0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn gdal_metadata_domain_rpc_and_pixel_is_area_tag_42112() {
    let dir = temp_dir("tag42112");
    let rpc = sample_oblique_rpc(true);
    let xml = rpc_to_gdal_metadata_xml(&rpc);
    let tiff_path = dir.join("rpc_42112.tif");
    write_f32_tiled_cog(&tiff_path, 128, 128, None, Some(&xml), None, pattern_at);

    let engine = test_engine();
    let u = tiff_path.to_string_lossy();
    let model = RpcModel::new(rpc).unwrap();

    let (st, info) = send_json(&engine, "GET", &format!("/cog/info?url={u}"), None).await;
    assert_eq!(st, StatusCode::OK, "info={info}");

    let lon = -122.24;
    let lat = 37.76;
    let (st, pt) = send_json(
        &engine,
        "POST",
        &format!("/cog/points?url={u}&resampling=bilinear"),
        Some(Bytes::from(json!({ "coordinates": [[lon, lat]] }).to_string())),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let got = pt["values"][0][0].as_f64().unwrap();
    let (eu, ev) = model.forward_to_ifd_uv(lon, lat, 100.0, 1.0, 1.0);
    let expected = eu * 100.0 + ev;
    assert!(
        (got - expected).abs() < 0.05,
        "GDAL_METADATA domain=RPC + RPC_PIXEL_IS_AREA mismatch: got {got}, expected {expected}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn live_dem_assisted_ortho_slope_and_steep_relief_subdivision() {
    let dir = temp_dir("dem_ortho");
    let rpc = sample_oblique_rpc(false);
    let arr92 = rpc_to_92_doubles(&rpc);
    let rpc_path = dir.join("scene.tif");
    write_f32_tiled_cog(&rpc_path, 128, 128, None, None, Some(&arr92), pattern_at);

    // Build an EPSG:4326 Float32 DEM COG covering [-122.35, 37.65, -122.15, 37.85]
    // with BOTH a smooth ramp (for general accuracy) AND a sharp 800m cliff at lon = -122.25
    // (to force sub-cell terrain relief subdivision -> Exact2D!).
    let dem_path = dir.join("dem.tif");
    let dem_w = 128u32;
    let dem_h = 128u32;
    let ox = -122.35;
    let oy = 37.85;
    let px_w = 0.20 / dem_w as f64;
    let px_h = 0.20 / dem_h as f64;
    let dem_fn = |lon: f64, lat: f64| -> f32 {
        let base = 200.0 + ((lon - (-122.30)) / 0.10) * 150.0 + ((lat - 37.70) / 0.10) * 100.0;
        let cliff = if lon >= -122.25 { 600.0 } else { 0.0 };
        (base + cliff) as f32
    };
    write_f32_tiled_cog(
        &dem_path,
        dem_w,
        dem_h,
        Some([ox, oy, px_w, px_h]),
        None,
        None,
        |col, row| {
            let lon = ox + (col as f64 + 0.5) * px_w;
            let lat = oy - (row as f64 + 0.5) * px_h;
            dem_fn(lon, lat)
        },
    );

    let engine = test_engine();
    let u_rpc = rpc_path.to_string_lossy();
    let u_dem = dem_path.to_string_lossy();
    let model = RpcModel::new(rpc).unwrap();

    // Verify bilinear DEM interpolation away from the step cliff matches < 0.05 px!
    let bbox = [-122.28, 37.72, -122.22, 37.78];
    let offset = 25.0f64;
    let (st, _, npy_dem) = send_req(
        &engine,
        "GET",
        &format!(
            "/cog/bbox/{},{},{},{}/128x128.npy?url={u_rpc}&dem_url={u_dem}&rpc_height_offset={offset}&resampling=bilinear&return_mask=false",
            bbox[0], bbox[1], bbox[2], bbox[3]
        ),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let arr_dem = parse_npy_f32(&npy_dem);
    assert_eq!(arr_dem.len(), 128 * 128);

    // Compare against constant rpc_height=0 to prove live DEM elevation materially changes pixels!
    let (st, _, npy_const) = send_req(
        &engine,
        "GET",
        &format!(
            "/cog/bbox/{},{},{},{}/128x128.npy?url={u_rpc}&rpc_height=0&resampling=bilinear&return_mask=false",
            bbox[0], bbox[1], bbox[2], bbox[3]
        ),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let arr_const = parse_npy_f32(&npy_const);

    let dx = (bbox[2] - bbox[0]) / 128.0;
    let dy = (bbox[3] - bbox[1]) / 128.0;
    let mut max_px_err = 0.0f64;
    let mut max_const_diff = 0.0f64;
    let mut worst_diag = String::new();
    let mut checked = 0usize;
    for row in 6..122 {
        let py = bbox[3] - (row as f64 + 0.5) * dy;
        for col in 6..122 {
            let px = bbox[0] + (col as f64 + 0.5) * dx;
            // Avoid the single DEM-pixel step discontinuity right on lon = -122.25
            // (two sides of cliff step); check both plateaus cleanly!
            if (px - (-122.25)).abs() < px_w * 2.0 {
                continue;
            }
            let h = dem_fn(px, py) as f64 + offset;
            let (eu, ev) = model.forward_to_ifd_uv(px, py, h, 1.0, 1.0);
            if eu > 2.0 && eu < 125.0 && ev > 2.0 && ev < 125.0 {
                let expected = eu * 100.0 + ev;
                let got = arr_dem[row * 128 + col] as f64;
                let err_px = (got - expected).abs() / 100.0;
                if err_px > max_px_err {
                    max_px_err = err_px;
                    worst_diag = format!("row={row} col={col} lon={px:.6} lat={py:.6} h={h:.3} got={got:.4} expected={expected:.4} err_px={err_px:.5}");
                }
                max_const_diff = max_const_diff.max((got - arr_const[row * 128 + col] as f64).abs());
                checked += 1;
            }
        }
    }
    assert!(checked > 3000, "too few plateau pixels checked: {checked}");
    assert!(
        max_px_err < 0.05,
        "live DEM-assisted ortho pixel error={max_px_err:.5} px (must be < 0.05 px); worst: {worst_diag}"
    );
    assert!(
        max_const_diff > 1000.0,
        "DEM-assisted ortho must shift plateau pixels relative to h=0, got diff={max_const_diff}"
    );

    // Also verify /cog/point & POST /cog/points honour ?dem_url= + ?rpc_height_offset=
    let test_lon = -122.24;
    let test_lat = 37.76;
    let (st, pt_dem) = send_json(
        &engine,
        "GET",
        &format!(
            "/cog/point/{test_lon},{test_lat}?url={u_rpc}&dem_url={u_dem}&rpc_height_offset={offset}"
        ),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "pt_dem={pt_dem}");
    let h_pt = dem_fn(test_lon, test_lat) as f64 + offset;
    let (pu, pv) = model.forward_to_ifd_uv(test_lon, test_lat, h_pt, 1.0, 1.0);
    let p_exp_nearest = (pu + 0.5).floor() * 100.0 + (pv + 0.5).floor();
    let p_got = pt_dem["values"][0].as_f64().unwrap();
    assert!(
        (p_got - p_exp_nearest).abs() < 1e-3,
        "point DEM ortho nearest mismatch: got {p_got}, expected {p_exp_nearest}"
    );

    let batch_body = Bytes::from(
        json!({
            "coordinates": [[-122.24, 37.76], [-122.27, 37.74]]
        })
        .to_string(),
    );
    let (st, pts_dem) = send_json(
        &engine,
        "POST",
        &format!(
            "/cog/points?url={u_rpc}&dem_url={u_dem}&rpc_height_offset={offset}&resampling=bilinear"
        ),
        Some(batch_body),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "pts_dem={pts_dem}");
    let p_exp = pu * 100.0 + pv;
    let r0 = pts_dem["values"][0][0].as_f64().unwrap();
    assert!((r0 - p_exp).abs() < 0.05);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn dual_georef_prefers_geotransform_unless_rpc_true() {
    let dir = temp_dir("dual_georef");
    let rpc = sample_oblique_rpc(false); // Centered near (-122.25, 37.75)
    let arr92 = rpc_to_92_doubles(&rpc);
    let path = dir.join("dual.tif");
    // GeoTransform points to a completely different hemisphere: [10.0, 21.0] x [20.0, 21.0]!
    write_f32_tiled_cog(
        &path,
        128,
        128,
        Some([10.0, 21.0, 1.0 / 128.0, 1.0 / 128.0]),
        None,
        Some(&arr92),
        pattern_at,
    );

    let engine = test_engine();
    let u = path.to_string_lossy();

    let (st, b_default) = send_json(&engine, "GET", &format!("/cog/bounds?url={u}"), None).await;
    assert_eq!(st, StatusCode::OK);
    let def_west = b_default["bounds"][0].as_f64().unwrap();
    assert!((def_west - 10.0).abs() < 0.01, "expected GeoTransform bounds ~10.0, got {b_default}");

    let (st, b_rpc) = send_json(&engine, "GET", &format!("/cog/bounds?url={u}&rpc=true"), None).await;
    assert_eq!(st, StatusCode::OK);
    let rpc_west = b_rpc["bounds"][0].as_f64().unwrap();
    assert!(
        rpc_west < -122.0,
        "expected ?rpc=true to switch to RPC00B bounds near -122.25, got {b_rpc}"
    );

    let (st, pt_rpc) = send_json(
        &engine,
        "GET",
        &format!("/cog/point/-122.25,37.75?url={u}&rpc=true&resampling=bilinear"),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "pt_rpc={pt_rpc}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn stac_rpc_properties_and_rpb_sidecar_with_dem_ortho() {
    let dir = temp_dir("stac_rpc");
    let rpc = sample_oblique_rpc(false);
    // Plain UNGEOREFERENCED TIFF (no GeoTransform, no TIFF RPC tags!)
    let red_tif = dir.join("red.tif");
    write_f32_tiled_cog(&red_tif, 128, 128, None, None, None, pattern_at);

    // Sibling `.rpb` file using RPC00A coefficients!
    let rpb_path = dir.join("red.rpb");
    std::fs::write(&rpb_path, format_rpb_rpc00a(&rpc)).unwrap();

    // DEM COG for live orthorectification through /stac/*
    let dem_path = dir.join("dem.tif");
    write_f32_tiled_cog(
        &dem_path,
        64,
        64,
        Some([-122.35, 37.85, 0.20 / 64.0, 0.20 / 64.0]),
        None,
        None,
        |_, _| 250.0,
    );

    // Item A: carries `rpc:*` properties directly in STAC JSON `properties`.
    let item_json_rpc = dir.join("item_json_rpc.json");
    let mut item_val = json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "stac-rpc-props",
        "bbox": [-122.30, 37.70, -122.20, 37.80],
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[-122.30, 37.70], [-122.20, 37.70], [-122.20, 37.80], [-122.30, 37.80], [-122.30, 37.70]]]
        },
        "properties": {
            "datetime": "2026-01-01T00:00:00Z",
            "rpc:err_bias": rpc.err_bias,
            "rpc:err_rand": rpc.err_rand,
            "rpc:line_off": rpc.line_off,
            "rpc:samp_off": rpc.samp_off,
            "rpc:lat_off": rpc.lat_off,
            "rpc:long_off": rpc.long_off,
            "rpc:height_off": rpc.height_off,
            "rpc:line_scale": rpc.line_scale,
            "rpc:samp_scale": rpc.samp_scale,
            "rpc:lat_scale": rpc.lat_scale,
            "rpc:long_scale": rpc.long_scale,
            "rpc:height_scale": rpc.height_scale,
            "rpc:line_num_coeff": rpc.line_num_coeff,
            "rpc:line_den_coeff": rpc.line_den_coeff,
            "rpc:samp_num_coeff": rpc.samp_num_coeff,
            "rpc:samp_den_coeff": rpc.samp_den_coeff,
        },
        "assets": {
            "red": {
                "href": "./red.tif",
                "type": "image/tiff; application=geotiff"
            }
        }
    });
    std::fs::write(&item_json_rpc, serde_json::to_vec_pretty(&item_val).unwrap()).unwrap();

    // Item B: NO `rpc:*` JSON properties, falls back to sibling `.rpb` asset (`RPC00A` permuted)!
    let item_rpb = dir.join("item_rpb.json");
    item_val["properties"] = json!({"datetime": "2026-01-01T00:00:00Z"});
    item_val["assets"]["rpc"] = json!({"href": "./red.rpb", "roles": ["rpc"]});
    std::fs::write(&item_rpb, serde_json::to_vec_pretty(&item_val).unwrap()).unwrap();

    let engine = test_engine();
    let model = RpcModel::new(rpc).unwrap();
    let dem_u = dem_path.to_string_lossy();
    let lon = -122.245;
    let lat = 37.755;
    let (eu, ev) = model.forward_to_ifd_uv(lon, lat, 250.0, 1.0, 1.0);
    let expected = (eu + 0.5).floor() * 100.0 + (ev + 0.5).floor();

    for (label, item_p) in [("stac_props", &item_json_rpc), ("rpb_sidecar", &item_rpb)] {
        let iu = item_p.to_string_lossy();
        let (st, info) = send_json(&engine, "GET", &format!("/stac/info?url={iu}&assets=red"), None).await;
        assert_eq!(st, StatusCode::OK, "{label} info={info}");

        let (st, pt) = send_json(
            &engine,
            "GET",
            &format!("/stac/point/{lon},{lat}?url={iu}&assets=red&dem_url={dem_u}"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{label} pt={pt}");
        let got = pt["values"][0].as_f64().unwrap();
        assert!(
            (got - expected).abs() < 1e-3,
            "{label} point mismatch: got {got}, expected {expected}"
        );

        let (st, _, png) = send_req(
            &engine,
            "GET",
            &format!("/stac/tiles/WebMercatorQuad/12/657/1583.png?url={iu}&assets=red&dem_url={dem_u}&rescale=0,13000"),
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{label} tile failed");
        assert!(!png.is_empty());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn degenerate_zero_scale_rpc_returns_400_and_validate_warns() {
    let dir = temp_dir("zero_rpc");
    let bad_92 = [0.0f64; 92];
    let bad_path = dir.join("zero_rpc.tif");
    write_f32_tiled_cog(&bad_path, 32, 32, None, None, Some(&bad_92), pattern_at);

    let engine = test_engine();
    let u = bad_path.to_string_lossy();

    let (st_pt, _, pt_bytes) = send_req(&engine, "GET", &format!("/cog/point/-122.25,37.75?url={u}"), None).await;
    assert_eq!(st_pt, StatusCode::BAD_REQUEST);
    let body = String::from_utf8_lossy(&pt_bytes);
    assert!(body.contains("RPC"), "expected RPC error, got {body}");

    let (st_tile, _, _) = send_req(
        &engine,
        "GET",
        &format!("/cog/tiles/WebMercatorQuad/10/164/396.png?url={u}"),
        None,
    )
    .await;
    assert_eq!(st_tile, StatusCode::BAD_REQUEST);

    let (st_val, val) = send_json(&engine, "GET", &format!("/cog/validate?url={u}"), None).await;
    assert_eq!(st_val, StatusCode::OK);
    assert!(val["GEO"]["BoundingBox"].is_null());
    let warns = val["COG_warnings"].as_array().unwrap();
    assert!(warns.iter().any(|w| w.as_str().unwrap_or("").contains("RPC")));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn dem_url_enforces_allowed_url_prefixes_403() {
    if std::env::var_os("COGZILLA_RPC_DEM_ALLOWLIST_CHILD").is_none() {
        let dir = temp_dir("ssrf_dem");
        let allowed_dir = dir.join("allowed");
        let blocked_dir = dir.join("blocked");
        std::fs::create_dir_all(&allowed_dir).unwrap();
        std::fs::create_dir_all(&blocked_dir).unwrap();

        let rpc = sample_oblique_rpc(false);
        let arr92 = rpc_to_92_doubles(&rpc);
        let rpc_path = allowed_dir.join("scene.tif");
        write_f32_tiled_cog(&rpc_path, 64, 64, None, None, Some(&arr92), pattern_at);

        let blocked_dem = blocked_dir.join("secret_dem.tif");
        write_f32_tiled_cog(
            &blocked_dem,
            32,
            32,
            Some([-122.35, 37.85, 0.2 / 32.0, 0.2 / 32.0]),
            None,
            None,
            |_, _| 100.0,
        );

        let exe = std::env::current_exe().unwrap();
        let out = tokio::task::spawn_blocking(move || {
            std::process::Command::new(exe)
                .arg("--exact")
                .arg("dem_url_enforces_allowed_url_prefixes_403")
                .arg("--nocapture")
                .env("COGZILLA_RPC_DEM_ALLOWLIST_CHILD", "1")
                .env("COGZILLA_ALLOWED_URL_PREFIXES", allowed_dir.to_string_lossy().as_ref())
                .env("COGZILLA_TEST_RPC_PATH", rpc_path.to_string_lossy().as_ref())
                .env("COGZILLA_TEST_BLOCKED_DEM", blocked_dem.to_string_lossy().as_ref())
                .output()
        })
        .await
        .unwrap()
        .unwrap();

        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            out.status.success(),
            "allowlist child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }

    let engine = test_engine();
    let rpc_u = std::env::var("COGZILLA_TEST_RPC_PATH").unwrap();
    let blocked_u = std::env::var("COGZILLA_TEST_BLOCKED_DEM").unwrap();

    for bad_dem in [blocked_u.as_str(), "http://169.254.169.254/latest/dem.tif"] {
        let (st, _, body) = send_req(
            &engine,
            "GET",
            &format!("/cog/point/-122.25,37.75?url={rpc_u}&dem_url={bad_dem}"),
            None,
        )
        .await;
        assert_eq!(
            st,
            StatusCode::FORBIDDEN,
            "expected 403 Forbidden for blocked dem_url={bad_dem}, got {st}: {}",
            String::from_utf8_lossy(&body)
        );

        let (st_tile, _, body_tile) = send_req(
            &engine,
            "GET",
            &format!("/cog/tiles/WebMercatorQuad/12/657/1583.png?url={rpc_u}&dem_url={bad_dem}"),
            None,
        )
        .await;
        assert_eq!(
            st_tile,
            StatusCode::FORBIDDEN,
            "expected 403 Forbidden on /cog/tiles for blocked dem_url={bad_dem}, got {st_tile}: {}",
            String::from_utf8_lossy(&body_tile)
        );
    }
}
