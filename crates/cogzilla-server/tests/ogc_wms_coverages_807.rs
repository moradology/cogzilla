//! End-to-end integration tests for GitHub issue #807:
//! - Multi-router OGC WMS 1.1.1 / 1.3.0 (`/{cog,stac,zarr,mosaicjson}/wms`, `/mosaic/{name}/wms`,
//!   pgSTAC `/searches/{id}/wms` & `/collections/{id}[/items/{item}]/wms` OpenAPI/routing coverage)
//! - `<Layer queryable="1">`, `GetFeatureInfo` (`I`/`J` vs `X`/`Y`, `application/json`,
//!   `application/geo+json`, `text/plain`, sub-pixel accuracy matching `/point`)
//! - WMS 1.3.0 axis order (EPSG geographic + Northing-Easting projected codes e.g. EPSG:3035) vs
//!   WMS 1.1.1 / CRS:84
//! - Zarr `TIME=` & `ELEVATION=` across CF calendars (`standard`, `noleap`, `all_leap`, `360_day`)
//! - `TRANSPARENT=FALSE` + `BGCOLOR=0xRRGGBB` and `EXCEPTIONS=XML` preserving HTTP 400/404 status
//! - OGC API - Coverages 1.0 (`/{cog,stac,zarr}/coverage{,/domainset,/rangetype,/schema}`,
//!   `subset=`, `properties=`, `scale-factor=`, GeoTIFF / `.npy` / CoverageJSON, `/conformance`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode};
use serde_json::{Value, json};

struct TestDir(PathBuf);

impl TestDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "cogzilla_807_test_{tag}_{}_{id}",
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

async fn send_raw(
    engine: &Arc<TileEngine>,
    method: Method,
    uri: &str,
    accept: Option<&str>,
    body: Option<Bytes>,
) -> (StatusCode, Option<String>, Option<String>, Bytes) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(a) = accept {
        builder = builder.header("accept", a);
    }
    if body.is_some() {
        builder = builder.header("content-type", "application/json");
    }
    let req = builder.body(Full::new(body.unwrap_or_default())).unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let allow = resp
        .headers()
        .get("allow")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, ct, allow, bytes)
}

async fn get_bytes(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Option<String>, Bytes) {
    let (st, ct, _, bytes) = send_raw(engine, Method::GET, uri, None, None).await;
    (st, ct, bytes)
}

async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> (StatusCode, Option<String>, Value) {
    let (st, ct, bytes) = get_bytes(engine, uri).await;
    let val = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (st, ct, val)
}

fn decode_png_rgba(png: &[u8]) -> (u32, u32, Vec<[u8; 4]>) {
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    let mut pos = 8usize;
    let mut w = 0u32;
    let mut h = 0u32;
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    while pos + 8 <= png.len() {
        let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &png[pos + 4..pos + 8];
        let data = &png[pos + 8..pos + 8 + len];
        if ctype == b"IHDR" {
            w = u32::from_be_bytes(data[0..4].try_into().unwrap());
            h = u32::from_be_bytes(data[4..8].try_into().unwrap());
            color_type = data[9];
        } else if ctype == b"IDAT" {
            idat.extend_from_slice(data);
        }
        pos += 12 + len;
    }
    let bpp = match color_type {
        6 => 4usize,
        2 => 3usize,
        4 => 2usize,
        0 => 1usize,
        other => panic!("unexpected PNG color_type {other}"),
    };
    let stride = (w as usize) * bpp;
    let mut raw = vec![0u8; (h as usize) * (1 + stride)];
    let n = libdeflater::Decompressor::new()
        .zlib_decompress(&idat, &mut raw)
        .expect("zlib decompress PNG");
    assert_eq!(n, raw.len());
    let mut unfilt = vec![0u8; (h as usize) * stride];
    for y in 0..h as usize {
        let filter = raw[y * (1 + stride)];
        let src = &raw[y * (1 + stride) + 1..(y + 1) * (1 + stride)];
        for x in 0..stride {
            let left = if x >= bpp { unfilt[y * stride + x - bpp] } else { 0 };
            let up = if y > 0 { unfilt[(y - 1) * stride + x] } else { 0 };
            let up_left = if x >= bpp && y > 0 {
                unfilt[(y - 1) * stride + x - bpp]
            } else {
                0
            };
            unfilt[y * stride + x] = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(left),
                2 => src[x].wrapping_add(up),
                3 => src[x].wrapping_add(((u16::from(left) + u16::from(up)) / 2) as u8),
                4 => {
                    let p = i32::from(left) + i32::from(up) - i32::from(up_left);
                    let pa = (p - i32::from(left)).abs();
                    let pb = (p - i32::from(up)).abs();
                    let pc = (p - i32::from(up_left)).abs();
                    let pr = if pa <= pb && pa <= pc {
                        left
                    } else if pb <= pc {
                        up
                    } else {
                        up_left
                    };
                    src[x].wrapping_add(pr)
                }
                _ => panic!("unknown PNG filter {filter}"),
            };
        }
    }
    let mut out = Vec::with_capacity((w * h) as usize);
    for c in unfilt.chunks_exact(bpp) {
        match bpp {
            4 => out.push([c[0], c[1], c[2], c[3]]),
            3 => out.push([c[0], c[1], c[2], 255]),
            2 => out.push([c[0], c[0], c[0], c[1]]),
            1 => out.push([c[0], c[0], c[0], 255]),
            _ => unreachable!(),
        }
    }
    (w, h, out)
}

fn parse_npy_f32(npy: &[u8]) -> (Vec<usize>, Vec<f32>) {
    let (shape, data_off) = cogzilla_kernel::f32_npy_shape(npy).expect("valid f32 npy header");
    let vals: Vec<f32> = npy[data_off..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (shape, vals)
}

#[allow(clippy::too_many_arguments)]
fn write_tiled_f32_cog(
    path: &Path,
    width: u32,
    height: u32,
    bands: u16,
    epsg: u16,
    is_projected: bool,
    origin_x: f64,
    origin_y_top: f64,
    px_w: f64,
    px_h: f64,
    val_fn: impl Fn(u16, f64, f64) -> f32,
) {
    let tile_w = 64u32.min(width);
    let tile_h = 64u32.min(height);
    let ntx = width.div_ceil(tile_w);
    let nty = height.div_ceil(tile_h);
    let num_tiles = (ntx * nty * u32::from(bands)) as usize;
    let tile_bytes = (tile_w * tile_h * 4) as usize;

    let num_tags: u16 = 15;
    let extra_start = 8u32 + 2 + u32::from(num_tags) * 12 + 4;
    let offsets_off = extra_start;
    let counts_off = offsets_off + (num_tiles as u32) * 4;
    let scale_off = counts_off + (num_tiles as u32) * 4;
    let tie_off = scale_off + 24;
    let geokey_off = tie_off + 48;
    let data_start = geokey_off + 32;

    let mut tile_offsets = Vec::with_capacity(num_tiles);
    let mut tile_counts = Vec::with_capacity(num_tiles);
    let mut payloads = Vec::with_capacity(num_tiles * tile_bytes);
    let mut cur_off = data_start;

    for b in 0..bands {
        for ty in 0..nty {
            for tx in 0..ntx {
                tile_offsets.push(cur_off);
                tile_counts.push(tile_bytes as u32);
                cur_off += tile_bytes as u32;
                for py in 0..tile_h {
                    for px in 0..tile_w {
                        let gx = tx * tile_w + px;
                        let gy = ty * tile_h + py;
                        let cx = origin_x + (gx as f64 + 0.5) * px_w;
                        let cy = origin_y_top - (gy as f64 + 0.5) * px_h;
                        let v = if gx < width && gy < height {
                            val_fn(b + 1, cx, cy)
                        } else {
                            f32::NAN
                        };
                        payloads.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(cur_off as usize);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&num_tags.to_le_bytes());
    let push_tag = |buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    push_tag(&mut out, 256, 4, 1, width);
    push_tag(&mut out, 257, 4, 1, height);
    push_tag(&mut out, 258, 3, 1, 32);
    push_tag(&mut out, 259, 3, 1, 1);
    push_tag(&mut out, 262, 3, 1, 1);
    push_tag(&mut out, 277, 3, 1, u32::from(bands));
    push_tag(&mut out, 284, 3, 1, 2); // PlanarConfig = Separate
    push_tag(&mut out, 322, 4, 1, tile_w);
    push_tag(&mut out, 323, 4, 1, tile_h);
    push_tag(
        &mut out,
        324,
        4,
        num_tiles as u32,
        if num_tiles == 1 { tile_offsets[0] } else { offsets_off },
    );
    push_tag(
        &mut out,
        325,
        4,
        num_tiles as u32,
        if num_tiles == 1 { tile_counts[0] } else { counts_off },
    );
    push_tag(&mut out, 339, 3, 1, 3); // IEEE float
    push_tag(&mut out, 33550, 12, 3, scale_off);
    push_tag(&mut out, 33922, 12, 6, tie_off);
    push_tag(&mut out, 34735, 3, 16, geokey_off);
    out.extend_from_slice(&0u32.to_le_bytes());

    for o in tile_offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    for c in tile_counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for v in [px_w, px_h, 0.0_f64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in [0.0, 0.0, 0.0, origin_x, origin_y_top, 0.0_f64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let geokeys: [u16; 16] = if is_projected {
        [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]
    } else {
        [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, epsg]
    };
    for g in geokeys {
        out.extend_from_slice(&g.to_le_bytes());
    }
    out.extend_from_slice(&payloads);
    fs::write(path, out).unwrap();
}

fn write_v3_coord_1d(
    dir: &Path,
    name: &str,
    axis: &str,
    values: &[f64],
    attrs: Value,
) {
    let var_dir = dir.join(name);
    fs::create_dir_all(var_dir.join("c")).unwrap();
    let mut a = attrs.as_object().cloned().unwrap_or_default();
    a.insert("_ARRAY_DIMENSIONS".into(), json!([axis]));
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
        "attributes": Value::Object(a),
    });
    fs::write(var_dir.join("zarr.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    let mut raw = Vec::with_capacity(values.len() * 8);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(var_dir.join("c/0"), raw).unwrap();
}

fn write_v3_array_f32(
    dir: &Path,
    name: &str,
    shape: &[usize],
    dim_names: &[&str],
    values: &[f32],
    attrs: Value,
) {
    let var_dir = dir.join(name);
    let zeros: Vec<String> = vec!["0".to_string(); shape.len()];
    let chunk_path = var_dir.join(format!("c/{}", zeros.join("/")));
    fs::create_dir_all(chunk_path.parent().unwrap()).unwrap();
    let mut a = attrs.as_object().cloned().unwrap_or_default();
    a.insert("_ARRAY_DIMENSIONS".into(), json!(dim_names));
    let meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": "float32",
        "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": shape } },
        "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
        "fill_value": "NaN",
        "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
        "dimension_names": dim_names,
        "attributes": Value::Object(a),
    });
    fs::write(var_dir.join("zarr.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    assert_eq!(values.len(), shape.iter().product::<usize>());
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(chunk_path, raw).unwrap();
}

fn build_4d_cf_zarr(root: &Path, calendar: &str) {
    fs::create_dir_all(root).unwrap();
    fs::write(
        root.join("zarr.json"),
        serde_json::to_vec_pretty(&json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {}
        }))
        .unwrap(),
    )
    .unwrap();
    let lons: Vec<f64> = (0..8).map(|c| 10.125 + (c as f64) * 0.25).collect();
    let lats: Vec<f64> = (0..8).map(|r| 21.875 - (r as f64) * 0.25).collect();
    let times = [0.0, 59.0, 90.0]; // calendar-sensitive days since 2000-01-01
    let elevs = [100.0, 500.0];
    write_v3_coord_1d(root, "lon", "lon", &lons, json!({"units": "degrees_east"}));
    write_v3_coord_1d(root, "lat", "lat", &lats, json!({"units": "degrees_north"}));
    write_v3_coord_1d(
        root,
        "time",
        "time",
        &times,
        json!({"units": "days since 2000-01-01", "calendar": calendar}),
    );
    write_v3_coord_1d(
        root,
        "elevation",
        "elevation",
        &elevs,
        json!({"units": "m", "positive": "up"}),
    );

    let mut vals = Vec::with_capacity(3 * 2 * 8 * 8);
    for t in 0..3 {
        for z in 0..2 {
            for r in 0..8 {
                for c in 0..8 {
                    vals.push((t as f32) * 1000.0 + (z as f32) * 100.0 + (r as f32) * 10.0 + (c as f32));
                }
            }
        }
    }
    write_v3_array_f32(
        root,
        "temp",
        &[3, 2, 8, 8],
        &["time", "elevation", "lat", "lon"],
        &vals,
        json!({"units": "K", "long_name": "Temperature"}),
    );
}

#[tokio::test]
async fn wms_multi_router_capabilities_queryable_dimensions_and_extra_crs() {
    let dir = TestDir::new("wms_caps");
    let engine = test_engine();

    let cog_path = dir.path().join("cog4326.tif");
    write_tiled_f32_cog(&cog_path, 16, 16, 2, 4326, false, 10.0, 22.0, 0.125, 0.125, |b, x, y| {
        (b as f32) * 100.0 + (x as f32) + (y as f32)
    });
    let cog_url = cog_path.to_string_lossy().to_string();

    let cog3035_path = dir.path().join("cog3035.tif");
    write_tiled_f32_cog(
        &cog3035_path,
        16,
        16,
        1,
        3035,
        true,
        4_000_000.0,
        3_000_000.0,
        1000.0,
        1000.0,
        |_, x, y| ((x - 4_000_000.0) / 100.0 + (y - 2_984_000.0) / 100.0) as f32,
    );
    let cog3035_url = cog3035_path.to_string_lossy().to_string();

    let stac_path = dir.path().join("item.json");
    fs::write(
        &stac_path,
        serde_json::to_string_pretty(&json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "item-807",
            "geometry": { "type": "Polygon", "coordinates": [[[10.0, 20.0], [12.0, 20.0], [12.0, 22.0], [10.0, 22.0], [10.0, 20.0]]] },
            "bbox": [10.0, 20.0, 12.0, 22.0],
            "properties": { "datetime": "2024-05-01T00:00:00Z" },
            "assets": {
                "band1": { "href": cog_url, "type": "image/tiff; application=geotiff" }
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let stac_url = stac_path.to_string_lossy().to_string();

    let mj_path = dir.path().join("mosaic.json");
    fs::write(
        &mj_path,
        serde_json::to_string_pretty(&json!({
            "mosaicjson": "0.0.3",
            "name": "mj807",
            "minzoom": 1,
            "maxzoom": 10,
            "bounds": [10.0, 20.0, 12.0, 22.0],
            "quadkey_zoom": 1,
            "tiles": { "1": [cog_url] }
        }))
        .unwrap(),
    )
    .unwrap();
    let mj_url = mj_path.to_string_lossy().to_string();

    let (st_reg, _, _, _) = send_raw(
        &engine,
        Method::POST,
        "/mosaic/register",
        None,
        Some(Bytes::from(
            json!({
                "name": "cat807",
                "catalog": {
                    "type": "FeatureCollection",
                    "features": [{
                        "type": "Feature",
                        "bbox": [10.0, 20.0, 12.0, 22.0],
                        "geometry": { "type": "Polygon", "coordinates": [[[10.0, 20.0], [12.0, 20.0], [12.0, 22.0], [10.0, 22.0], [10.0, 20.0]]] },
                        "assets": { "visual": { "href": cog_url } }
                    }]
                }
            })
            .to_string(),
        )),
    )
    .await;
    assert!(st_reg.is_success(), "mosaic register failed: {st_reg}");

    let zarr_dir = dir.path().join("cf4d.zarr");
    build_4d_cf_zarr(&zarr_dir, "noleap");
    let zarr_url = zarr_dir.to_string_lossy().to_string();

    for uri in [
        format!("/cog/wms?SERVICE=WMS&REQUEST=GetCapabilities&url={cog_url}"),
        format!("/stac/wms?SERVICE=WMS&REQUEST=GetCapabilities&url={stac_url}&assets=band1"),
        format!("/mosaicjson/wms?SERVICE=WMS&REQUEST=GetCapabilities&url={mj_url}"),
        "/mosaic/cat807/wms?SERVICE=WMS&REQUEST=GetCapabilities".to_string(),
        format!("/zarr/wms?SERVICE=WMS&REQUEST=GetCapabilities&url={zarr_url}"),
    ] {
        let (st, ct, body) = get_bytes(&engine, &uri).await;
        assert_eq!(st, StatusCode::OK, "GetCapabilities failed for {uri}");
        assert!(ct.unwrap_or_default().contains("xml"));
        let xml = String::from_utf8(body.to_vec()).unwrap();
        assert!(xml.contains("queryable=\"1\""), "missing queryable=1 on {uri}:\n{xml}");
        assert!(xml.contains("<GetFeatureInfo>"), "missing <GetFeatureInfo> on {uri}");
        assert!(xml.contains("<Format>application/geo+json</Format>"));
        assert!(xml.contains("<Format>application/json</Format>"));
        assert!(xml.contains("<Format>text/plain</Format>"));
        assert!(xml.contains("<CRS>CRS:84</CRS>"));
        assert!(xml.contains("<CRS>EPSG:4326</CRS>"));
        assert!(xml.contains("<CRS>EPSG:3857</CRS>"));
    }

    // Zarr GetCapabilities exposes time (ISO8601) and elevation dimensions
    let (_, _, z_xml_b) = get_bytes(
        &engine,
        &format!("/zarr/wms?REQUEST=GetCapabilities&url={zarr_url}"),
    )
    .await;
    let z_xml = String::from_utf8(z_xml_b.to_vec()).unwrap();
    assert!(z_xml.contains("<Dimension name=\"time\" units=\"ISO8601\""), "missing time dim:\n{z_xml}");
    assert!(z_xml.contains("2000-01-01T00:00:00"), "missing ISO time values:\n{z_xml}");
    assert!(z_xml.contains("<Dimension name=\"elevation\" units=\"m\""), "missing elev dim:\n{z_xml}");

    // EPSG:3035 extra CRS BoundingBox in WMS Capabilities uses Northing/Easting axis order,
    // and GetMap swaps Northing/Easting (1.3.0) vs Easting/Northing (1.1.1).
    let (_, _, c130_b) = get_bytes(
        &engine,
        &format!("/cog/wms?REQUEST=GetCapabilities&VERSION=1.3.0&url={cog3035_url}"),
    )
    .await;
    let c130 = String::from_utf8(c130_b.to_vec()).unwrap();
    let b130_line = c130
        .lines()
        .find(|l| l.contains("CRS=\"EPSG:3035\""))
        .expect("missing CRS=EPSG:3035 BoundingBox in 1.3.0");
    let minx_130: f64 = b130_line
        .split("minx=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let miny_130: f64 = b130_line
        .split("miny=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        minx_130 < 3_100_000.0 && miny_130 > 3_900_000.0,
        "expected Northing-first minx(~2.98M), miny(~4.00M) in 1.3.0, got {b130_line}"
    );
    let (st_m130, _, px_m130) = get_bytes(
        &engine,
        &format!(
            "/cog/wms?VERSION=1.3.0&REQUEST=GetMap&CRS=EPSG:3035&BBOX=2984000,4000000,3000000,4016000&WIDTH=8&HEIGHT=8&FORMAT=image/png&rescale=0,320&url={cog3035_url}"
        ),
    )
    .await;
    let (st_m111, _, px_m111) = get_bytes(
        &engine,
        &format!(
            "/cog/wms?VERSION=1.1.1&REQUEST=GetMap&SRS=EPSG:3035&BBOX=4000000,2984000,4016000,3000000&WIDTH=8&HEIGHT=8&FORMAT=image/png&rescale=0,320&url={cog3035_url}"
        ),
    )
    .await;
    assert_eq!(st_m130, StatusCode::OK);
    assert_eq!(st_m111, StatusCode::OK);
    assert_eq!(decode_png_rgba(&px_m130), decode_png_rgba(&px_m111));

    // STAC, MosaicJSON, and /mosaic/{name} GetMap + GetFeatureInfo end-to-end
    for gm_uri in [
        format!(
            "/stac/wms?VERSION=1.3.0&REQUEST=GetMap&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=8&HEIGHT=8&FORMAT=image/png&rescale=200,300&url={stac_url}&assets=band1"
        ),
        format!(
            "/mosaicjson/wms?VERSION=1.3.0&REQUEST=GetMap&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=8&HEIGHT=8&FORMAT=image/png&rescale=200,300&url={mj_url}"
        ),
        "/mosaic/cat807/wms?VERSION=1.3.0&REQUEST=GetMap&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=8&HEIGHT=8&FORMAT=image/png&rescale=200,300".to_string(),
    ] {
        let (st, ct, b) = get_bytes(&engine, &gm_uri).await;
        assert_eq!(st, StatusCode::OK, "GetMap failed for {gm_uri}: {}", String::from_utf8_lossy(&b));
        assert_eq!(ct.as_deref(), Some("image/png"));
        let (w, h, _) = decode_png_rgba(&b);
        assert_eq!((w, h), (8, 8));
    }
    for gfi_uri in [
        format!(
            "/stac/wms?VERSION=1.3.0&REQUEST=GetFeatureInfo&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=8&HEIGHT=8&I=2&J=2&INFO_FORMAT=application/geo%2Bjson&url={stac_url}&assets=band1"
        ),
        format!(
            "/mosaicjson/wms?VERSION=1.3.0&REQUEST=GetFeatureInfo&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=8&HEIGHT=8&I=2&J=2&INFO_FORMAT=application/geo%2Bjson&url={mj_url}"
        ),
        "/mosaic/cat807/wms?VERSION=1.3.0&REQUEST=GetFeatureInfo&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=8&HEIGHT=8&I=2&J=2&INFO_FORMAT=application/geo%2Bjson".to_string(),
    ] {
        let (st, ct, val) = get_json(&engine, &gfi_uri).await;
        assert_eq!(st, StatusCode::OK, "GetFeatureInfo failed for {gfi_uri}: {val}");
        assert_eq!(ct.as_deref(), Some("application/geo+json"));
        assert_eq!(val["type"], "FeatureCollection");
        assert!(!val["features"].as_array().unwrap().is_empty());
    }
}

#[tokio::test]
async fn wms_getmap_111_vs_130_axis_order_and_bgcolor_compositing() {
    let dir = TestDir::new("wms_map");
    let engine = test_engine();
    let cog_path = dir.path().join("grad.tif");
    write_tiled_f32_cog(&cog_path, 32, 32, 1, 4326, false, 10.0, 22.0, 0.0625, 0.0625, |_, lon, lat| {
        if lon >= 11.5 && lat <= 20.5 {
            f32::NAN
        } else {
            ((lon - 10.0) * 50.0 + (lat - 20.0) * 50.0) as f32
        }
    });
    let cog_url = cog_path.to_string_lossy().to_string();

    // Equivalent boxes across 1.3.0 EPSG:4326 (lat,lon), 1.3.0 CRS:84 (lon,lat), and 1.1.1 EPSG:4326 (lon,lat)
    let (s1, _, b1) = get_bytes(
        &engine,
        &format!(
            "/cog/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&CRS=EPSG:4326&BBOX=20.0,10.0,22.0,12.0&WIDTH=16&HEIGHT=16&FORMAT=image/png&rescale=0,200&url={cog_url}"
        ),
    )
    .await;
    let (s2, _, b2) = get_bytes(
        &engine,
        &format!(
            "/cog/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=16&HEIGHT=16&FORMAT=image/png&rescale=0,200&url={cog_url}"
        ),
    )
    .await;
    let (s3, _, b3) = get_bytes(
        &engine,
        &format!(
            "/cog/wms?SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap&SRS=EPSG:4326&BBOX=10.0,20.0,12.0,22.0&WIDTH=16&HEIGHT=16&FORMAT=image/png&rescale=0,200&url={cog_url}"
        ),
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(s3, StatusCode::OK);
    assert_eq!(decode_png_rgba(&b1), decode_png_rgba(&b2));
    assert_eq!(decode_png_rgba(&b1), decode_png_rgba(&b3));

    // TRANSPARENT=FALSE&BGCOLOR=0x112233 composites nodata/OOB corner (SE pixel) with opaque #112233
    let (sb, _, bbg) = get_bytes(
        &engine,
        &format!(
            "/cog/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=16&HEIGHT=16&FORMAT=image/png&TRANSPARENT=FALSE&BGCOLOR=0x112233&rescale=0,200&url={cog_url}"
        ),
    )
    .await;
    assert_eq!(sb, StatusCode::OK);
    let (w, h, px) = decode_png_rgba(&bbg);
    assert_eq!((w, h), (16, 16));
    let se_pixel = px[15 * 16 + 15];
    assert_eq!(se_pixel, [0x11, 0x22, 0x33, 255]);
}

#[tokio::test]
async fn wms_getfeatureinfo_subpixel_parity_formats_and_oob() {
    let dir = TestDir::new("wms_gfi");
    let engine = test_engine();
    let cog_path = dir.path().join("gfi.tif");
    write_tiled_f32_cog(&cog_path, 16, 16, 2, 4326, false, 10.0, 22.0, 0.125, 0.125, |b, lon, lat| {
        (b as f32) * 100.0 + (lon as f32) * 3.0 + (lat as f32) * 5.0
    });
    let cog_url = cog_path.to_string_lossy().to_string();

    let zarr_dir = dir.path().join("zarr_gfi.zarr");
    build_4d_cf_zarr(&zarr_dir, "standard");
    let zarr_url = zarr_dir.to_string_lossy().to_string();

    // Pick pixel (I=3, J=2) on 16x16 grid over [10,20,12,22]:
    // lon = 10 + 3.5 * (2/16) = 10.4375, lat = 22 - 2.5 * (2/16) = 21.6875
    let expected_lon = 10.4375_f64;
    let expected_lat = 21.6875_f64;
    let (pt_st, _, pt_val) = get_json(
        &engine,
        &format!("/cog/point/{expected_lon},{expected_lat}?url={cog_url}"),
    )
    .await;
    assert_eq!(pt_st, StatusCode::OK);

    // 1.3.0 GetFeatureInfo (application/json + application/geo+json + text/plain)
    let (st_gfi, ct_gfi, gfi_json) = get_json(
        &engine,
        &format!(
            "/cog/wms?VERSION=1.3.0&REQUEST=GetFeatureInfo&CRS=EPSG:4326&BBOX=20.0,10.0,22.0,12.0&WIDTH=16&HEIGHT=16&I=3&J=2&INFO_FORMAT=application/json&url={cog_url}"
        ),
    )
    .await;
    assert_eq!(st_gfi, StatusCode::OK);
    assert_eq!(ct_gfi.as_deref(), Some("application/json"));
    let gfi_coords = gfi_json["coordinates"].as_array().unwrap();
    assert!((gfi_coords[0].as_f64().unwrap() - expected_lon).abs() < 1e-6);
    assert!((gfi_coords[1].as_f64().unwrap() - expected_lat).abs() < 1e-6);
    let gfi_vals = gfi_json["values"].as_array().unwrap();
    let pt_vals = pt_val["values"].as_array().unwrap();
    assert!((gfi_vals[0].as_f64().unwrap() - pt_vals[0].as_f64().unwrap()).abs() < 1e-6);
    assert!((gfi_vals[1].as_f64().unwrap() - pt_vals[1].as_f64().unwrap()).abs() < 1e-6);

    // 1.1.1 uses X/Y and application/geo+json
    let (st_111, ct_111, gfi_111) = get_json(
        &engine,
        &format!(
            "/cog/wms?VERSION=1.1.1&REQUEST=GetFeatureInfo&SRS=EPSG:4326&BBOX=10.0,20.0,12.0,22.0&WIDTH=16&HEIGHT=16&X=3&Y=2&INFO_FORMAT=application/geo%2Bjson&url={cog_url}"
        ),
    )
    .await;
    assert_eq!(st_111, StatusCode::OK);
    assert_eq!(ct_111.as_deref(), Some("application/geo+json"));
    assert_eq!(gfi_111["type"], "FeatureCollection");
    let gj_coords = gfi_111["features"][0]["geometry"]["coordinates"].as_array().unwrap();
    assert!((gj_coords[0].as_f64().unwrap() - expected_lon).abs() < 1e-6);
    assert!((gj_coords[1].as_f64().unwrap() - expected_lat).abs() < 1e-6);
    assert_eq!(gfi_111["features"][0]["properties"]["values"], gfi_json["values"]);

    // text/plain
    let (st_txt, ct_txt, txt_bytes) = get_bytes(
        &engine,
        &format!(
            "/cog/wms?VERSION=1.3.0&REQUEST=GetFeatureInfo&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=16&HEIGHT=16&I=3&J=2&INFO_FORMAT=text/plain&url={cog_url}"
        ),
    )
    .await;
    assert_eq!(st_txt, StatusCode::OK);
    assert!(ct_txt.unwrap_or_default().starts_with("text/plain"));
    assert!(String::from_utf8(txt_bytes.to_vec()).unwrap().contains("b1 ="));

    // Out-of-bounds pixel returns 400 InvalidPoint (XML when EXCEPTIONS=XML)
    let (st_oob, ct_oob, oob_b) = get_bytes(
        &engine,
        &format!(
            "/cog/wms?VERSION=1.3.0&REQUEST=GetFeatureInfo&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=16&HEIGHT=16&I=99&J=2&EXCEPTIONS=XML&url={cog_url}"
        ),
    )
    .await;
    assert_eq!(st_oob, StatusCode::BAD_REQUEST);
    assert_eq!(ct_oob.as_deref(), Some("text/xml"));
    let oob_xml = String::from_utf8(oob_b.to_vec()).unwrap();
    assert!(oob_xml.contains("InvalidPoint"));

    // Zarr GetFeatureInfo with TIME & ELEVATION matches /zarr/point?...&sel=
    let (st_zp, _, zp_val) = get_json(
        &engine,
        &format!("/zarr/point/10.375,21.625?url={zarr_url}&sel=time=2000-02-29T00:00:00&sel=elevation=500"),
    )
    .await;
    assert_eq!(st_zp, StatusCode::OK);
    let (st_zg, _, zg_val) = get_json(
        &engine,
        &format!(
            "/zarr/wms?VERSION=1.3.0&REQUEST=GetFeatureInfo&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=8&HEIGHT=8&I=1&J=1&TIME=2000-02-29T00:00:00&ELEVATION=500&INFO_FORMAT=application/json&url={zarr_url}"
        ),
    )
    .await;
    assert_eq!(st_zg, StatusCode::OK);
    assert!(
        (zg_val["values"][0].as_f64().unwrap() - zp_val["values"][0].as_f64().unwrap()).abs()
            < 1e-6
    );
}

#[tokio::test]
async fn wms_zarr_cf_calendars_and_xml_exceptions() {
    let dir = TestDir::new("wms_cal");
    let engine = test_engine();

    // Verify noleap (day 59 -> 2000-03-01), all_leap (day 59 -> 2000-02-29), 360_day (day 59 -> 2000-02-30)
    for (cal, expected_t1_iso) in [
        ("noleap", "2000-03-01T00:00:00"),
        ("all_leap", "2000-02-29T00:00:00"),
        ("360_day", "2000-02-30T00:00:00"),
    ] {
        let z_dir = dir.path().join(format!("cal_{cal}.zarr"));
        build_4d_cf_zarr(&z_dir, cal);
        let z_url = z_dir.to_string_lossy().to_string();
        let (st, _, res) = get_json(
            &engine,
            &format!(
                "/zarr/wms?VERSION=1.3.0&REQUEST=GetFeatureInfo&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=8&HEIGHT=8&I=0&J=0&TIME={expected_t1_iso}&ELEVATION=100&INFO_FORMAT=application/json&url={z_url}"
            ),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "failed on calendar {cal} {expected_t1_iso}: {res}");
        // slice index t=1, z=0, r=0, c=0 => 1000.0
        assert!((res["values"][0].as_f64().unwrap() - 1000.0).abs() < 1e-5);
    }

    // TIME=current & interval TIME=start/end on GetMap
    let z_std = dir.path().join("cal_std.zarr");
    build_4d_cf_zarr(&z_std, "standard");
    let z_url = z_std.to_string_lossy().to_string();
    let (st_cur, _, cur_b) = get_bytes(
        &engine,
        &format!("/zarr/wms?VERSION=1.3.0&REQUEST=GetMap&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=8&HEIGHT=8&TIME=current&ELEVATION=100&FORMAT=image/png&url={z_url}"),
    )
    .await;
    assert_eq!(st_cur, StatusCode::OK, "TIME=current failed: {}", String::from_utf8_lossy(&cur_b));
    let (st_rng, _, rng_b) = get_bytes(
        &engine,
        &format!("/zarr/wms?VERSION=1.3.0&REQUEST=GetMap&CRS=CRS:84&BBOX=10.0,20.0,12.0,22.0&WIDTH=8&HEIGHT=8&TIME=2000-01-01T00:00:00/2000-03-31T00:00:00&ELEVATION=100&FORMAT=image/png&url={z_url}"),
    )
    .await;
    assert_eq!(st_rng, StatusCode::OK, "TIME interval failed: {}", String::from_utf8_lossy(&rng_b));

    // EXCEPTIONS=XML preserves 400 and 404
    let (st_bad_crs, ct_bad_crs, xml_bad_crs) = get_bytes(
        &engine,
        &format!("/zarr/wms?VERSION=1.3.0&REQUEST=GetMap&CRS=EPSG:999999&BBOX=10,20,12,22&WIDTH=8&HEIGHT=8&EXCEPTIONS=XML&url={z_url}"),
    )
    .await;
    assert_eq!(st_bad_crs, StatusCode::BAD_REQUEST);
    assert_eq!(ct_bad_crs.as_deref(), Some("text/xml"));
    assert!(String::from_utf8(xml_bad_crs.to_vec()).unwrap().contains("ServiceExceptionReport"));

    let (st_404, ct_404, xml_404) = get_bytes(
        &engine,
        "/mosaic/missing_cat/wms?REQUEST=GetCapabilities&VERSION=1.3.0&EXCEPTIONS=XML",
    )
    .await;
    assert_eq!(st_404, StatusCode::NOT_FOUND);
    assert_eq!(ct_404.as_deref(), Some("text/xml"));
    assert!(String::from_utf8(xml_404.to_vec()).unwrap().contains("LayerNotDefined"));

    // Unparameterized /mosaic/x/wms returns 400 (OpenAPI contract!)
    let (st_unparam, _, _) = get_bytes(&engine, "/mosaic/missing_cat/wms").await;
    assert_eq!(st_unparam, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn ogc_coverages_cog_stac_zarr_subsetting_scaling_and_encodings() {
    let dir = TestDir::new("coverages");
    let engine = test_engine();

    // Conformance includes OGC API Coverages URIs
    let (st_conf, _, conf) = get_json(&engine, "/conformance").await;
    assert_eq!(st_conf, StatusCode::OK);
    let arr = conf["conformsTo"].as_array().unwrap();
    assert!(
        arr.iter()
            .any(|v| v == "http://www.opengis.net/spec/ogcapi-coverages-1/1.0/conf/core")
    );
    assert!(
        arr.iter()
            .any(|v| v == "http://www.opengis.net/spec/ogcapi-coverages-1/1.0/conf/coveragejson")
    );

    // 2-band Float32 COG over [10..12, 20..22] (16x16, pixel size 0.125)
    let cog_path = dir.path().join("cov.tif");
    write_tiled_f32_cog(&cog_path, 16, 16, 2, 4326, false, 10.0, 22.0, 0.125, 0.125, |b, lon, lat| {
        (b as f32) * 100.0 + (lon as f32) + (lat as f32)
    });
    let cog_url = cog_path.to_string_lossy().to_string();

    // domainset, rangetype, schema
    let (st_ds, _, ds) = get_json(&engine, &format!("/cog/coverage/domainset?url={cog_url}")).await;
    assert_eq!(st_ds, StatusCode::OK);
    assert_eq!(ds["type"], "DomainSet");
    assert_eq!(ds["generalGrid"]["gridLimits"]["axis"][0]["upperBound"], 15);

    let (st_rt, _, rt) = get_json(&engine, &format!("/cog/coverage/rangetype?url={cog_url}")).await;
    assert_eq!(st_rt, StatusCode::OK);
    assert_eq!(rt["type"], "DataRecord");
    assert_eq!(rt["field"].as_array().unwrap().len(), 2);

    let (st_sc, _, sc) = get_json(&engine, &format!("/cog/coverage/schema?url={cog_url}")).await;
    assert_eq!(st_sc, StatusCode::OK);
    assert!(sc["properties"]["b1"].is_object());
    assert!(sc["properties"]["b2"].is_object());

    // COG subset + properties + scale-factor -> .npy
    let (st_npy, ct_npy, npy_b) = get_bytes(
        &engine,
        &format!("/cog/coverage?url={cog_url}&subset=Lon(10.0:11.0),Lat(21.0:22.0)&properties=b2&scale-factor=2&f=npy"),
    )
    .await;
    assert_eq!(st_npy, StatusCode::OK);
    assert_eq!(ct_npy.as_deref(), Some("application/x-binary"));
    let (shape, vals) = parse_npy_f32(&npy_b);
    assert_eq!(shape, vec![1, 4, 4]);
    // Center of top-left 4x4 pixel over [10..11, 21..22]: lon=10.125, lat=21.875 => 200 + 10.125 + 21.875 = 232.0
    assert!((vals[0] - 232.0).abs() < 0.2, "got {}", vals[0]);

    // COG GeoTIFF output
    let (st_tif, ct_tif, tif_b) = get_bytes(
        &engine,
        &format!("/cog/coverage?url={cog_url}&subset=Lon(10.0:11.0),Lat(21.0:22.0)&f=tif"),
    )
    .await;
    assert_eq!(st_tif, StatusCode::OK);
    assert_eq!(ct_tif.as_deref(), Some("image/tiff; application=geotiff"));
    assert_eq!(&tif_b[..4], b"II\x2a\x00");

    // COG CoverageJSON output
    let (st_cj, ct_cj, cj_val) = get_json(
        &engine,
        &format!("/cog/coverage?url={cog_url}&subset=Lon(10.0:10.5),Lat(21.5:22.0)&properties=b1&f=covjson"),
    )
    .await;
    assert_eq!(st_cj, StatusCode::OK);
    assert_eq!(ct_cj.as_deref(), Some("application/prs.coverage+json"));
    assert_eq!(cj_val["type"], "Coverage");
    assert_eq!(cj_val["ranges"]["b1"]["shape"], json!([4, 4]));

    // COG subset in Lon/Lat reprojected to EPSG:3857 via ?crs=
    let (st_3857, ct_3857, cj_3857) = get_json(
        &engine,
        &format!(
            "/cog/coverage?url={cog_url}&subset=Lon(10.0:11.0),Lat(21.0:22.0)&crs=EPSG:3857&scale-size=X(4),Y(4)&f=covjson"
        ),
    )
    .await;
    assert_eq!(st_3857, StatusCode::OK);
    assert_eq!(ct_3857.as_deref(), Some("application/prs.coverage+json"));
    assert_eq!(
        cj_3857["domain"]["referencing"][0]["system"]["type"],
        "ProjectedCRS"
    );
    assert_eq!(
        cj_3857["domain"]["referencing"][0]["system"]["id"],
        "http://www.opengis.net/def/crs/EPSG/0/3857"
    );

    // STAC CoverageJSON
    let stac_path = dir.path().join("cov_item.json");
    fs::write(
        &stac_path,
        serde_json::to_string_pretty(&json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "stac-cov",
            "geometry": { "type": "Polygon", "coordinates": [[[10.0, 20.0], [12.0, 20.0], [12.0, 22.0], [10.0, 22.0], [10.0, 20.0]]] },
            "bbox": [10.0, 20.0, 12.0, 22.0],
            "properties": { "datetime": "2024-05-01T00:00:00Z" },
            "assets": { "b1": { "href": cog_url, "type": "image/tiff; application=geotiff" } }
        }))
        .unwrap(),
    )
    .unwrap();
    let stac_url = stac_path.to_string_lossy().to_string();
    let (st_scv, ct_scv, scv_val) = get_json(
        &engine,
        &format!("/stac/coverage?url={stac_url}&assets=b1&subset=Lon(10.0:10.5),Lat(21.5:22.0)&f=covjson"),
    )
    .await;
    assert_eq!(st_scv, StatusCode::OK);
    assert_eq!(ct_scv.as_deref(), Some("application/prs.coverage+json"));
    assert_eq!(scv_val["domain"]["domainType"], "Grid");

    // Zarr 4D N-D Coverages (subset spatial + time interval + single elevation -> 3D [T=2, Z=1, H=4, W=4] in NPY & CoverageJSON!)
    let zarr_dir = dir.path().join("zarr_cov.zarr");
    build_4d_cf_zarr(&zarr_dir, "standard");
    let zarr_url = zarr_dir.to_string_lossy().to_string();

    let (st_zds, _, zds) = get_json(&engine, &format!("/zarr/coverage/domainset?url={zarr_url}")).await;
    assert_eq!(st_zds, StatusCode::OK);
    assert_eq!(zds["generalGrid"]["axisLabels"], json!(["Lon", "Lat", "time", "elevation"]));

    let (st_z_npy, _, z_npy_b) = get_bytes(
        &engine,
        &format!(
            "/zarr/coverage?url={zarr_url}&subset=Lon(10.0:11.0),Lat(21.0:22.0)&subset=time(%222000-01-01T00:00:00%22:%222000-02-29T00:00:00%22),elevation(500)&f=npy"
        ),
    )
    .await;
    assert_eq!(st_z_npy, StatusCode::OK);
    let (z_shape, z_vals) = parse_npy_f32(&z_npy_b);
    assert_eq!(z_shape, vec![2, 1, 4, 4]);
    // t=0, z=1 (elev=500), r=0, c=0 => 100.0; t=1, z=1, r=0, c=0 => 1100.0
    assert!((z_vals[0] - 100.0).abs() < 1e-4, "got {}", z_vals[0]);
    assert!((z_vals[16] - 1100.0).abs() < 1e-4, "got {}", z_vals[16]);

    let (st_z_cj, ct_z_cj, z_cj) = get_json(
        &engine,
        &format!(
            "/zarr/coverage?url={zarr_url}&subset=Lon(10.0:11.0),Lat(21.0:22.0)&subset=time(%222000-01-01T00:00:00%22:%222000-02-29T00:00:00%22),elevation(500)&f=covjson"
        ),
    )
    .await;
    assert_eq!(st_z_cj, StatusCode::OK);
    assert_eq!(ct_z_cj.as_deref(), Some("application/prs.coverage+json"));
    assert_eq!(z_cj["ranges"]["temp"]["axisNames"], json!(["t", "z", "y", "x"]));
    assert_eq!(z_cj["ranges"]["temp"]["shape"], json!([2, 1, 4, 4]));

    // 405 Method Not Allowed checks
    for p in [
        format!("/cog/wms?url={cog_url}"),
        format!("/stac/wms?url={stac_url}"),
        format!("/zarr/wms?url={zarr_url}"),
        format!("/cog/coverage?url={cog_url}"),
        format!("/stac/coverage?url={stac_url}"),
        format!("/zarr/coverage?url={zarr_url}"),
        format!("/cog/coverage/domainset?url={cog_url}"),
    ] {
        let (st_post, _, allow, _) = send_raw(&engine, Method::POST, &p, None, None).await;
        assert_eq!(st_post, StatusCode::METHOD_NOT_ALLOWED, "expected 405 on POST {p}");
        assert_eq!(allow.as_deref(), Some("GET, HEAD"));
    }
}
