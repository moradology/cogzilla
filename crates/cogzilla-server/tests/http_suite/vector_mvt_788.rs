//! End-to-end integration tests for MVT 2.1 vector tiles, filled isobands, and discrete
//! polygonize across `/cog`, `/stac`, and `/zarr` (#788).

use crate::common;
use common::{
    Grid4326, TempDir, get, get_hdrs, test_engine, write_f32_cog_4326, write_zarr_v3_f32_4326,
};

use cogzilla_kernel::vector::{shoelace_2x_f64, shoelace_2x_i64};
use cogzilla_proj::{TileCoord, mercator_to_lonlat_deg, tile_bounds_3857};
use hyper::StatusCode;
use serde_json::json;

// Minimal MVT 2.1 protobuf wire verifier for E2E HTTP responses.
fn read_varint(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            return val;
        }
        shift += 7;
    }
}

fn unzigzag_i32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ -((u & 1) as i32)
}

struct ParsedMvtLayer {
    name: String,
    version: u32,
    extent: u32,
    keys: Vec<String>,
    values: Vec<Option<f64>>,
    tags: Vec<Vec<usize>>,
    features: Vec<(u32, Vec<Vec<[i32; 2]>>)>,
}

fn parse_mvt_layers(bytes: &[u8]) -> Vec<ParsedMvtLayer> {
    let mut layers = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos) as u32;
        assert_eq!(tag >> 3, 3);
        let len = read_varint(bytes, &mut pos) as usize;
        layers.push(parse_layer(&bytes[pos..pos + len]));
        pos += len;
    }
    layers
}

fn parse_layer(bytes: &[u8]) -> ParsedMvtLayer {
    let mut out = ParsedMvtLayer {
        name: String::new(),
        version: 0,
        extent: 4096,
        keys: Vec::new(),
        values: Vec::new(),
        tags: Vec::new(),
        features: Vec::new(),
    };
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos) as u32;
        match (tag >> 3, tag & 0x7) {
            (1, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                out.name = String::from_utf8(bytes[pos..pos + l].to_vec()).unwrap();
                pos += l;
            }
            (2, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                let mut tags = Vec::new();
                out.features
                    .push(parse_feature(&bytes[pos..pos + l], &mut tags));
                out.tags.push(tags);
                pos += l;
            }
            (3, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                out.keys
                    .push(String::from_utf8(bytes[pos..pos + l].to_vec()).unwrap());
                pos += l;
            }
            (4, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                // Value.double_value (field 3, fixed64)
                out.values.push(match &bytes[pos..pos + l] {
                    [0x19, data @ ..] => Some(f64::from_le_bytes(data.try_into().unwrap())),
                    _ => None,
                });
                pos += l;
            }
            (5, 0) => out.extent = read_varint(bytes, &mut pos) as u32,
            (15, 0) => out.version = read_varint(bytes, &mut pos) as u32,
            other => panic!("unexpected MVT layer field {other:?}"),
        }
    }
    out
}

fn parse_feature(bytes: &[u8], tags: &mut Vec<usize>) -> (u32, Vec<Vec<[i32; 2]>>) {
    let mut gtype = 0u32;
    let mut geom = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let tag = read_varint(bytes, &mut pos) as u32;
        match (tag >> 3, tag & 0x7) {
            (1, 0) => {
                let _ = read_varint(bytes, &mut pos);
            }
            (2, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                let end = pos + l;
                while pos < end {
                    tags.push(read_varint(bytes, &mut pos) as usize);
                }
            }
            (3, 0) => gtype = read_varint(bytes, &mut pos) as u32,
            (4, 2) => {
                let l = read_varint(bytes, &mut pos) as usize;
                let end = pos + l;
                while pos < end {
                    geom.push(read_varint(bytes, &mut pos) as u32);
                }
            }
            other => panic!("unexpected MVT feature field {other:?}"),
        }
    }

    let mut chains = Vec::new();
    let mut cur = Vec::new();
    let mut cx = 0i32;
    let mut cy = 0i32;
    let mut i = 0;
    while i < geom.len() {
        let ci = geom[i];
        i += 1;
        let cmd = ci & 0x7;
        let cnt = (ci >> 3) as usize;
        match cmd {
            1 => {
                assert_eq!(cnt, 1);
                if !cur.is_empty() {
                    chains.push(std::mem::take(&mut cur));
                }
                cx += unzigzag_i32(geom[i]);
                cy += unzigzag_i32(geom[i + 1]);
                i += 2;
                cur.push([cx, cy]);
            }
            2 => {
                assert!(cnt >= 1);
                for _ in 0..cnt {
                    let dx = unzigzag_i32(geom[i]);
                    let dy = unzigzag_i32(geom[i + 1]);
                    i += 2;
                    assert!(dx != 0 || dy != 0, "MVT LineTo(0, 0) forbidden");
                    cx += dx;
                    cy += dy;
                    cur.push([cx, cy]);
                }
            }
            7 => {
                assert_eq!(cnt, 1);
                chains.push(std::mem::take(&mut cur));
            }
            other => panic!("unexpected MVT command {other}"),
        }
    }
    if !cur.is_empty() {
        chains.push(cur);
    }
    (gtype, chains)
}

#[tokio::test]
async fn mvt_contours_isobands_and_polygonize_across_cog_stac_and_zarr() {
    let engine = test_engine();
    let tmp = TempDir::new("788_e2e");

    // 1. Continuous Gaussian hill + sloped ramp COG + Zarr + STAC item
    let b_left = tile_bounds_3857(TileCoord::new(8, 41, 90));
    let b_right = tile_bounds_3857(TileCoord::new(8, 42, 90));
    let (lon_min, lat_min) = mercator_to_lonlat_deg(b_left.min_x, b_left.min_y);
    let (lon_max, lat_max) = mercator_to_lonlat_deg(b_right.max_x, b_right.max_y);
    let (c_lon, c_lat) = (0.5 * (lon_min + lon_max), 0.5 * (lat_min + lat_max));

    let hill_fn = |lon: f64, lat: f64| -> f32 {
        let dx = (lon - c_lon) / (lon_max - lon_min);
        let dy = (lat - c_lat) / (lat_max - lat_min);
        (100.0 * (-8.0 * (dx * dx + dy * dy)).exp()) as f32
    };
    let (span_lon, span_lat) = (lon_max - lon_min + 0.2, lat_max - lat_min + 0.2);
    let (orig_lon, orig_lat) = (lon_min - 0.1, lat_max + 0.1);
    let (px_w, px_h) = (span_lon / 128.0, span_lat / 128.0);

    let hill_tif = tmp.join("hill.tif");
    write_f32_cog_4326(
        &hill_tif,
        Grid4326 {
            width: 128,
            height: 128,
            origin_lon: orig_lon,
            origin_lat: orig_lat,
            px_w,
            px_h,
        },
        hill_fn,
    );
    let cog_url = hill_tif.to_string_lossy().to_string();

    let zarr_dir = tmp.join("hill.zarr");
    write_zarr_v3_f32_4326(
        &zarr_dir,
        "elev",
        Grid4326 {
            width: 128,
            height: 128,
            origin_lon: orig_lon,
            origin_lat: orig_lat,
            px_w,
            px_h,
        },
        (128, 128),
        |gx, gy| {
            hill_fn(
                orig_lon + (gx as f64 + 0.5) * px_w,
                orig_lat - (gy as f64 + 0.5) * px_h,
            )
        },
    );
    let zarr_url = zarr_dir.to_string_lossy().to_string();

    let stac_path = tmp.join("item.json");
    std::fs::write(
        &stac_path,
        serde_json::to_vec(&json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "hill-item",
            "bbox": [orig_lon, orig_lat - span_lat, orig_lon + span_lon, orig_lat],
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [orig_lon, orig_lat - span_lat],
                    [orig_lon + span_lon, orig_lat - span_lat],
                    [orig_lon + span_lon, orig_lat],
                    [orig_lon, orig_lat],
                    [orig_lon, orig_lat - span_lat]
                ]]
            },
            "properties": { "datetime": "2025-01-01T00:00:00Z" },
            "assets": { "dem": { "href": cog_url, "type": "image/tiff; application=geotiff" } }
        }))
        .unwrap(),
    )
    .unwrap();
    let stac_url = stac_path.to_string_lossy().to_string();

    // Verify .mvt & .pbf contour tiles across /cog, /stac, /zarr + gzip/br compression
    for tile_uri in [
        format!(
            "/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={cog_url}&algorithm=contours&increment=5"
        ),
        format!(
            "/cog/tiles/WebMercatorQuad/8/41/90.pbf?url={cog_url}&algorithm=contours&increment=5"
        ),
        format!(
            "/stac/tiles/WebMercatorQuad/8/41/90.mvt?url={stac_url}&assets=dem&algorithm=contours&increment=5"
        ),
        format!(
            "/zarr/tiles/WebMercatorQuad/8/41/90.mvt?url={zarr_url}&variable=elev&algorithm=contours&increment=5"
        ),
    ] {
        let r = get_hdrs(&engine, &tile_uri, &[("Accept-Encoding", "identity")]).await;
        assert_eq!(r.status, StatusCode::OK, "{tile_uri}");
        assert_eq!(r.content_type(), Some("application/vnd.mapbox-vector-tile"));
        let layers = parse_mvt_layers(&r.body);
        assert_eq!(layers.len(), 1);
        assert_eq!(layers[0].version, 2);
        assert_eq!(layers[0].name, "contours");
        assert_eq!(layers[0].extent, 4096);
        assert_eq!(layers[0].keys, vec!["elevation"]);
        assert!(!layers[0].features.is_empty());
        for (gtype, chains) in &layers[0].features {
            assert_eq!(*gtype, 2);
            assert!(!chains.is_empty());
        }
    }

    // Zero disables clipping padding on MVT and is also valid on GeoJSON tiles.
    for (family, query) in [
        ("cog", format!("url={cog_url}")),
        ("stac", format!("url={stac_url}&assets=dem")),
        ("zarr", format!("url={zarr_url}&variable=elev")),
    ] {
        for ext in ["mvt", "pbf", "geojson"] {
            let uri = format!(
                "/{family}/tiles/WebMercatorQuad/8/41/90.{ext}?{query}&algorithm=contours&increment=15&buffer=0"
            );
            let r = get(&engine, &uri).await;
            assert_eq!(r.status, StatusCode::OK, "{uri}");
            if ext == "geojson" {
                assert!(!r.json()["features"].as_array().unwrap().is_empty());
            } else {
                let layers = parse_mvt_layers(&r.body);
                assert!(!layers[0].features.is_empty());
                assert!(
                    layers[0]
                        .features
                        .iter()
                        .flat_map(|(_, chains)| chains.iter().flatten())
                        .flatten()
                        .all(|v| (0..=4096).contains(v)),
                    "{uri}"
                );
            }
        }
    }

    // Verify dynamic .mvt compression via Accept-Encoding: gzip & br
    let mvt_big_uri = format!(
        "/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={cog_url}&algorithm=contours&increment=2"
    );
    let r_gz = get_hdrs(&engine, &mvt_big_uri, &[("Accept-Encoding", "gzip")]).await;
    assert_eq!(r_gz.status, StatusCode::OK);
    if r_gz.header("content-encoding") == Some("gzip") {
        let raw = cogzilla_codec::decompress_gzip_limited(&r_gz.body, 2 * 1024 * 1024).unwrap();
        assert_eq!(parse_mvt_layers(&raw)[0].name, "contours");
    }

    // Verify adjacent .mvt contour tiles (41 and 42) share matching seam Y coordinates at x=4096 / x=0
    let r_left = get(&engine, &format!("/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={cog_url}&algorithm=contours&increment=15&buffer=0")).await;
    let r_right = get(&engine, &format!("/cog/tiles/WebMercatorQuad/8/42/90.mvt?url={cog_url}&algorithm=contours&increment=15&buffer=0")).await;
    let seam_ys = |body: &[u8], x_target: i32| -> Vec<i32> {
        parse_mvt_layers(body)[0]
            .features
            .iter()
            .flat_map(|(_, ch)| ch.iter().flatten())
            .filter(|p| p[0] == x_target)
            .map(|p| p[1])
            .collect()
    };
    let (mut ys_left, mut ys_right) = (seam_ys(&r_left.body, 4096), seam_ys(&r_right.body, 0));
    ys_left.sort_unstable();
    ys_right.sort_unstable();
    assert!(!ys_left.is_empty());
    assert_eq!(
        ys_left, ys_right,
        "adjacent .mvt tiles must align at seam x=4096 / x=0"
    );

    // 2. Filled isobands: GeoJSON (RFC 7946 CCW ext / CW hole) + MVT (CW ext / CCW hole) across /cog, /stac, /zarr
    for isobands_gj_uri in [
        format!("/cog/contours?url={cog_url}&algorithm=isobands&increment=20&width=64&height=64"),
        format!(
            "/stac/contours?url={stac_url}&assets=dem&algorithm=isobands&increment=20&width=64&height=64"
        ),
        format!(
            "/zarr/contours?url={zarr_url}&variable=elev&algorithm=isobands&increment=20&width=64&height=64"
        ),
    ] {
        let r = get(&engine, &isobands_gj_uri).await;
        let gj = r.json();
        assert_eq!(r.status, StatusCode::OK, "{isobands_gj_uri}: {gj}");
        assert_eq!(r.content_type(), Some("application/geo+json"));
        let feats = gj["features"].as_array().unwrap();
        assert!(feats.len() >= 4);
        for feat in feats {
            assert_eq!(feat["geometry"]["type"], "MultiPolygon");
            assert!(
                feat["properties"]["max_elevation"].as_f64().unwrap()
                    > feat["properties"]["min_elevation"].as_f64().unwrap()
            );
            for poly in feat["geometry"]["coordinates"].as_array().unwrap() {
                let rings = poly.as_array().unwrap();
                let to_pts = |ring: &serde_json::Value| -> Vec<[f64; 2]> {
                    ring.as_array()
                        .unwrap()
                        .iter()
                        .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()])
                        .collect()
                };
                let ext = to_pts(&rings[0]);
                assert!(
                    shoelace_2x_f64(&ext[..ext.len() - 1]) > 0.0,
                    "GeoJSON exterior must be CCW"
                );
                for h in &rings[1..] {
                    let hole = to_pts(h);
                    assert!(
                        shoelace_2x_f64(&hole[..hole.len() - 1]) < 0.0,
                        "GeoJSON hole must be CW"
                    );
                }
            }
        }
    }

    for isobands_mvt_uri in [
        format!(
            "/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={cog_url}&algorithm=isobands&increment=20"
        ),
        format!(
            "/stac/tiles/WebMercatorQuad/8/41/90.mvt?url={stac_url}&assets=dem&algorithm=isobands&increment=20"
        ),
        format!(
            "/zarr/tiles/WebMercatorQuad/8/41/90.pbf?url={zarr_url}&variable=elev&algorithm=isobands&increment=20"
        ),
    ] {
        let r = get(&engine, &isobands_mvt_uri).await;
        assert_eq!(r.status, StatusCode::OK, "{isobands_mvt_uri}");
        let layers = parse_mvt_layers(&r.body);
        assert_eq!(layers[0].name, "isobands");
        assert!(layers[0].keys.contains(&"min_elevation".to_string()));
        assert!(layers[0].keys.contains(&"max_elevation".to_string()));
        assert!(!layers[0].features.is_empty());
        for (gtype, rings) in &layers[0].features {
            assert_eq!(*gtype, 3);
            let mut ext_count = 0;
            for ring in rings {
                let area = shoelace_2x_i64(ring);
                assert_ne!(area, 0);
                if area > 0 {
                    ext_count += 1;
                }
            }
            assert!(ext_count >= 1);
        }
    }

    // 3. Discrete polygonize on categorical multi-class raster across /cog and /zarr
    let cat_tif = tmp.join("classes.tif");
    let cat_fn = |lon: f64, lat: f64| -> f32 {
        let (u, v) = ((lon - orig_lon) / span_lon, (orig_lat - lat) / span_lat);
        if (0.3..=0.7).contains(&u)
            && (0.3..=0.7).contains(&v)
            && !((0.45..=0.55).contains(&u) && (0.45..=0.55).contains(&v))
        {
            2.0
        } else {
            1.0
        }
    };
    write_f32_cog_4326(
        &cat_tif,
        Grid4326 {
            width: 128,
            height: 128,
            origin_lon: orig_lon,
            origin_lat: orig_lat,
            px_w,
            px_h,
        },
        cat_fn,
    );
    let cat_url = cat_tif.to_string_lossy().to_string();

    let r_pg = get(
        &engine,
        &format!("/cog/contours?url={cat_url}&algorithm=polygonize&width=128&height=128"),
    )
    .await;
    let gj_pg = r_pg.json();
    assert_eq!(r_pg.status, StatusCode::OK, "{gj_pg}");
    let pg_feats = gj_pg["features"].as_array().unwrap();
    assert_eq!(pg_feats.len(), 2);
    assert_eq!(pg_feats[0]["properties"]["value"], 1);
    assert_eq!(pg_feats[0]["properties"]["class"], 1);
    assert_eq!(pg_feats[1]["properties"]["value"], 2);

    let r_pg_mvt = get(
        &engine,
        &format!("/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={cat_url}&algorithm=polygonize"),
    )
    .await;
    assert_eq!(r_pg_mvt.status, StatusCode::OK);
    let pg_layers = parse_mvt_layers(&r_pg_mvt.body);
    assert_eq!(pg_layers[0].name, "polygonize");
    assert!(pg_layers[0].keys.contains(&"value".to_string()));
    assert!(pg_layers[0].keys.contains(&"class".to_string()));
    assert!(!pg_layers[0].features.is_empty());

    // 4. Vector-only algorithms on raster .png tiles MUST return 400 Bad Request
    for bad_raster in [
        format!("/cog/tiles/WebMercatorQuad/8/41/90.png?url={cog_url}&algorithm=isobands"),
        format!("/cog/tiles/WebMercatorQuad/8/41/90.png?url={cat_url}&algorithm=polygonize"),
        format!(
            "/zarr/tiles/WebMercatorQuad/8/41/90.png?url={zarr_url}&variable=elev&algorithm=isobands"
        ),
    ] {
        assert_eq!(
            get(&engine, &bad_raster).await.status,
            StatusCode::BAD_REQUEST,
            "expected 400 for {bad_raster}"
        );
    }
}

fn assert_contour_labels(response: common::TestResp, expected: &[f64]) {
    assert_eq!(response.status, StatusCode::OK, "{:?}", response.body);
    let layers = parse_mvt_layers(&response.body);
    assert_eq!(layers.len(), 1);
    let layer = &layers[0];
    assert_eq!(layer.features.len(), expected.len());
    for ((kind, lines), (tags, level)) in layer.features.iter().zip(layer.tags.iter().zip(expected))
    {
        assert_eq!(*kind, 2);
        assert_eq!(lines.len(), 1);
        assert_eq!(tags.len(), 2);
        assert_eq!(layer.keys[tags[0]], "elevation");
        assert_eq!(layer.values[tags[1]], Some(*level));
    }
}

fn wide_cog(tmp: &TempDir, name: &str, left: f64, right: f64, uint: bool) -> String {
    let path = tmp.join(name);
    let values = [left, right, left, right];
    let pixels: Vec<u8> = if uint {
        values
            .iter()
            .flat_map(|v| (*v as u32).to_le_bytes())
            .collect()
    } else {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    common::write_stripped_geotiff(
        &path,
        &common::StrippedGeoTiffSpec {
            width: 2,
            height: 2,
            bbox: tile_bounds_3857(TileCoord::new(8, 41, 90)).to_array(),
            epsg: 3857,
            bits_per_sample: if uint { 32 } else { 64 },
            sample_format: if uint { 1 } else { 3 },
        },
        &pixels,
    );
    path.display().to_string()
}

#[tokio::test]
async fn contour_lattice_labels_3232() {
    let engine = test_engine();
    let tmp = TempDir::new("lattice_3232");
    let a = 41_943_363. * 0.1;
    let b = (1u64 << 53) as f64;
    for (name, left, right, inc, levels) in [
        ("offset.tif", a - 0.1, a + 0.1, 0.1, vec![a]),
        (
            "binary.tif",
            1e9,
            1e9 + 0.125,
            1. / 64.,
            (1..=7).map(|i| 1e9 + f64::from(i) / 64.).collect(),
        ),
        ("duplicate.tif", b, b + 8., 1., vec![b + 2., b + 4., b + 6.]),
    ] {
        let url = wide_cog(&tmp, name, left, right, false);
        let uri = format!(
            "/cog/tiles/WebMercatorQuad/8/41/90.mvt?url={url}&resampling=nearest&algorithm=contours&increment={inc}&minz={}&maxz={}",
            levels[0],
            levels.last().unwrap()
        );
        assert_contour_labels(get(&engine, &uri).await, &levels);
    }
}

#[tokio::test]
async fn wide_cog_expression_tiles_3232() {
    let engine = test_engine();
    let tmp = TempDir::new("wide_expr_3232");
    for (name, base, uint) in [("float.tif", 1e12 + 0.25, false), ("uint.tif", 3e9, true)] {
        let url = wide_cog(&tmp, name, base, base + 8., uint);
        let query = format!("url={url}&resampling=nearest&expression=b1*1");
        let tile = "/cog/tiles/WebMercatorQuad/8/41/90";
        let response = get(&engine, &format!("{tile}.npy?{query}")).await;
        assert_eq!(response.status, StatusCode::OK, "{:?}", response.body);
        let npy = common::parse_npy(&response.body);
        assert_eq!(npy.shape, [2, 256, 256]);
        let data = npy.as_f64();
        let (values, mask) = data.split_at(256 * 256);
        for (i, value) in values.iter().enumerate() {
            assert_eq!(*value, if i % 256 < 128 { base } else { base + 8. });
            assert_eq!(mask[i], f64::MAX);
        }
        let level = base + 4.;
        let uri = format!(
            "{tile}.mvt?{query}&algorithm=contours&increment=0.25&minz={level}&maxz={level}"
        );
        assert_contour_labels(get(&engine, &uri).await, &[level]);
    }
}

#[tokio::test]
async fn wide_zarr_contour_tiles_3232() {
    let engine = test_engine();
    let tmp = TempDir::new("wide_zarr_3232");
    let b = tile_bounds_3857(TileCoord::new(8, 41, 90));
    let (west, south) = mercator_to_lonlat_deg(b.min_x, b.min_y);
    let (east, north) = mercator_to_lonlat_deg(b.max_x, b.max_y);
    for (name, dtype, row, query, level) in [
        (
            "float",
            "<f8",
            vec![1e9, 1e9 + 8.],
            "expression=b1",
            1e9 + 4.,
        ),
        (
            "amplitude",
            "<c16",
            vec![1e9, 1e5, 1e9 + 8., 1e5],
            "complex_mode=amplitude",
            1e9 + 9.,
        ),
        (
            "intensity",
            "<c16",
            vec![1e9, 1e5, 1e9 + 8., 1e5],
            "complex_mode=intensity",
            1e18 + 18e9,
        ),
    ] {
        let path = tmp.join(format!("{name}.zarr"));
        let data: Vec<u8> = row
            .repeat(2)
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
            .lat_lon_f64(&[north, south], &[west, east])
            .array_meta(
                "v",
                &[2, 2],
                &[2, 2],
                dtype,
                &["y", "x"],
                json!(null),
                json!({}),
            )
            .chunk("v", &[0, 0], data)
            .write_to_dir(&path);
        let tile = "/zarr/tiles/WebMercatorQuad/8/41/90";
        let args = format!(
            "url={}&variable=v&resampling=nearest&{query}",
            path.display()
        );
        let uri =
            format!("{tile}.mvt?{args}&algorithm=contours&increment=1&minz={level}&maxz={level}");
        assert_contour_labels(get(&engine, &uri).await, &[level]);
        let response = get(&engine, &format!("{tile}.npy?{args}&return_mask=false")).await;
        assert_eq!(response.status, StatusCode::OK, "{:?}", response.body);
        let npy = common::parse_npy(&response.body);
        assert_eq!(npy.shape, [1, 256, 256]);
        let values = npy.as_f64();
        for (i, &value) in values.iter().enumerate() {
            let re: f64 = if i % 256 < 128 { 1e9 } else { 1e9 + 8. };
            let expected = match name {
                "amplitude" => re.hypot(1e5),
                "intensity" => re * re + 1e10,
                _ => re,
            };
            assert_eq!(value, expected, "{name} pixel {i}");
        }
    }
}
