//! Integration tests for format-polymorphic Zarr & mixed COG+Zarr STAC assets (#715).

use crate::common;
use std::fs;
use std::path::Path;

use common::{
    TempDir, decode_npy_f32, get, get_json, get_ok_json, post_json, test_engine,
    ZarrV3ArraySpec, write_stripped_f32_geotiff, write_zarr_v3_array_raw, write_zarr_v3_coord_f64,
    write_zarr_v3_group,
};

use hyper::StatusCode;
use serde_json::json;

fn write_v3_array_f32(dir: &Path, name: &str, shape: &[usize], dim_names: &[&str], values: &[f32], fill: &str) {
    assert_eq!(values.len(), shape.iter().product::<usize>());
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_zarr_v3_array_raw(dir, &ZarrV3ArraySpec { name, shape, dtype: "float32", dims: dim_names, fill: json!(fill), extra_attrs: None }, &raw);
}

/// Write a tiny root+group Zarr v3 store covering EPSG:4326 `[10.0..12.0, 20.0..22.0]`.
fn build_2d_zarr_v3(root: &Path, vars: &[(&str, f32)], subgroup: Option<&str>) {
    write_zarr_v3_group(root, json!({}));
    let target_dir = match subgroup {
        Some(g) => {
            let sub = root.join(g);
            write_zarr_v3_group(&sub, json!({}));
            sub
        }
        None => root.to_path_buf(),
    };
    let lons: Vec<f64> = (0..8).map(|c| 10.125 + (c as f64) * 0.25).collect();
    let lats: Vec<f64> = (0..8).map(|r| 21.875 - (r as f64) * 0.25).collect();
    write_zarr_v3_coord_f64(&target_dir, "lon", "lon", &lons, None);
    write_zarr_v3_coord_f64(&target_dir, "lat", "lat", &lats, None);
    for &(var_name, base_offset) in vars {
        let px: Vec<f32> = (0..8).flat_map(|r| (0..8).map(move |c| base_offset + (r as f32) * 10.0 + (c as f32) + 1.0)).collect();
        write_v3_array_f32(&target_dir, var_name, &[8, 8], &["lat", "lon"], &px, "NaN");
    }
}

/// Write a tiny 4-D Zarr v3 store `[time=2, level=2, lat=8, lon=8]` covering `[10..12, 20..22]`.
fn build_4d_zarr_v3(root: &Path) {
    write_zarr_v3_group(root, json!({}));
    let lons: Vec<f64> = (0..8).map(|c| 10.125 + (c as f64) * 0.25).collect();
    let lats: Vec<f64> = (0..8).map(|r| 21.875 - (r as f64) * 0.25).collect();
    write_zarr_v3_coord_f64(root, "lon", "lon", &lons, None);
    write_zarr_v3_coord_f64(root, "lat", "lat", &lats, None);
    write_zarr_v3_coord_f64(root, "time", "time", &[0.0, 1.0], None);
    write_zarr_v3_coord_f64(root, "level", "level", &[500.0, 850.0], None);
    let mut px = Vec::with_capacity(2 * 2 * 64);
    for t in 0..2 {
        for l in 0..2 {
            for r in 0..8 {
                for c in 0..8 {
                    px.push((t as f32) * 1000.0 + (l as f32) * 100.0 + (r as f32) * 10.0 + (c as f32) + 1.0);
                }
            }
        }
    }
    write_v3_array_f32(root, "temp", &[2, 2, 8, 8], &["time", "level", "lat", "lon"], &px, "NaN");
}

#[tokio::test]
async fn stac_zarr_single_and_multivar_routes_and_metadata() {
    let dir = TempDir::new("stac_zarr_single_mv");
    let zarr_dir = dir.join("single.zarr");
    build_2d_zarr_v3(&zarr_dir, &[("temp", 0.0)], None);

    let item_path = dir.join("item.json");
    let item = json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "zarr-only-item",
        "bbox": [10.0, 20.0, 12.0, 22.0],
        "geometry": { "type": "Polygon", "coordinates": [[[10.0, 20.0], [12.0, 20.0], [12.0, 22.0], [10.0, 22.0], [10.0, 20.0]]] },
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": { "temp_zarr": { "href": zarr_dir.to_string_lossy(), "type": "application/vnd+zarr" } }
    });
    fs::write(&item_path, serde_json::to_vec(&item).unwrap()).unwrap();
    let item_url = item_path.to_string_lossy();
    let engine = test_engine();

    // 1. /stac/assets & /stac/bounds
    assert_eq!(get_ok_json(&engine, &format!("/stac/assets?url={item_url}")).await, json!(["temp_zarr"]));
    assert_eq!(get_ok_json(&engine, &format!("/stac/bounds?url={item_url}")).await["bounds"], json!([10.0, 20.0, 12.0, 22.0]));

    // 3. /stac/info & /stac/info.geojson
    let info = get_ok_json(&engine, &format!("/stac/info?url={item_url}&assets=temp_zarr")).await;
    assert_eq!((&info["temp_zarr"]["driver"], &info["temp_zarr"]["variable"], &info["temp_zarr"]["width"], &info["temp_zarr"]["height"], &info["temp_zarr"]["dtype"]),
        (&json!("Zarr"), &json!("temp"), &json!(8), &json!(8), &json!("float32")));

    let gj = get_ok_json(&engine, &format!("/stac/info.geojson?url={item_url}&assets=temp_zarr")).await;
    assert_eq!((&gj["type"], &gj["properties"]["temp_zarr"]["driver"]), (&json!("Feature"), &json!("Zarr")));

    // 4. /stac/asset_statistics, GET /stac/statistics, POST /stac/statistics
    let astats = get_ok_json(&engine, &format!("/stac/asset_statistics?url={item_url}&assets=temp_zarr")).await;
    assert_eq!(astats["temp_zarr"]["b1"]["min"], 1.0);
    assert_eq!(astats["temp_zarr"]["b1"]["max"], 78.0);
    assert_eq!(astats["temp_zarr"]["b1"]["count"], 64.0);

    let gstats = get_ok_json(&engine, &format!("/stac/statistics?url={item_url}&assets=temp_zarr")).await;
    assert_eq!((&gstats["b1"]["min"], &gstats["b1"]["max"]), (&json!(1.0), &json!(78.0)));

    let poly = json!({
        "type": "Feature", "properties": {},
        "geometry": { "type": "Polygon", "coordinates": [[[10.25, 20.25], [11.75, 20.25], [11.75, 21.75], [10.25, 21.75], [10.25, 20.25]]] }
    });
    let (st, pstats) = post_json(&engine, &format!("/stac/statistics?url={item_url}&assets=temp_zarr"), &poly).await;
    assert_eq!(st, StatusCode::OK, "post stats: {pstats}");
    assert!(pstats["properties"]["statistics"]["b1"]["count"].as_f64().unwrap() > 0.0);

    // 5. /stac/point/{lon},{lat}: row 0 is lat=21.875, col 1 is lon=10.375 -> value = 2.0
    assert_eq!(get_ok_json(&engine, &format!("/stac/point/10.375,21.875?url={item_url}&assets=temp_zarr")).await["values"], json!([2.0]));

    // 6. /stac/tilejson.json, WMTSCapabilities.xml, tiles, preview, bbox (.png + .npy)
    assert_eq!(get_ok_json(&engine, &format!("/stac/tilejson.json?url={item_url}&assets=temp_zarr")).await["tilejson"], "3.0.0");

    let wmts = get(&engine, &format!("/stac/WMTSCapabilities.xml?url={item_url}&assets=temp_zarr")).await;
    assert_eq!(wmts.status, StatusCode::OK);
    assert!(std::str::from_utf8(&wmts.body).unwrap().contains("TileMatrixSetLink"));

    for png_uri in [
        format!("/stac/tiles/WebMercatorQuad/5/16/14.png?url={item_url}&assets=temp_zarr&rescale=0,80"),
        format!("/stac/preview.png?url={item_url}&assets=temp_zarr&rescale=0,80"),
    ] {
        let r = get(&engine, &png_uri).await;
        assert_eq!(r.status, StatusCode::OK);
        assert!(r.body.starts_with(b"\x89PNG"));
    }

    let r_npy = get(&engine, &format!("/stac/bbox/10.0,20.0,12.0,22.0/8x8.npy?url={item_url}&assets=temp_zarr&return_mask=false")).await;
    assert_eq!(r_npy.status, StatusCode::OK);
    let vals = decode_npy_f32(&r_npy.body);
    assert_eq!(vals.len(), 64);
    assert!((vals[0] - 1.0).abs() < 1e-4 && (vals[63] - 78.0).abs() < 1e-4);
}

#[tokio::test]
async fn stac_zarr_disambiguation_cube_variables_and_4d_pinning() {
    let dir = TempDir::new("stac_zarr_disambig");
    let mv_dir = dir.join("multi.zarr");
    build_2d_zarr_v3(&mv_dir, &[("temp", 0.0), ("precip", 500.0)], Some("meteo"));
    let z4_dir = dir.join("cube4d.zarr");
    build_4d_zarr_v3(&z4_dir);

    let ambig_path = dir.join("ambig.json");
    fs::write(&ambig_path, serde_json::to_vec(&json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "ambig-zarr",
        "bbox": [10.0, 20.0, 12.0, 22.0], "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": { "cube": { "href": mv_dir.to_string_lossy(), "type": "application/vnd+zarr", "xarray:open_kwargs": { "group": "meteo" } } }
    })).unwrap()).unwrap();
    let ambig_url = ambig_path.to_string_lossy();
    let engine = test_engine();

    let (st, err) = get_json(&engine, &format!("/stac/info?url={ambig_url}&assets=cube")).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "expected 400 on ambiguous vars: {err}");
    let detail = err["detail"].as_str().unwrap_or("");
    assert!(detail.contains("temp") && detail.contains("precip"), "detail missing candidates: {detail}");

    assert_eq!(get_ok_json(&engine, &format!("/stac/point/10.125,21.875?url={ambig_url}&assets=cube|variable=precip")).await["values"], json!([501.0]));
    assert_eq!(get_ok_json(&engine, &format!("/stac/point/10.125,21.875?url={ambig_url}&assets=cube&variable=temp")).await["values"], json!([1.0]));

    let stac_4d_path = dir.join("item4d.json");
    fs::write(&stac_4d_path, serde_json::to_vec(&json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "item-4d",
        "bbox": [10.0, 20.0, 12.0, 22.0], "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "mv_hinted": {
                "href": mv_dir.to_string_lossy(), "type": "application/vnd+zarr",
                "xarray:open_kwargs": { "group": "meteo" }, "cube:variables": { "precip": { "type": "data" } }
            },
            "atmos": { "href": z4_dir.to_string_lossy(), "type": "application/vnd+zarr" }
        }
    })).unwrap()).unwrap();
    let url4d = stac_4d_path.to_string_lossy();

    assert_eq!(get_ok_json(&engine, &format!("/stac/point/10.125,21.875?url={url4d}&assets=mv_hinted")).await["values"], json!([501.0]));
    assert_eq!(get_ok_json(&engine, &format!("/stac/info?url={url4d}&assets=atmos")).await["atmos"]["non_spatial_dimensions"].as_array().unwrap().len(), 2);

    let (st, err4d) = get_json(&engine, &format!("/stac/point/10.125,21.875?url={url4d}&assets=atmos")).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "expected 400 on unpinned 4-D slice: {err4d}");
    let d4 = err4d["detail"].as_str().unwrap_or("");
    assert!(d4.contains("time") && d4.contains("level"), "expected dim names in error: {d4}");

    assert_eq!(get_ok_json(&engine, &format!("/stac/point/10.125,21.875?url={url4d}&assets=atmos|variable=temp|sel=time=1,level=850")).await["values"], json!([1101.0]));
    assert_eq!(get_ok_json(&engine, &format!("/stac/point/10.125,21.875?url={url4d}&assets=atmos&sel=time=0&sel=level=850")).await["values"], json!([101.0]));
}

#[tokio::test]
async fn stac_mixed_cog_and_zarr_compositing_and_band_math() {
    let dir = TempDir::new("stac_zarr_mixed");
    let bbox = [10.0, 20.0, 12.0, 22.0];

    let tif_path = dir.join("red.tif");
    write_stripped_f32_geotiff(&tif_path, 8, 8, bbox, 4326, &vec![10.0; 64]);

    let zarr_dir = dir.join("nir.zarr");
    write_zarr_v3_group(&zarr_dir, json!({}));
    let lons: Vec<f64> = (0..8).map(|c| 10.125 + (c as f64) * 0.25).collect();
    let lats: Vec<f64> = (0..8).map(|r| 21.875 - (r as f64) * 0.25).collect();
    write_zarr_v3_coord_f64(&zarr_dir, "lon", "lon", &lons, None);
    write_zarr_v3_coord_f64(&zarr_dir, "lat", "lat", &lats, None);
    write_v3_array_f32(&zarr_dir, "nir", &[8, 8], &["lat", "lon"], &vec![30.0; 64], "NaN");

    let item_path = dir.join("mixed.json");
    fs::write(&item_path, serde_json::to_vec(&json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "mixed-cog-zarr", "bbox": bbox,
        "geometry": { "type": "Polygon", "coordinates": [[[10.0, 20.0], [12.0, 20.0], [12.0, 22.0], [10.0, 22.0], [10.0, 20.0]]] },
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "red_cog": { "href": tif_path.to_string_lossy(), "type": "image/tiff; application=geotiff" },
            "nir_zarr": { "href": zarr_dir.to_string_lossy(), "type": "application/vnd+zarr" }
        }
    })).unwrap()).unwrap();
    let url = item_path.to_string_lossy();
    let engine = test_engine();

    // 1. Mixed NDVI expression via /stac/bbox/.../.npy -> (30 - 10) / (30 + 10) = 0.5 everywhere!
    let r_npy = get(&engine, &format!("/stac/bbox/10.0,20.0,12.0,22.0/8x8.npy?url={url}&assets=red_cog&assets=nir_zarr&expression=(nir_zarr-red_cog)/(nir_zarr%2Bred_cog)&return_mask=false")).await;
    assert_eq!(r_npy.status, StatusCode::OK, "mixed bbox.npy failed: {}", String::from_utf8_lossy(&r_npy.body));
    let vals = decode_npy_f32(&r_npy.body);
    assert_eq!(vals.len(), 64);
    assert!(vals.iter().all(|&v| (v - 0.5).abs() < 1e-4));

    // 2. Mixed /stac/bbox PNG, /stac/tiles PNG, & hillshade terrain over Zarr asset
    for png_uri in [
        format!("/stac/bbox/10.0,20.0,12.0,22.0/16x16.png?url={url}&assets=nir_zarr&assets=red_cog&expression=nir_zarr-red_cog&rescale=0,30"),
        format!("/stac/tiles/WebMercatorQuad/5/16/14.png?url={url}&assets=nir_zarr&assets=red_cog&expression=nir_zarr-red_cog&rescale=0,30"),
        format!("/stac/bbox/10.0,20.0,12.0,22.0/16x16.png?url={url}&assets=nir_zarr&algorithm=hillshade"),
    ] {
        let r = get(&engine, &png_uri).await;
        assert_eq!(r.status, StatusCode::OK);
        assert!(r.body.starts_with(b"\x89PNG"));
    }

    // 3. Mixed /stac/point & statistics
    assert_eq!(get_ok_json(&engine, &format!("/stac/point/11.0,21.0?url={url}&assets=red_cog&assets=nir_zarr")).await["values"], json!([10.0, 30.0]));
    assert_eq!(get_ok_json(&engine, &format!("/stac/point/11.0,21.0?url={url}&assets=red_cog&assets=nir_zarr&expression=nir_zarr%2Bred_cog")).await["values"], json!([40.0]));

    let astats = get_ok_json(&engine, &format!("/stac/asset_statistics?url={url}&assets=red_cog&assets=nir_zarr")).await;
    assert_eq!((&astats["red_cog"]["b1"]["mean"], &astats["nir_zarr"]["b1"]["mean"]), (&json!(10.0), &json!(30.0)));
    assert_eq!(get_ok_json(&engine, &format!("/stac/statistics?url={url}&assets=red_cog&assets=nir_zarr&expression=nir_zarr-red_cog")).await["b1"]["mean"], 20.0);

    let poly = json!({
        "type": "Feature", "properties": {},
        "geometry": { "type": "Polygon", "coordinates": [[[10.25, 20.25], [11.75, 20.25], [11.75, 21.75], [10.25, 21.75], [10.25, 20.25]]] }
    });
    let (st, pval) = post_json(&engine, &format!("/stac/statistics?url={url}&assets=red_cog&assets=nir_zarr&expression=nir_zarr-red_cog"), &poly).await;
    assert_eq!(st, StatusCode::OK, "mixed POST stats: {pval}");
    assert!((pval["properties"]["statistics"]["b1"]["mean"].as_f64().unwrap() - 20.0).abs() < 1e-3);
}

#[tokio::test]
async fn stac_curvilinear_and_rectilinear_zarr_assets_end_to_end() {
    let tmp = TempDir::new("curvilinear_stac");
    let zdir = tmp.join("swath.zarr");
    write_zarr_v3_group(&zdir, json!({ "Conventions": "CF-1.8" }));

    let (w, h) = (20usize, 16usize);
    let (st_a, ct_a) = 22.0f64.to_radians().sin_cos();
    let (mut lon2d, mut lat2d, mut chla) = (Vec::with_capacity(w * h), Vec::with_capacity(w * h), Vec::with_capacity(w * h));
    for r in 0..h {
        for c in 0..w {
            let (lx, ly) = (c as f64 * 0.12, r as f64 * 0.10);
            lon2d.push(-122.0 + lx * ct_a - ly * st_a);
            lat2d.push(36.0 + lx * st_a + ly * ct_a);
            chla.push((c * 5 + r * 3) as f32);
        }
    }

    let lon_raw: Vec<u8> = lon2d.iter().flat_map(|v| v.to_le_bytes()).collect();
    let lat_raw: Vec<u8> = lat2d.iter().flat_map(|v| v.to_le_bytes()).collect();
    let chla_raw: Vec<u8> = chla.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_zarr_v3_array_raw(&zdir, &ZarrV3ArraySpec { name: "nav_lon", shape: &[h, w], dtype: "float64", dims: &["y", "x"], fill: json!("NaN"), extra_attrs: Some(json!({ "standard_name": "longitude" })) }, &lon_raw);
    write_zarr_v3_array_raw(&zdir, &ZarrV3ArraySpec { name: "nav_lat", shape: &[h, w], dtype: "float64", dims: &["y", "x"], fill: json!("NaN"), extra_attrs: Some(json!({ "standard_name": "latitude" })) }, &lat_raw);
    write_zarr_v3_array_raw(&zdir, &ZarrV3ArraySpec { name: "chla", shape: &[h, w], dtype: "float32", dims: &["y", "x"], fill: json!("NaN"), extra_attrs: Some(json!({ "coordinates": "nav_lat nav_lon" })) }, &chla_raw);

    let item_path = tmp.join("item.json");
    fs::write(&item_path, serde_json::to_vec(&json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "curvilinear-swath",
        "geometry": { "type": "Polygon", "coordinates": [[[-123.0, 35.5], [-119.0, 35.5], [-119.0, 39.0], [-123.0, 39.0], [-123.0, 35.5]]] },
        "bbox": [-123.0, 35.5, -119.0, 39.0], "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": { "chla": { "href": zdir.to_string_lossy(), "type": "application/vnd+zarr", "roles": ["data"], "zarr:variable": "chla" } }
    })).unwrap()).unwrap();
    let url = item_path.to_string_lossy().to_string();
    let engine = test_engine();

    assert_eq!(get_ok_json(&engine, &format!("/stac/info?url={url}&assets=chla")).await["chla"]["driver"], "Zarr");

    let r_png = get(&engine, &format!("/stac/preview/24x24.png?url={url}&assets=chla&rescale=0,140")).await;
    assert_eq!(r_png.status, StatusCode::OK);
    assert!(r_png.body.starts_with(b"\x89PNG"));

    let r_tif = get(&engine, &format!("/stac/preview/24x24.tif?url={url}&assets=chla")).await;
    assert_eq!(r_tif.status, StatusCode::OK);
    assert!(r_tif.body.starts_with(b"II*\0") || r_tif.body.starts_with(b"MM\0*"));

    let (qlon, qlat) = (lon2d[7 * w + 10], lat2d[7 * w + 10]);
    let pt = get_ok_json(&engine, &format!("/stac/point/{qlon},{qlat}?url={url}&assets=chla")).await;
    assert!((pt["values"][0].as_f64().unwrap() - 71.0).abs() < 1e-3);

    let r_tile = get(&engine, &format!("/stac/tiles/WebMercatorQuad/7/21/49.png?url={url}&assets=chla&rescale=0,140")).await;
    assert_eq!(r_tile.status, StatusCode::OK);
    assert!(r_tile.body.starts_with(b"\x89PNG"));

    let poly = json!({
        "type": "Feature", "properties": {},
        "geometry": { "type": "Polygon", "coordinates": [[
            [lon2d[4 * w + 4], lat2d[4 * w + 4]], [lon2d[4 * w + 14], lat2d[4 * w + 14]],
            [lon2d[12 * w + 14], lat2d[12 * w + 14]], [lon2d[12 * w + 4], lat2d[12 * w + 4]],
            [lon2d[4 * w + 4], lat2d[4 * w + 4]]
        ]] }
    });
    let (st, sval) = post_json(&engine, &format!("/stac/statistics?url={url}&assets=chla"), &poly).await;
    assert_eq!(st, StatusCode::OK, "stac stats: {sval}");
    assert!(sval["properties"]["statistics"]["b1"]["count"].as_f64().unwrap() > 1.0);
}
