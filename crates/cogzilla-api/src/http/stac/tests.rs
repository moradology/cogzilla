use super::stac_allowed_methods;
use crate::engine::TileEngine;
use crate::http::test_support::{TempTestFile, send_req};
use cogzilla_tiler::SampleType;
use hyper::{Method, StatusCode};
use serde_json::json;
use std::sync::Arc;

#[test]
fn stac_allowed_methods_get_post_head_routes() {
    assert_eq!(
        stac_allowed_methods(&["statistics"]),
        Some("GET, POST, HEAD")
    );
}

#[test]
fn stac_allowed_methods_post_only_routes() {
    for route in [
        &["feature"][..],
        &["feature.png"][..],
        &["feature", "256x256.png"][..],
        &["points"][..],
        &["profile"][..],
    ] {
        assert_eq!(stac_allowed_methods(route), Some("POST"), "route={route:?}");
    }
}

#[test]
fn stac_allowed_methods_get_head_routes() {
    for route in [
        &["info"][..],
        &["info.geojson"][..],
        &["bounds"][..],
        &["assets"][..],
        &["asset_statistics"][..],
        &["tiles"][..],
        &["tiles", "WebMercatorQuad"][..],
        &["tiles", "WebMercatorQuad", "1", "2", "3"][..],
        &["contours"][..],
        &["point", "1.0,2.0"][..],
        &["preview"][..],
        &["preview", "256x256.png"][..],
        &["bbox", "0,0,1,1"][..],
        &["bbox", "0,0,1,1", "256x256.png"][..],
        &["map"][..],
        &["viewer"][..],
        &["renders"][..],
        &["renders", "rgb"][..],
        &["tilejson.json"][..],
        &["WebMercatorQuad", "tilejson.json"][..],
        &["map.html"][..],
        &["WebMercatorQuad", "map.html"][..],
        &["WMTSCapabilities.xml"][..],
        &["WebMercatorQuad", "WMTSCapabilities.xml"][..],
    ] {
        assert_eq!(
            stac_allowed_methods(route),
            Some("GET, HEAD"),
            "route={route:?}"
        );
    }
}

#[test]
fn stac_allowed_methods_unknown_routes() {
    for route in [
        &[][..],
        &["unknown"][..],
        &["statistics", "extra"][..],
        &["feature", "256x256.png", "extra"][..],
        &["featurex"][..],
        &["points", "extra"][..],
        &["profile", "extra"][..],
        &["point"][..],
        &["point", "1,2", "extra"][..],
        &["renders", "rgb", "extra"][..],
        &["a", "b", "tilejson.json"][..],
    ] {
        assert_eq!(stac_allowed_methods(route), None, "route={route:?}");
    }
}

const UTM: [f64; 4] = [680000., 5500000., 712000., 5508000.];

async fn feature_tiff(
    epsg: u16,
    bounds: [f64; 4],
    ring: &[[f64; 2]],
    query: &str,
) -> (hyper::HeaderMap, bytes::Bytes) {
    let values: Vec<_> = (0..256).map(|i| f64::from(1 + i % 255)).collect();
    let tif = TempTestFile::write_geotiff(
        "feature",
        epsg,
        bounds,
        1,
        SampleType::Uint8,
        &values,
        32,
        8,
    );
    let item = TempTestFile::write_json(
        "feature",
        &json!({
            "type":"Feature", "id":"grid", "stac_version":"1.0.0",
            "geometry":null, "properties":{},
            "assets":{"data":{"href":tif.url(),"type":"image/tiff; application=geotiff"}}
        }),
    );
    let polygon = json!({"type":"Polygon","coordinates":[ring]}).to_string();
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let uri = format!(
        "/stac/feature.tif?url={}&assets=data&resampling=nearest&{query}",
        item.url()
    );
    let (status, headers, bytes) = send_req(&engine, Method::POST, &uri, &[], polygon).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    (headers, bytes)
}

async fn assert_native_grid(epsg: u16, bounds: [f64; 4], query: &str) {
    let [w, s, e, n] = bounds;
    let ring = [[w, s], [e, s], [e, n], [w, n], [w, s]];
    let (headers, bytes) = feature_tiff(epsg, bounds, &ring, query).await;
    let index = cogzilla_tiff::parse_cog(&bytes).unwrap();
    let image = index.full_res();
    assert_eq!(
        index
            .geo_keys
            .projected_cs_type
            .or(index.geo_keys.geographic_type),
        Some(epsg)
    );
    assert_eq!(headers["content-bbox"], format!("{w},{s},{e},{n}"));
    assert_eq!((image.width, image.height), (32, 8));
    assert_eq!(image.pixel_to_crs.forward(0., 0.), (w, n));
    assert_eq!(image.pixel_to_crs.forward(32., 8.), (e, s));
    assert_eq!(image.sample_type, SampleType::Uint8);
    assert_eq!(image.samples_per_pixel, 1);
    let start = image.tile_offsets[0] as usize;
    assert_eq!(
        &bytes[start..start + 256],
        (1..=255u8).chain([1]).collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn feature_preserves_utm_grid_and_pixels() {
    assert_native_grid(
        32631,
        UTM,
        "coord_crs=EPSG:32631&dst_crs=EPSG:32631&return_mask=false",
    )
    .await;
}

#[tokio::test]
async fn feature_defaults_to_wgs84() {
    assert_native_grid(4326, [2., 48., 6., 49.], "return_mask=false").await;
}

#[tokio::test]
async fn feature_projects_vertices_and_mask_into_destination_grid() {
    use cogzilla_tiler::CrsModel;

    let [w, s, e, n] = UTM;
    let ring = [[w, s], [e, s], [w, n], [w, s]];
    let src = CrsModel::from_epsg(32631).unwrap();
    // The neighboring UTM zone rotates the grid, exposing projection of an envelope.
    for code in [32632, 3857, 4326] {
        let query =
            format!("coord_crs=EPSG:32631&dst_crs=EPSG:{code}&width=32&height=8&return_mask=true");
        let (_, bytes) = feature_tiff(32631, UTM, &ring, &query).await;
        let index = cogzilla_tiff::parse_cog(&bytes).unwrap();
        let image = index.full_res();
        let dst = CrsModel::from_epsg(code).unwrap();
        let vertices = ring.map(|[x, y]| {
            let (lon, lat) = src.to_lonlat_deg_raw(x, y);
            dst.from_lonlat_deg_raw(lon, lat)
        });
        let xs = vertices.map(|p| p.0);
        let ys = vertices.map(|p| p.1);
        let min = |a: [f64; 4]| a.into_iter().reduce(f64::min).unwrap();
        let max = |a: [f64; 4]| a.into_iter().reduce(f64::max).unwrap();
        let (left, top) = image.pixel_to_crs.forward(0., 0.);
        let (right, bottom) = image.pixel_to_crs.forward(32., 8.);
        for (actual, expected) in [
            (left, min(xs)),
            (right, max(xs)),
            (top, max(ys)),
            (bottom, min(ys)),
        ] {
            assert!(
                (actual - expected).abs() < 1e-8,
                "EPSG:{code}: {actual} vs {expected}"
            );
        }
        // Uint8 GeoTIFFs interleave the data and alpha samples.
        assert_eq!(
            (image.width, image.height, image.samples_per_pixel),
            (32, 8, 2)
        );
        assert_eq!(image.sample_type, SampleType::Uint8);
        let start = image.tile_offsets[0] as usize;
        let alpha = |x: usize, y: usize| bytes[start + 2 * (y * 32 + x) + 1];
        assert_eq!(alpha(6, 5), 255);
        assert_eq!(alpha(25, 2), 0);
    }
}

#[tokio::test]
async fn stac_point_stacks_multiband_assets_before_selection() {
    let bounds = [10., 20., 11., 21.];
    let pair =
        TempTestFile::write_geotiff("pair", 4326, bounds, 2, SampleType::Uint8, &[7., 11.], 1, 1);
    let red = TempTestFile::write_geotiff("red", 4326, bounds, 1, SampleType::Uint8, &[17.], 1, 1);
    let item = TempTestFile::write_json(
        "bands",
        &json!({
            "type":"Feature", "id":"bands", "stac_version":"1.0.0",
            "geometry":null, "properties":{}, "bbox":bounds,
            "assets":{"pair":{"href":pair.url(),"type":"image/tiff"},"red":{"href":red.url(),"type":"image/tiff"}}
        }),
    );
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    for (query, expected) in [
        ("assets=pair", vec![7., 11.]),
        ("assets=pair&bidx=2", vec![11.]),
        ("assets=pair&assets=red", vec![7., 11., 17.]),
        ("assets=pair%7Cbidx%3D2&assets=red", vec![11., 17.]),
        ("assets=pair&assets=red&expression=b3-b2", vec![6.]),
    ] {
        let uri = format!("/stac/point/10.5,20.5?url={}&{query}", item.url());
        let (status, _, bytes) = send_req(&engine, Method::GET, &uri, &[], "").await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{query}: {}",
            String::from_utf8_lossy(&bytes)
        );
        let result: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let values: Vec<f64> = serde_json::from_value(result["values"].clone()).unwrap();
        assert_eq!(values, expected, "{query}");
    }
}

#[tokio::test]
async fn stac_point_named_bands() {
    let bounds = [10., 20., 11., 21.];
    let pair = TempTestFile::write_geotiff(
        "named",
        4326,
        bounds,
        2,
        SampleType::Uint16,
        &[23., 29.],
        1,
        1,
    );
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    for (version, key, common) in [
        ("1.0.0", "eo:bands", "common_name"),
        ("1.1.0", "bands", "eo:common_name"),
    ] {
        let item = TempTestFile::write_json(
            "named",
            &json!({"type":"Feature","id":"named","stac_version":version,"geometry":null,"properties":{},"bbox":bounds,"assets":{"B":{"href":pair.url(),"type":"image/tiff",(key):[{"name":"b04",(common):"red"},{"name":"b08",(common):"nir"}]},"plain":{"href":pair.url(),"type":"image/tiff"}}}),
        );
        for (query, expected) in [
            ("B|bands=nir", vec![29.]),
            ("B|bands=nir,red", vec![29., 23.]),
            ("B|bands=nir&expression=b1", vec![29.]),
            ("B|bands=bogus", vec![]),
            ("plain|bands=nir", vec![]),
        ] {
            let uri = format!("/stac/point/10.5,20.5?url={}&assets={query}", item.url());
            let (status, _, bytes) = send_req(&engine, Method::GET, &uri, &[], "").await;
            assert_eq!(
                status,
                if expected.is_empty() {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::OK
                },
                "{version} {query} {}",
                String::from_utf8_lossy(&bytes)
            );
            if !expected.is_empty() {
                let result: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                let values: Vec<f64> = serde_json::from_value(result["values"].clone()).unwrap();
                assert_eq!(values, expected, "{version} {query}");
            }
        }
    }
}

#[cfg(feature = "pgstac")]
#[tokio::test]
async fn pgstac_item_named_bands_with_math_and_indexes() {
    use crate::http::{RequestCtx, pgstac, query};
    use http_body_util::BodyExt;
    let bounds = [10., 20., 11., 21.];
    let pair = TempTestFile::write_geotiff(
        "item-bands",
        4326,
        bounds,
        2,
        SampleType::Uint16,
        &[23., 29.],
        1,
        1,
    );
    let asset =
        json!({"href":pair.url(),"type":"image/tiff","bands":[{"name":"red"},{"name":"nir"}]});
    let item = Arc::new(crate::stac::stac_item_from_json(
        &json!({"type":"Feature","id":"i","stac_version":"1.1.0","geometry":null,"properties":{},"bbox":bounds,"assets":{"A":asset,"B":asset}}),
        "",
    ));
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    for route in ["info", "asset_statistics"] {
        for raw in [
            "assets=A|bidx=1&assets=B|bands=nir",
            "assets=B|bidx=1|bands=nir",
        ] {
            let mut q = query::parse_searches_request(raw);
            pgstac::prepare_item_assets(&[route], &q.pairs, &mut q.common, &item).unwrap();
            assert_eq!(
                super::helpers::stac_asset_selected_bands(&q.common, "B"),
                Some(&[2][..])
            );
            assert_eq!(
                q.common.asset_bidx.iter().filter(|(n, _)| n == "B").count(),
                1
            );
            let mut bad = query::parse_searches_request(&raw.replace("nir", "bogus"));
            assert_eq!(
                pgstac::prepare_item_assets(&[route], &bad.pairs, &mut bad.common, &item)
                    .unwrap_err()
                    .status(),
                StatusCode::BAD_REQUEST
            );
        }
    }
    let prefix = "collections/c/items/i";
    let sub = &["point", "10.5,20.5"];
    for (raw, expected) in [
        ("assets=B|bands=nir|expression=b1", vec![29.]),
        ("assets=B|bands=nir,red|expression=b1-b2", vec![6.]),
        (
            "assets=A|expression=b1&assets=B|bidx=1|bands=nir",
            vec![23., 29.],
        ),
        ("assets=B|bands=bogus|expression=b1", vec![]),
        ("assets=A|bidx=1&assets=B|bands=nir", vec![23., 29.]),
        ("assets=B|bidx=1|bands=nir", vec![29.]),
        ("assets=B|bidx=1|bands=bogus", vec![]),
        ("assets=B|bidx=1|bands=nir|expression=b1", vec![29.]),
    ] {
        let mut q = query::parse_searches_request(raw);
        let resp = match pgstac::prepare_item_assets(sub, &q.pairs, &mut q.common, &item) {
            Err(resp) => resp,
            Ok(()) => {
                super::handle(
                    RequestCtx {
                        engine: &engine,
                        path: "/collections/c/items/i/point/10.5,20.5",
                        raw_query: raw,
                        query_pairs: &q.pairs,
                        host: "localhost",
                        forwarded_prefix: "",
                        if_none_match: None,
                    },
                    Method::GET,
                    sub,
                    q.common,
                    super::StacContext {
                        route_mode: super::StacRouteMode::PgstacItem(prefix),
                        pgstac_item: Some(item.clone()),
                        pgstac_item_extent: None,
                    },
                    hyper::Request::new(http_body_util::Empty::<bytes::Bytes>::new()),
                )
                .await
            }
        };
        let status = resp.status();
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            status,
            if expected.is_empty() {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::OK
            },
            "{raw} {body:?}"
        );
        if !expected.is_empty() {
            let doc: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                serde_json::from_value::<Vec<f64>>(doc["values"].clone()).unwrap(),
                expected,
                "{raw}"
            );
        }
    }
}

/// `/stac/tiles` on `WorldCRS84Quad` warps an `EPSG:4326` asset with `reproject=`, including the
/// pansharpen path that resolves resampling again from the pan asset's grid (#3289).
#[tokio::test]
async fn stac_tiles_apply_reproject_on_world_crs84_quad_3289() {
    let mut wrong = Vec::new();
    let asset = |side: u32, scale: f64| {
        let values: Vec<f64> = (0..side * side)
            .map(|v| scale * f64::from(v * v % 251))
            .collect();
        TempTestFile::write_geotiff(
            "crs84",
            4326,
            [0.0, 0.0, 4.0, 4.0],
            1,
            SampleType::Float32,
            &values,
            side,
            side,
        )
    };
    let (r, g, b, pan) = (asset(4, 1.0), asset(4, 2.0), asset(4, 3.0), asset(8, 4.0));
    let entry = |f: &TempTestFile| json!({"href":f.url(),"type":"image/tiff"});
    let item = TempTestFile::write_json(
        "crs84",
        &json!({
            "type":"Feature", "id":"crs84", "stac_version":"1.0.0",
            "geometry":null, "properties":{}, "bbox":[0.0, 0.0, 4.0, 4.0],
            "assets":{"r":entry(&r),"g":entry(&g),"b":entry(&b),"pan":entry(&pan)}
        }),
    );
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    for assets in ["assets=r", "assets=r&assets=g"] {
        for (tms, warps) in [("WorldCRS84Quad", true), ("WGS1984Quad", false)] {
            let get = async |query: &str| {
                let uri = format!(
                    "/stac/tiles/{tms}/5/32/15.npy?url={}&{assets}&{query}",
                    item.url()
                );
                let (status, _, body) = send_req(&engine, Method::GET, &uri, &[], "").await;
                let msg = String::from_utf8_lossy(&body);
                assert_eq!(status, StatusCode::OK, "{uri}: {msg}");
                body
            };
            let nearest = get("resampling=nearest&reproject=nearest").await;
            let bilinear = get("resampling=bilinear&reproject=bilinear").await;
            assert_ne!(nearest, bilinear, "{tms} {assets}: modes look alike");
            let want = if warps { &bilinear } else { &nearest };
            for query in [
                "reproject=bilinear&resampling=nearest",
                "resampling=nearest&reproject=bilinear",
            ] {
                if get(query).await != *want {
                    wrong.push(format!("{tms} {assets}&{query}"));
                }
            }
        }
    }
    // `resampling=` also picks how pansharpening upsamples its bands, so hold it fixed.
    let pansharpen = "assets=r&assets=g&assets=b&assets=pan&algorithm=pansharpen&rescale=0,1000&resampling=nearest";
    for (tms, warps) in [("WorldCRS84Quad", true), ("WGS1984Quad", false)] {
        let get = async |reproject: &str| {
            let uri = format!(
                "/stac/tiles/{tms}/5/32/15.npy?url={}&{pansharpen}&reproject={reproject}",
                item.url()
            );
            let (status, _, body) = send_req(&engine, Method::GET, &uri, &[], "").await;
            let msg = String::from_utf8_lossy(&body);
            assert_eq!(status, StatusCode::OK, "{uri}: {msg}");
            body
        };
        if (get("bilinear").await != get("nearest").await) != warps {
            wrong.push(format!("{tms} pansharpen"));
        }
    }
    assert!(wrong.is_empty(), "wrong pixels for {wrong:#?}");
}

/// #3189: a tile with no area inside the raster is a 404 on `/cog` and `/stac`.
#[tokio::test]
async fn tiles_beside_or_touching_the_raster_are_not_found_3189() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let status = async |uri: String| send_req(&engine, Method::GET, &uri, &[], "").await.0;
    let touch = cogzilla_tms::lookup_tms("WebMercatorQuad")
        .unwrap()
        .tile_bounds(22, 1_404_495, 2_427_936, 0.0, 256)
        .unwrap();
    // Each raster with a tile just west of it and the next tile east.
    for (tif, row, west) in [
        (
            TempTestFile::write_geotiff(
                "beside",
                4326,
                [42.48, 16.134, 42.483, 16.139],
                1,
                SampleType::Uint8,
                &[1.0; 15],
                3,
                5,
            ),
            1_906_583,
            2_592_078,
        ),
        (
            TempTestFile::write_geotiff(
                "touching",
                3857,
                [touch[2], touch[1], touch[2] + 100.0, touch[3]],
                1,
                SampleType::Int16,
                &[1.0],
                1,
                1,
            ),
            2_427_936,
            1_404_495,
        ),
    ] {
        let item = TempTestFile::write_json(
            "edge",
            &json!({
                "type":"Feature", "id":"edge", "stac_version":"1.0.0",
                "geometry":null, "properties":{},
                "assets":{"a":{"href":tif.url(),"type":"image/tiff; application=geotiff"}}
            }),
        );
        for (x, want) in [(west, StatusCode::NOT_FOUND), (west + 1, StatusCode::OK)] {
            let tile = format!("tiles/WebMercatorQuad/22/{x}/{row}@2x.npy");
            let cog = format!("/cog/{tile}?url={}", tif.url());
            assert_eq!(status(cog.clone()).await, want, "{cog}");
            let stac = format!("/stac/{tile}?url={}&assets=a", item.url());
            assert_eq!(status(stac.clone()).await, want, "{stac}");
        }
    }
}
