use super::*;

#[test]
fn openapi_spec_covers_all_families_with_parameters_and_responses() {
    let spec = build_openapi_spec();
    let paths = spec["paths"].as_object().unwrap();
    assert!(
        paths.len() >= 80,
        "expected >= 80 documented TiTiler paths, got {}",
        paths.len()
    );
    for required in [
        "/cog/info",
        "/cog/preview",
        "/cog/feature",
        "/cog/map",
        "/cog/stac",
        "/cog/WMTSCapabilities.xml",
        "/stac/renders",
        "/stac/renders/{render_id}",
        "/mosaicjson/",
        "/mosaicjson/validate",
        "/mosaicjson/WMTSCapabilities.xml",
        "/tileMatrixSets/{tileMatrixSetId}",
    ] {
        assert!(paths.contains_key(required), "missing path {required}");
    }
    for (path, item) in paths {
        for (method, op_val) in item.as_object().unwrap() {
            assert!(
                op_val.get("responses").is_some(),
                "{method} {path} missing responses"
            );
            assert!(
                op_val.get("parameters").is_some(),
                "{method} {path} missing parameters"
            );
        }
    }
    let tile_params =
        paths["/cog/tiles/{tileMatrixSetId}/{z}/{x}/{y}.{format}"]["get"]["parameters"]
            .as_array()
            .unwrap();
    for p in [
        "url",
        "rescale",
        "colormap_name",
        "rpc",
        "rpc_height",
        "dem_url",
        "rpc_height_offset",
    ] {
        assert!(
            tile_params.iter().any(|x| x["name"] == p),
            "missing OpenAPI parameter {p}"
        );
    }
}

fn fill_path_params(path: &str) -> String {
    let mut out = path.to_string();
    for (pat, val) in [
        ("{tileMatrixSetId}", "WebMercatorQuad"),
        ("{z}", "0"),
        ("{x}", "0"),
        ("{y}", "0"),
        ("{scale}", "1"),
        ("{format}", "png"),
        ("{lon}", "0"),
        ("{lat}", "0"),
        ("{minx}", "0"),
        ("{miny}", "0"),
        ("{maxx}", "1"),
        ("{maxy}", "1"),
        ("{width}", "64"),
        ("{height}", "64"),
        ("{algorithmId}", "hillshade"),
        ("{colorMapId}", "viridis"),
        ("{colorMap2dId}", "joshua_stevens"),
        ("{render_id}", "default"),
        ("{name}", "x"),
    ] {
        out = out.replace(pat, val);
    }
    assert!(
        !out.contains('{') && !out.contains('}'),
        "unhandled path placeholder in {path} -> {out}"
    );
    out
}

#[tokio::test]
async fn every_documented_path_is_routed() {
    use http_body_util::Full;
    use hyper::{Method, Request, StatusCode};
    use std::sync::Arc;

    let engine = Arc::new(crate::engine::TileEngine::new(8 * 1024 * 1024));
    let tmp_tif =
        std::env::temp_dir().join(format!("cogzilla_openapi_x_{}.tif", std::process::id()));
    let tif_bytes = cogzilla_tiff::geotiff::write_geotiff_typed_f64(
        &[1.0f64; 16],
        1,
        cogzilla_tiler::SampleType::Uint8,
        cogzilla_tiff::geotiff::GeoTiffGridSpec::uncompressed(
            4,
            4,
            [-10.0, -10.0, 10.0, 10.0],
            4326,
            false,
        ),
    );
    std::fs::write(&tmp_tif, tif_bytes.as_ref()).unwrap();
    let cat = cogzilla_catalog::catalog::InMemoryCatalog::new(vec![
        cogzilla_catalog::catalog::SceneEntry {
            uri: tmp_tif.to_string_lossy().to_string(),
            bbox_3857: cogzilla_catalog::catalog::wgs84_bbox_to_3857([-10.0, -10.0, 10.0, 10.0]),
            priority: 1,
        },
    ]);
    engine.register_catalog("x", Arc::new(cat));
    let spec = build_openapi_spec();
    let paths = spec["paths"].as_object().unwrap();

    let mut unrouted = Vec::new();
    for (path, item) in paths {
        let concrete = fill_path_params(path);
        for method_str in item.as_object().unwrap().keys() {
            let method = match method_str.as_str() {
                "get" => Method::GET,
                "post" => Method::POST,
                "put" => Method::PUT,
                "delete" => Method::DELETE,
                other => panic!("unexpected HTTP method {other} for {path}"),
            };
            let req = Request::builder()
                .method(method)
                .uri(&concrete)
                .body(Full::new(Bytes::new()))
                .unwrap();
            let resp = crate::http::handle_request(Arc::clone(&engine), req)
                .await
                .unwrap();
            let status = resp.status();
            if matches!(
                status,
                StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED
            ) || status.is_server_error()
            {
                unrouted.push(format!(
                    "{} {} (via {}) -> {}",
                    method_str.to_uppercase(),
                    path,
                    concrete,
                    status.as_u16()
                ));
            }
        }
    }
    let _ = std::fs::remove_file(&tmp_tif);
    assert!(
        unrouted.is_empty(),
        "OpenAPI advertises unrouted/disallowed/5xx paths:\n{}",
        unrouted.join("\n")
    );
}

#[test]
fn parameter_builder_emits_expected_locations_required_and_schemas() {
    let params = ps(&[
        P::Path("id", "string", "Identifier"),
        P::Str("opt", "Optional string"),
        P::ReqStr("url", "Required URL"),
        P::Int("width", "Width"),
        P::Num("buffer", "Buffer"),
        P::Bool("unscale", "Unscale"),
        P::Arr("bidx", "integer", "Bands"),
    ]);
    assert_eq!(params.len(), 7);

    assert_eq!(
        params[0],
        json!({ "name": "id", "in": "path", "required": true, "description": "Identifier", "schema": { "type": "string" } })
    );
    assert_eq!(
        params[1],
        json!({ "name": "opt", "in": "query", "required": false, "description": "Optional string", "schema": { "type": "string" } })
    );
    assert_eq!(
        params[2],
        json!({ "name": "url", "in": "query", "required": true, "description": "Required URL", "schema": { "type": "string" } })
    );
    assert_eq!(params[3]["schema"], json!({ "type": "integer" }));
    assert_eq!(params[3]["required"], json!(false));
    assert_eq!(params[4]["schema"], json!({ "type": "number" }));
    assert_eq!(params[5]["schema"], json!({ "type": "boolean" }));
    assert_eq!(
        params[6]["schema"],
        json!({ "type": "array", "items": { "type": "integer" } })
    );
}

#[test]
fn concat_and_std_responses_preserve_order_and_validation_schema() {
    let a = ps(&[P::Str("a", "first")]);
    let b = ps(&[P::Int("b", "second"), P::Bool("c", "third")]);
    let merged = concat(&[&a, &[], &b]);
    let names: Vec<&str> = merged.iter().map(|v| v["name"].as_str().unwrap()).collect();
    assert_eq!(names, vec!["a", "b", "c"]);

    let resp = std_responses("image/png");
    assert!(resp["200"]["content"]["image/png"].is_object());
    assert_eq!(resp["400"]["description"], "Bad Request");
    assert_eq!(resp["404"]["description"], "Not Found");
    assert_eq!(
        resp["422"]["content"]["application/json"]["schema"]["$ref"],
        "#/components/schemas/HTTPValidationError"
    );
}

#[test]
fn openapi_top_level_metadata_and_component_schemas_are_valid() {
    let spec = build_openapi_spec();
    assert_eq!(spec["openapi"], "3.1.0");
    assert_eq!(spec["info"]["title"], "cogzilla");
    assert_eq!(spec["info"]["version"], env!("CARGO_PKG_VERSION"));
    assert!(
        !spec["info"]["description"]
            .as_str()
            .unwrap_or("")
            .is_empty()
    );

    let schemas = spec["components"]["schemas"].as_object().unwrap();
    for name in [
        "HTTPValidationError",
        "ValidationError",
        "GeoJSONFeature",
        "MosaicJSON",
    ] {
        assert!(
            schemas.contains_key(name),
            "missing component schema {name}"
        );
    }
    assert_eq!(
        schemas["ValidationError"]["required"],
        json!(["loc", "msg", "type"])
    );
    assert_eq!(
        schemas["MosaicJSON"]["required"],
        json!(["mosaicjson", "minzoom", "maxzoom", "tiles"])
    );

    // Every $ref anywhere in the spec must resolve to a defined component schema.
    fn collect_refs<'a>(val: &'a Value, out: &mut Vec<&'a str>) {
        match val {
            Value::Object(map) => {
                if let Some(r) = map.get("$ref").and_then(Value::as_str) {
                    out.push(r);
                }
                for v in map.values() {
                    collect_refs(v, out);
                }
            }
            Value::Array(arr) => {
                for v in arr {
                    collect_refs(v, out);
                }
            }
            _ => {}
        }
    }
    let mut refs = Vec::new();
    collect_refs(&spec, &mut refs);
    assert!(
        !refs.is_empty(),
        "expected at least one $ref in OpenAPI spec"
    );
    for r in refs {
        let schema_name = r
            .strip_prefix("#/components/schemas/")
            .unwrap_or_else(|| panic!("unexpected $ref format: {r}"));
        assert!(schemas.contains_key(schema_name), "dangling $ref {r}");
    }
}

#[test]
fn openapi_path_templates_match_declared_path_parameters_and_post_bodies() {
    let spec = build_openapi_spec();
    let paths = spec["paths"].as_object().unwrap();

    for (path, item) in paths {
        let template_vars: std::collections::BTreeSet<&str> = path
            .split('{')
            .skip(1)
            .filter_map(|rest| rest.split_once('}').map(|(name, _)| name))
            .collect();

        for (method, op_val) in item.as_object().unwrap() {
            let params = op_val["parameters"].as_array().unwrap();
            let mut seen = std::collections::BTreeSet::new();
            let mut declared_path_vars = std::collections::BTreeSet::new();

            for p in params {
                let name = p["name"].as_str().unwrap();
                let loc = p["in"].as_str().unwrap();
                assert!(
                    matches!(loc, "path" | "query"),
                    "{method} {path}: unexpected param in={loc}"
                );
                assert!(!name.is_empty(), "{method} {path}: empty param name");
                assert!(
                    !p["description"].as_str().unwrap_or("").is_empty(),
                    "{method} {path} param {name}: empty description"
                );
                assert!(
                    p["required"].is_boolean(),
                    "{method} {path} param {name}: required must be bool"
                );
                assert!(
                    p["schema"]["type"].is_string(),
                    "{method} {path} param {name}: schema.type must be string"
                );
                assert!(
                    seen.insert((loc, name)),
                    "{method} {path}: duplicate ({loc}, {name}) parameter"
                );
                if loc == "path" {
                    assert_eq!(
                        p["required"],
                        json!(true),
                        "{method} {path}: path param {name} must be required"
                    );
                    declared_path_vars.insert(name);
                }
            }
            assert_eq!(
                declared_path_vars, template_vars,
                "{method} {path}: path parameters do not match template placeholders"
            );

            // Every operation must declare 200, 400, 404, and 422 responses.
            let responses = op_val["responses"].as_object().unwrap();
            for code in ["200", "400", "404", "422"] {
                assert!(
                    responses.contains_key(code),
                    "{method} {path}: missing {code} response"
                );
            }
            if method == "post" {
                assert_eq!(
                    op_val["requestBody"]["required"],
                    json!(true),
                    "POST {path} missing required requestBody"
                );
                assert!(
                    op_val["requestBody"]["content"]["application/json"]["schema"]["$ref"]
                        .is_string(),
                    "POST {path} missing JSON schema $ref"
                );
            }
        }
    }
}

#[test]
fn openapi_content_types_and_family_capabilities_match_contracts() {
    let spec = build_openapi_spec();
    let paths = spec["paths"].as_object().unwrap();

    let content_type_of = |path: &str, method: &str| -> String {
        paths[path][method]["responses"]["200"]["content"]
            .as_object()
            .unwrap()
            .keys()
            .next()
            .unwrap()
            .clone()
    };
    assert_eq!(
        content_type_of("/api", "get"),
        "application/vnd.oai.openapi+json"
    );
    assert_eq!(content_type_of("/openapi.json", "get"), "application/json");
    assert_eq!(content_type_of("/docs", "get"), "text/html");
    assert_eq!(content_type_of("/api.html", "get"), "text/html");
    assert_eq!(content_type_of("/cog/map.html", "get"), "text/html");
    assert_eq!(content_type_of("/cog/viewer", "get"), "text/html");
    assert_eq!(
        content_type_of("/cog/WMTSCapabilities.xml", "get"),
        "application/xml"
    );
    assert_eq!(
        content_type_of("/pmtiles/WMTSCapabilities.xml", "get"),
        "application/xml"
    );
    assert_eq!(
        content_type_of("/cog/info.geojson", "get"),
        "application/geo+json"
    );
    assert_eq!(content_type_of("/cog/stac", "get"), "application/geo+json");
    assert_eq!(
        content_type_of("/cog/contours", "get"),
        "application/geo+json"
    );
    assert_eq!(
        content_type_of("/cog/statistics", "get"),
        "application/json"
    );
    assert_eq!(
        content_type_of("/cog/statistics", "post"),
        "application/geo+json"
    );
    assert_eq!(content_type_of("/cog/wms", "get"), "image/png");
    assert_eq!(content_type_of("/cog/map", "get"), "image/png");

    let has_param = |path: &str, method: &str, name: &str| -> bool {
        paths[path][method]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["name"] == name)
    };

    // COG: url + ortho, no STAC assets
    assert!(has_param("/cog/info", "get", "url"));
    assert!(has_param("/cog/info", "get", "rpc"));
    assert!(!has_param("/cog/info", "get", "assets"));

    // STAC: url + assets + ortho + renders
    assert!(has_param("/stac/info", "get", "url"));
    assert!(has_param("/stac/info", "get", "assets"));
    assert!(has_param("/stac/info", "get", "dem_url"));
    assert!(paths.contains_key("/stac/asset_statistics"));

    // MosaicJSON: pixel_selection + multi-epoch, no preview/map/contours
    assert!(has_param("/mosaicjson/info", "get", "pixel_selection"));
    assert!(has_param("/mosaicjson/info", "get", "datetime_a"));
    assert!(!paths.contains_key("/mosaicjson/preview"));
    assert!(!paths.contains_key("/mosaicjson/map"));
    assert!(!paths.contains_key("/mosaicjson/contours"));
    assert!(paths.contains_key("/mosaicjson/tiles/{tileMatrixSetId}/{z}/{x}/{y}/assets"));

    // Registered Mosaic Catalog: name path param + catalog filters, no url query param
    assert!(has_param("/mosaic/{name}/info", "get", "name"));
    assert!(has_param("/mosaic/{name}/info", "get", "filter"));
    assert!(has_param("/mosaic/{name}/info", "get", "scan_limit"));
    assert!(!has_param("/mosaic/{name}/info", "get", "url"));
    assert!(paths.contains_key("/mosaic/register"));
    assert!(paths.contains_key("/mosaic/{name}/assets"));

    // Zarr: variable/sel/temporal_op + dataset/timeseries routes, no viewer/map/ortho
    assert!(has_param("/zarr/info", "get", "variable"));
    assert!(has_param("/zarr/info", "get", "sel"));
    assert!(has_param("/zarr/info", "get", "temporal_op"));
    assert!(!has_param("/zarr/info", "get", "rpc"));
    assert!(!paths.contains_key("/zarr/viewer"));
    assert!(!paths.contains_key("/zarr/map"));
    assert!(paths.contains_key("/zarr/dataset/coordinates/{name}"));
    assert!(paths.contains_key("/zarr/timeseries/{lon},{lat}"));
    assert!(paths.contains_key("/zarr/timeseries"));

    // PMTiles: both TMS and non-TMS tile variants + terrain_encoding
    assert!(has_param("/pmtiles/info", "get", "terrain_encoding"));
    assert!(paths.contains_key("/pmtiles/tiles/{z}/{x}/{y}.{format}"));
    assert!(paths.contains_key("/pmtiles/tiles/{tileMatrixSetId}/{z}/{x}/{y}@{scale}x.{format}"));
    assert!(has_param("/pmtiles/point/{lon},{lat}", "get", "z"));
}

#[test]
fn openapi_json_bytes_roundtrips_and_is_cached_identically() {
    let first = openapi_json_bytes();
    let second = openapi_json_bytes();
    assert_eq!(first, second);
    let parsed: Value = serde_json::from_slice(&first).expect("valid JSON");
    assert_eq!(parsed, build_openapi_spec());
}

#[cfg(feature = "pgstac")]
#[test]
fn pgstac_paths_have_matching_path_params_and_valid_methods() {
    let paths = pgstac_paths();
    let map = paths.as_object().unwrap();
    assert!(!map.is_empty(), "pgstac_paths should not be empty");
    assert!(map.contains_key("/searches/register"));
    for (path, item) in map {
        let template_vars: std::collections::BTreeSet<&str> = path
            .split('{')
            .skip(1)
            .filter_map(|rest| rest.split_once('}').map(|(name, _)| name))
            .collect();
        for (method, op_val) in item.as_object().unwrap() {
            assert!(matches!(method.as_str(), "get" | "post"));
            let declared: std::collections::BTreeSet<&str> = op_val["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|p| p["in"] == "path")
                .map(|p| p["name"].as_str().unwrap())
                .collect();
            assert_eq!(
                declared, template_vars,
                "{method} {path}: pgSTAC path params mismatch"
            );
        }
    }
}

#[test]
fn openapi_viewshed_requires_observer_and_lists_formats() {
    let spec = build_openapi_spec();
    for path in ["/cog/viewshed", "/cog/viewshed.{format}"] {
        let params = spec["paths"][path]["get"]["parameters"].as_array().unwrap();
        for name in ["url", "lon", "lat"] {
            assert!(
                params
                    .iter()
                    .any(|p| p["name"] == name && p["required"] == true),
                "{path} {name}"
            );
        }
    }
    let content = spec["paths"]["/cog/viewshed.{format}"]["get"]["responses"]["200"]["content"]
        .as_object()
        .unwrap();
    let mut types: Vec<_> = content.keys().map(String::as_str).collect();
    types.sort_unstable();
    assert_eq!(types, ["application/x-binary", "image/png", "image/tiff"]);
}

#[test]
fn colormap_2d_is_documented_on_cog_image_routes() {
    let spec = build_openapi_spec();
    let has = |path: &str| {
        spec["paths"][path]["get"]["parameters"]
            .as_array()
            .is_some_and(|ps| ps.iter().any(|p| p["name"] == "colormap_2d"))
    };
    for path in [
        "/cog/tiles/{tileMatrixSetId}/{z}/{x}/{y}",
        "/cog/preview",
        "/cog/bbox/{minx},{miny},{maxx},{maxy}.{format}",
    ] {
        assert!(has(path), "{path} missing colormap_2d");
    }
    assert!(!has("/stac/tiles/{tileMatrixSetId}/{z}/{x}/{y}"));
}

#[test]
fn sized_bbox_and_feature_routes_omit_width_height_query_params_3355() {
    let spec = build_openapi_spec();
    let has_query_param = |path: &str, method: &str, name: &str| {
        spec["paths"][path][method]["parameters"]
            .as_array()
            .is_some_and(|ps| ps.iter().any(|p| p["in"] == "query" && p["name"] == name))
    };
    for (path, method) in [
        (
            "/cog/bbox/{minx},{miny},{maxx},{maxy}/{width}x{height}.{format}",
            "get",
        ),
        ("/cog/feature/{width}x{height}.{format}", "post"),
        ("/cog/preview/{width}x{height}.{format}", "get"),
        (
            "/zarr/bbox/{minx},{miny},{maxx},{maxy}/{width}x{height}.{format}",
            "get",
        ),
        ("/zarr/preview/{width}x{height}.{format}", "get"),
    ] {
        assert!(
            !has_query_param(path, method, "width"),
            "{path} must not advertise query width"
        );
        assert!(
            !has_query_param(path, method, "height"),
            "{path} must not advertise query height"
        );
    }
    assert!(has_query_param(
        "/cog/bbox/{minx},{miny},{maxx},{maxy}.{format}",
        "get",
        "width"
    ));
}
