use super::*;
use crate::http::test_support::pairs;
use crate::pgstac_http::query_params::ParamError;
use std::collections::BTreeMap;

fn sample_record(metadata: Value) -> SearchRecord {
    SearchRecord {
        hash: "abc123".to_string(),
        search: json!({"collections": ["s2"]}),
        where_clause: Some("collection = 's2'".to_string()),
        orderby: Some("datetime DESC".to_string()),
        lastused: Some("2026-01-01T00:00:00Z".to_string()),
        usecount: Some(7),
        metadata,
    }
}

#[test]
fn py_str_json_dumps_and_truthy_match_python_semantics() {
    assert_eq!(py_str(&json!(null)), "None");
    assert_eq!(py_str(&json!(true)), "True");
    assert_eq!(py_str(&json!(false)), "False");
    assert_eq!(py_str(&json!(42)), "42");
    assert_eq!(py_str(&json!("hi")), "hi");
    assert_eq!(py_str(&json!(["a", 1, true])), "['a', 1, True]");
    assert_eq!(py_str(&json!({"bb": 2, "a": "x"})), "{'a': 'x', 'bb': 2}");

    assert_eq!(
        py_json_dumps(&json!({"long_key": [1, "two"], "a": true})),
        r#"{"a": true, "long_key": [1, "two"]}"#
    );

    assert!(!py_truthy(&json!(null)));
    assert!(!py_truthy(&json!(false)));
    assert!(py_truthy(&json!(true)));
    assert!(!py_truthy(&json!(0)));
    assert!(!py_truthy(&json!(0.0)));
    assert!(py_truthy(&json!(-1)));
    assert!(!py_truthy(&json!("")));
    assert!(py_truthy(&json!("x")));
    assert!(!py_truthy(&json!([])));
    assert!(py_truthy(&json!([0])));
    assert!(!py_truthy(&json!({})));
    assert!(py_truthy(&json!({"a": null})));
}

#[test]
fn search_json_includes_optional_fields_and_defaults_usecount() {
    let rec = sample_record(json!({"type": "mosaic"}));
    let j = search_json(&rec);
    assert_eq!(j["hash"], "abc123");
    assert_eq!(j["_where"], "collection = 's2'");
    assert_eq!(j["orderby"], "datetime DESC");
    assert_eq!(j["usecount"], 7);

    let minimal = SearchRecord {
        hash: "h0".into(),
        search: json!({}),
        where_clause: None,
        orderby: None,
        lastused: None,
        usecount: None,
        metadata: json!({}),
    };
    let mj = search_json(&minimal);
    assert!(mj.get("_where").is_none());
    assert!(mj.get("orderby").is_none());
    assert_eq!(mj["usecount"], 0);
}

#[test]
fn layer_queries_formats_defaults_with_and_without_adapt() {
    assert!(layer_queries(&json!({}), false).is_empty());

    let meta = json!({
        "defaults": {
            "rgb": {
                "assets": ["red", "green"],
                "asset_bidx": ["red|1"],
                "asset_expression": "green|b1*2",
                "rescale": [[0, 255], [0, 100]],
                "colormap": { "1": [255, 0, 0, 255] }
            },
            "empty_assets": {
                "assets": [],
                "rescale": [[0, 1]]
            },
            "bad_type": 123
        }
    });

    let raw = layer_queries(&meta, false);
    assert_eq!(raw.len(), 1);
    assert_eq!(raw[0].0, "rgb");
    assert!(raw[0].1.contains("assets=red&assets=green"));
    assert!(raw[0].1.contains("asset_bidx=red%7C1"));
    assert!(raw[0].1.contains("rescale=0%2C255&rescale=0%2C100"));
    assert!(
        raw[0]
            .1
            .contains("colormap=%7B%221%22%3A+%5B255%2C+0%2C+0%2C+255%5D%7D")
    );

    let adapted = layer_queries(&meta, true);
    assert_eq!(adapted.len(), 1);
    assert!(
        adapted[0]
            .1
            .contains("assets=red%7Cbidx%3D1&assets=green%7Cexpression%3Db1%2A2")
    );
    assert!(!adapted[0].1.contains("asset_bidx="));
    assert!(!adapted[0].1.contains("asset_expression="));
}

#[test]
fn register_info_and_list_links_structure() {
    let rec = sample_record(json!({
        "defaults": {
            "vis": { "assets": "red", "asset_bidx": "red|1" }
        }
    }));

    let reg = register_links("https://api.example.com", &rec);
    let reg_arr = reg.as_array().unwrap();
    assert_eq!(reg_arr.len(), 5);
    assert_eq!(reg_arr[0]["rel"], "metadata");
    assert_eq!(reg_arr[3]["rel"], "wmts");
    // register_links uses adapt=false so asset_bidx stays separate
    assert!(
        reg_arr[4]["href"]
            .as_str()
            .unwrap()
            .contains("asset_bidx=red%7C1")
    );

    let info = info_links("https://api.example.com", "/searches/abc123", &rec);
    let info_arr = info.as_array().unwrap();
    assert_eq!(info_arr.len(), 6);
    assert_eq!(info_arr[0]["rel"], "self");
    // info_links uses adapt=true so asset_bidx is merged into assets
    assert!(
        info_arr[2]["href"]
            .as_str()
            .unwrap()
            .contains("assets=red%7Cbidx%3D1")
    );
    assert_eq!(info_arr[4]["rel"], "map");
    assert_eq!(info_arr[5]["rel"], "wmts");

    let list = list_item_links("https://api.example.com", "abc123");
    assert_eq!(list.as_array().unwrap().len(), 2);
}

#[test]
fn split_register_body_validates_and_normalizes() {
    assert_eq!(split_register_body(json!([1, 2])).unwrap_err().0, "");
    assert_eq!(
        split_register_body(json!({"metadata": "nope"}))
            .unwrap_err()
            .0,
        "metadata"
    );
    assert_eq!(
        split_register_body(json!({"bbox": [0, 0, 1, 1], "intersects": {}}))
            .unwrap_err()
            .0,
        "intersects"
    );
    assert_eq!(
        split_register_body(json!({"filter-lang": "cql2-text"}))
            .unwrap_err()
            .0,
        "filter-lang"
    );

    let (search, meta) = split_register_body(json!({
        "collections": ["s2"],
        "datetime": null,
        "metadata": { "name": "test", "extra": null }
    }))
    .unwrap();
    assert_eq!(search["filter-lang"], "cql2-json");
    assert!(search.get("datetime").is_none());
    assert_eq!(meta["type"], "mosaic");
    assert_eq!(meta["name"], "test");
    assert!(meta.get("extra").is_none());
}

#[test]
fn doc_negotiation_and_encoded_query() {
    assert!(is_doc_negotiation_param("f", "json"));
    assert!(is_doc_negotiation_param("F", "html"));
    assert!(is_doc_negotiation_param("format", "HTML"));
    assert!(is_doc_negotiation_param("FORMAT", "json"));
    assert!(!is_doc_negotiation_param("format", "png"));
    assert!(!is_doc_negotiation_param("assets", "red"));

    let qs = encoded_query(&pairs(&[
        ("assets", "red"),
        ("f", "json"),
        ("format", "html"),
        ("format", "png"),
        ("rescale", "0,100"),
    ]));
    assert_eq!(qs, "assets=red&format=png&rescale=0%2C100");
}

#[test]
fn item_name_unknown_asset_and_bbox_polygon() {
    let mut assets = BTreeMap::new();
    assets.insert("visual".to_string(), json!({}));
    assets.insert("b2".to_string(), json!({}));
    assets.insert("b10".to_string(), json!({}));

    let item = MosaicItem {
        id: "scene1".into(),
        collection: Some("s2".into()),
        bbox: None,
        assets,
        self_href: None,
    };
    assert_eq!(item_name(&item), "s2/scene1");
    assert_eq!(
        unknown_asset_message("nir", &item),
        "'nir' is not valid, should be one of ['b2', 'b10', 'visual']"
    );

    let no_col = MosaicItem {
        collection: None,
        ..item
    };
    assert_eq!(item_name(&no_col), "scene1");

    let poly = bbox_polygon([-10.0, 20.0, 30.0, 40.0]);
    assert_eq!(poly["type"], "Polygon");
    let ring = poly["coordinates"][0].as_array().unwrap();
    assert_eq!(ring.len(), 5);
    assert_eq!(ring[0], ring[4]);
}

#[test]
fn collection_metadata_prefers_explicit_bbox_and_transforms_renders() {
    let col = json!({
        "extent": { "spatial": { "bbox": [[-180.0, -90.0, 180.0, 90.0]] } },
        "item_assets": { "visual": {}, "b2": {}, "b10": {} },
        "renders": {
            "rgb": {
                "title": "RGB",
                "tilematrixsets": ["WebMercatorQuad"],
                "minmax_zoom": [4, 14],
                "assets": ["visual"]
            },
            "skip": "not-an-object"
        }
    });

    let meta = collection_metadata("s2", &col, Some(vec![0.0, 1.0, 2.0, 3.0]));
    assert_eq!(meta["type"], "mosaic");
    assert_eq!(meta["name"], "Mosaic for 's2' Collection");
    assert_eq!(meta["bounds"], json!([0.0, 1.0, 2.0, 3.0]));
    assert_eq!(meta["assets"], json!(["b2", "b10", "visual"]));
    let rgb = &meta["defaults"]["rgb"];
    assert!(rgb.get("title").is_none());
    assert!(rgb.get("tilematrixsets").is_none());
    assert_eq!(rgb["minzoom"], 4);
    assert_eq!(rgb["maxzoom"], 14);
    assert!(meta["defaults"].get("skip").is_none());

    let meta_default_bbox = collection_metadata("s2", &col, None);
    assert_eq!(
        meta_default_bbox["bounds"],
        json!([-180.0, -90.0, 180.0, 90.0])
    );
}

#[test]
fn tile_limits_and_bounding_box_handle_normal_antimeridian_and_fallback_zoom() {
    let z0 = tile_limits(0, [-180.0, -85.0, 180.0, 85.0]);
    assert_eq!(z0["tileMatrix"], "0");
    assert_eq!(z0["minTileCol"], 0);
    assert_eq!(z0["maxTileCol"], 0);
    assert_eq!(z0["minTileRow"], 0);
    assert_eq!(z0["maxTileRow"], 0);

    // Antimeridian crossing (west > east)
    let anti = tile_limits(2, [170.0, -10.0, -170.0, 10.0]);
    assert_eq!(anti["tileMatrix"], "2");
    assert_eq!(anti["minTileCol"], 0);
    assert_eq!(anti["maxTileCol"], 3);

    // Fallback branch when z > 24 (outside WebMercatorQuad matrix table)
    let high = tile_limits(26, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(high["tileMatrix"], "26");
    assert!(high["minTileCol"].as_u64().unwrap() <= high["maxTileCol"].as_u64().unwrap());

    // Transition across registry max (24) into fallback (25..=26), clamp >30, and non-WebMercator TMS
    let wmq = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let trans = pgstac_tile_matrix_set_limits(wmq, 24, 26, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(trans.len(), 3);
    assert_eq!(
        (&trans[0]["tileMatrix"], &trans[2]["tileMatrix"]),
        (&json!("24"), &json!("26"))
    );
    let clamped = pgstac_tile_matrix_set_limits(wmq, 30, 35, [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(clamped.len(), 1);
    assert_eq!(clamped[0]["tileMatrix"], "30");
    assert!(pgstac_tile_matrix_set_limits(wmq, 10, 5, [0.0, 0.0, 1.0, 1.0]).is_empty());

    let crs84 = cogzilla_tms::lookup_tms("WorldCRS84Quad").unwrap();
    let non_wm = pgstac_tile_matrix_set_limits(crs84, 0, 1, [-10.0, 20.0, 30.0, 40.0]);
    assert_eq!(non_wm.len(), 2);
    assert_eq!(non_wm[0]["tileMatrix"], "0");
}

#[test]
fn render_wmts_xml_normalizes_media_type_and_builds_layers() {
    let spec = PgStacWmtsRenderSpec {
        host: "example.com/",
        base: "/searches/abc123",
        raw_query: "assets=red",
        title: "s2",
        bounds: [-10.0, 20.0, 30.0, 40.0],
        tile_format: "jpg",
        media_type: "image/jpg",
        use_epsg: false,
    };
    let xml = render_wmts_xml(
        &spec,
        &[
            ("default".into(), "assets=red".into(), (0, 14)),
            ("bare".into(), String::new(), (-2, 30)),
        ],
    );
    assert!(xml.contains("http://example.com/searches/abc123/WMTSCapabilities.xml?assets=red"));
    assert!(xml.contains("image/jpeg"));
    assert!(xml.contains("s2_WebMercatorQuad_default"));
    assert!(xml.contains("s2_WebMercatorQuad_bare"));
    assert!(xml.contains("/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}.jpg?assets=red"));
}

#[test]
fn build_collection_search_parses_all_params_and_validates_errors() {
    let col = json!({});
    let ok_dt = |s: &str| s.contains('-');
    let cql_text = |s: &str| Ok::<Value, &'static str>(json!({"text": s}));
    let cql_json = |v: &Value| Ok::<Value, &'static str>(json!({"wrapped": v}));

    let (search, meta) = build_collection_search(
        "s2",
        &col,
        &pairs(&[
            ("ids", "a,b"),
            ("bbox", "-10,20,30,40"),
            ("datetime", "2024-01-01/.."),
            ("sortby", "-datetime,+id,cloud"),
            ("query", r#"{"eo:cloud_cover":{"lt":10}}"#),
            ("filter", "eo:cloud_cover < 10"),
        ]),
        ok_dt,
        cql_text,
        cql_json,
    )
    .unwrap();

    assert_eq!(search["collections"], json!(["s2"]));
    assert_eq!(search["ids"], json!(["a", "b"]));
    assert_eq!(search["bbox"], json!([-10.0, 20.0, 30.0, 40.0]));
    assert_eq!(search["datetime"], "2024-01-01/..");
    assert_eq!(
        search["sortby"],
        json!([
            {"field": "datetime", "direction": "desc"},
            {"field": "id", "direction": "asc"},
            {"field": "cloud", "direction": "asc"}
        ])
    );
    assert_eq!(search["filter"], json!({"text": "eo:cloud_cover < 10"}));
    assert_eq!(meta["bounds"], json!([-10.0, 20.0, 30.0, 40.0]));

    // JSON filter under cql2-json vs cql2-text
    let (s_json, _) = build_collection_search(
        "s2",
        &col,
        &pairs(&[("filter-lang", "cql2-json"), ("filter", r#"{"op":"="}"#)]),
        ok_dt,
        cql_text,
        cql_json,
    )
    .unwrap();
    assert_eq!(s_json["filter"], json!({"op": "="}));

    let (s_wrapped, _) = build_collection_search(
        "s2",
        &col,
        &pairs(&[("filter", r#"{"op":"="}"#)]),
        ok_dt,
        cql_text,
        cql_json,
    )
    .unwrap();
    assert_eq!(s_wrapped["filter"], json!({"wrapped": {"op": "="}}));

    // Error cases
    assert!(matches!(
        build_collection_search(
            "s2",
            &col,
            &pairs(&[("bbox", "1,2,3")]),
            ok_dt,
            cql_text,
            cql_json
        ),
        Err(ParamError::Invalid { name: "bbox", .. })
    ));
    assert!(matches!(
        build_collection_search(
            "s2",
            &col,
            &pairs(&[("datetime", "../..")]),
            ok_dt,
            cql_text,
            cql_json
        ),
        Err(ParamError::Invalid {
            name: "datetime",
            ..
        })
    ));
    assert!(matches!(
        build_collection_search(
            "s2",
            &col,
            &pairs(&[("query", "{bad")]),
            ok_dt,
            cql_text,
            cql_json
        ),
        Err(ParamError::Invalid { name: "query", .. })
    ));
    assert!(matches!(
        build_collection_search(
            "s2",
            &col,
            &pairs(&[("filter-lang", "sql")]),
            ok_dt,
            cql_text,
            cql_json
        ),
        Err(ParamError::Invalid {
            name: "filter-lang",
            ..
        })
    ));
    assert!(matches!(
        build_collection_search(
            "s2",
            &col,
            &pairs(&[("filter", "bad")]),
            ok_dt,
            |_| Err::<Value, _>("parse err"),
            cql_json,
        ),
        Err(ParamError::Invalid { name: "filter", .. })
    ));
}

#[test]
fn mosaic_extent_precedence_and_validation() {
    let meta = json!({
        "minzoom": 3,
        "maxzoom": 15,
        "bounds": [-10.0, 20.0, 30.0, 40.0]
    });
    assert_eq!(
        mosaic_extent(&json!({}), &meta, &[]).unwrap(),
        (3, 15, [-10.0, 20.0, 30.0, 40.0])
    );
    assert_eq!(
        mosaic_extent(
            &json!({}),
            &meta,
            &pairs(&[("minzoom", "1_0"), ("maxzoom", " 18 ")])
        )
        .unwrap(),
        (10, 18, [-10.0, 20.0, 30.0, 40.0])
    );

    let (minz, maxz, bounds) =
        mosaic_extent(&json!({}), &json!({"bounds": [1.0, 2.0]}), &[]).unwrap();
    assert_eq!((minz, maxz), (0, 24));
    assert_eq!(bounds[0], -180.0);
    assert_eq!(bounds[2], 180.0);

    assert!(matches!(
        mosaic_extent(&json!({}), &meta, &pairs(&[("minzoom", "3.5")])),
        Err(ParamError::Invalid {
            name: "minzoom",
            ..
        })
    ));
    assert!(matches!(
        mosaic_extent(&json!({}), &meta, &pairs(&[("maxzoom", "nope")])),
        Err(ParamError::Invalid {
            name: "maxzoom",
            ..
        })
    ));
}

#[test]
fn register_bbox_serializes_integers_and_floats_identically_3083() {
    let wire = |body: Value| serde_json::to_string(&split_register_body(body).unwrap().0).unwrap();
    for (ints, floats) in [
        (json!([0, 0, 1, 1]), json!([0.0, 0.0, 1.0, 1.0])),
        (
            json!([-1, -2, 0, 1, 2, 5]),
            json!([-1.0, -2.0, 0.0, 1.0, 2.0, 5.0]),
        ),
        (json!(["0", 0, "1", 1]), json!([0.0, 0.0, 1.0, 1.0])),
    ] {
        let expected = format!(r#"{{"bbox":{floats},"filter-lang":"cql2-json"}}"#);
        assert_eq!(wire(json!({ "bbox": ints })), expected);
        assert_eq!(wire(json!({ "bbox": floats })), expected);
    }
}

#[test]
fn register_rejects_fields_of_the_wrong_type_3083() {
    for (field, bad) in [
        ("collections", json!("c")),
        ("collections", json!(1)),
        ("collections", json!({})),
        ("collections", json!(["c", 1])),
        ("filter", json!([])),
        ("filter", json!("a = 1")),
        ("filter", json!(1)),
        ("datetime", json!(3)),
        ("datetime", json!(["2024-01-01"])),
        ("filter-lang", json!(123)),
        ("filter-lang", json!(["cql2-json"])),
        ("intersects", json!(123)),
        ("intersects", json!([])),
        ("intersects", json!({})),
        (
            "intersects",
            json!({ "type": "Feature", "coordinates": [0, 0] }),
        ),
        ("intersects", json!({ "type": "Point" })),
        (
            "intersects",
            json!({ "type": "GeometryCollection", "coordinates": [] }),
        ),
        ("query", json!(1)),
        ("query", json!([])),
        ("query", json!({ "a": 1 })),
        ("query", json!({ "a": { "like": 1 } })),
    ] {
        let body = json!({ field: bad });
        match split_register_body(body.clone()) {
            Err((name, _)) => assert_eq!(name, field, "{body}"),
            Ok(parts) => panic!("{body} was accepted: {parts:?}"),
        }
    }
    let good = json!({
        "collections": ["c"],
        "filter": { "op": "=", "args": [1, 1] },
        "datetime": "2024-01-01T00:00:00Z/P1D",
        "intersects": { "type": "GeometryCollection", "geometries": [] },
        "query": { "eo:cloud_cover": { "lt": 20, "gte": 0 }, "platform": { "eq": "a" } },
    });
    assert!(split_register_body(good).is_ok());
}

#[test]
fn collection_query_rejects_non_dictionary_filter_and_query_3083() {
    let build = |given: &[(&str, &str)]| {
        build_collection_search(
            "c",
            &json!({}),
            &pairs(given),
            |_| true,
            |_| Ok::<Value, &str>(json!({})),
            |v| Ok::<Value, &str>(v.clone()),
        )
    };
    for (name, value) in [
        ("filter", "[]"),
        ("filter", "1"),
        ("query", "[]"),
        ("query", r#"{"a":1}"#),
        ("query", r#"{"a":{"like":1}}"#),
    ] {
        let given = [("filter-lang", "cql2-json"), (name, value)];
        match build(&given) {
            Err(ParamError::Invalid { name: got, .. }) => assert_eq!(got, name, "{value}"),
            other => panic!("{name}={value}: {other:?}"),
        }
    }
}

#[test]
fn collection_sortby_trims_before_reading_the_direction_3083() {
    for (sortby, expected) in [
        (" id", json!([{ "field": "id", "direction": "asc" }])),
        (" -id", json!([{ "field": "id", "direction": "desc" }])),
        (" +id", json!([{ "field": "id", "direction": "asc" }])),
        (
            "id , -datetime ",
            json!([{ "field": "id", "direction": "asc" }, { "field": "datetime", "direction": "desc" }]),
        ),
    ] {
        let (search, _) = build_collection_search(
            "c",
            &json!({}),
            &pairs(&[("sortby", sortby)]),
            |_| true,
            |_| Ok::<Value, &str>(json!({})),
            |v| Ok::<Value, &str>(v.clone()),
        )
        .unwrap();
        assert_eq!(search["sortby"], expected, "{sortby:?}");
    }
}

#[test]
fn list_sortby_trims_around_the_field_3083() {
    use crate::pgstac_http::query_params::parse_list_searches_query;
    for sortby in [" -name ", "- name", "-name\t,"] {
        let (_, _, order, _) = parse_list_searches_query(&pairs(&[("sortby", sortby)])).unwrap();
        assert_eq!(order.len(), 1, "{sortby:?}");
        assert!(order[0].descending, "{sortby:?}");
        assert_eq!(
            order[0].field,
            cogzilla_pgstac::SearchField::Metadata("name".into()),
            "{sortby:?}"
        );
    }
}

#[test]
fn inline_bidx_allows_surrounding_whitespace_3083() {
    use crate::pgstac_http::query_params::{parse_asset_bidx_entries, parse_assets_only_raw};
    for (entry, expected) in [
        ("A|bidx= 1", vec![1]),
        ("A|bidx=\t1", vec![1]),
        ("A|bidx= 1, 2 ", vec![1, 2]),
        ("A|indexes=1 ,2", vec![1, 2]),
    ] {
        let specs = parse_assets_only_raw(&pairs(&[("assets", entry)])).unwrap();
        assert_eq!(specs[0].indexes, Some(expected), "{entry:?}");
    }
    for bad in ["1,,2", " ", "0", " -1", "1 2", "1.0", "a"] {
        let entry = format!("A|bidx={bad}");
        assert!(
            parse_assets_only_raw(&pairs(&[("assets", &entry)])).is_err(),
            "{entry:?}"
        );
    }
    let by_name = parse_asset_bidx_entries(&pairs(&[("asset_bidx", "A| 1, 2 ")])).unwrap();
    assert_eq!(by_name, vec![("A".to_string(), vec![1, 2])]);
}

#[test]
fn stac_query_extension_operators_and_geojson_geometry_validation_3083() {
    // All STAC Query Extension operators (including in, contains, startsWith, endsWith) pass.
    for op_val in [
        json!({"platform": {"in": ["landsat-8", "landsat-9"]}}),
        json!({"platform": {"contains": "landsat"}}),
        json!({"platform": {"startsWith": "S2"}}),
        json!({"platform": {"endsWith": "A"}}),
    ] {
        let (search, _) = split_register_body(json!({"query": op_val})).unwrap();
        assert!(search["query"].is_object());
    }

    // Malformed GeoJSON coordinates and GeometryCollection members are rejected.
    for bad in [
        json!({"type": "Point", "coordinates": [1]}),
        json!({"type": "Point", "coordinates": ["x", "y"]}),
        json!({"type": "LineString", "coordinates": [[0, 0]]}),
        json!({"type": "Polygon", "coordinates": [1, 2]}),
        json!({"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1]]]}),
        json!({"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1]]]}),
        json!({"type": "GeometryCollection", "geometries": [42]}),
    ] {
        assert_eq!(
            split_register_body(json!({"intersects": bad}))
                .unwrap_err()
                .0,
            "intersects",
            "expected intersects rejection for {bad}"
        );
    }

    // Valid GeoJSON geometries (including 3D Point and GeometryCollection) pass.
    for good in [
        json!({"type": "Point", "coordinates": [10.0, 20.0, 5.0]}),
        json!({"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}),
        json!({"type": "GeometryCollection", "geometries": [{"type": "Point", "coordinates": [0, 0]}]}),
    ] {
        assert!(
            split_register_body(json!({"intersects": good})).is_ok(),
            "expected valid geometry to pass: {good}"
        );
    }
}
