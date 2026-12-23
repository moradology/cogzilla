use super::*;
use crate::http::test_support::pairs;
use crate::pgstac_http::query_params::ParamError;

#[test]
fn readable_assets_filters_types_and_uses_jsonb_key_order() {
    assert!(readable_assets(&json!({})).is_empty());
    assert!(readable_assets(&json!({"assets": "not-an-object"})).is_empty());

    let item = json!({
        "assets": {
            "visual": { "type": "image/tiff; application=geotiff; profile=cloud-optimized" },
            "b2": { "type": "image/jp2" },
            "b10": { "type": "" },
            "untyped": { "href": "https://example.com/a.tif" },
            "thumbnail": { "type": "image/png" },
            "metadata": { "type": "application/json" },
            "zarr": { "type": "application/vnd+zarr" }
        }
    });
    // jsonb_key_order sorts by byte length first, then lexicographically
    assert_eq!(
        readable_assets(&item),
        vec!["b2", "b10", "zarr", "visual", "untyped"]
    );
}

#[test]
fn urlencode_doseq_orders_keys_and_expands_arrays() {
    let obj = json!({
        "rescale": ["0,100", "10,200"],
        "b": true,
        "a": "hello world",
        "n": null
    })
    .as_object()
    .unwrap()
    .clone();
    // jsonb key order: "a", "b", "n", "rescale"
    assert_eq!(
        urlencode_doseq(&obj),
        "a=hello+world&b=True&n=None&rescale=0%2C100&rescale=10%2C200"
    );
}

#[test]
fn item_renders_merges_bidx_and_expression_and_marks_invalid() {
    assert!(item_renders(&json!({})).is_empty());

    let item = json!({
        "properties": {
            "renders": {
                "rgb": {
                    "assets": ["red", "green", "blue"],
                    "asset_bidx": ["red|1", "blue|2", "missing|1", "malformed"],
                    "asset_expression": "red|b1*2",
                    "rescale": [[0, 255]]
                },
                "bad": {
                    "assets": [],
                    "colormap_name": "viridis"
                },
                "single": {
                    "assets": "dem",
                    "asset_bidx": "dem|1"
                },
                "ignored": "not-an-object"
            }
        }
    });

    let renders = item_renders(&item);
    // jsonb order: "bad" (3), "rgb" (3), "single" (6)
    let names: Vec<&str> = renders.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, vec!["bad", "rgb", "single"]);

    assert!(!renders[0].valid);
    assert!(renders[1].valid);
    assert_eq!(
        renders[1].params["assets"],
        json!(["red|bidx=1|expression=b1*2", "green", "blue|bidx=2"])
    );
    assert!(!renders[1].params.contains_key("asset_bidx"));
    assert!(!renders[1].params.contains_key("asset_expression"));

    assert!(renders[2].valid);
    assert_eq!(renders[2].params["assets"], json!(["dem|bidx=1"]));
}

#[test]
fn item_render_json_and_list_doc_links() {
    let item = json!({
        "properties": {
            "renders": {
                "ok": { "assets": ["red"] },
                "empty": { "title": "no assets" }
            }
        }
    });
    let doc = item_renders_list_doc(
        "https://example.com",
        "/collections/c1/items/i1",
        "i1",
        &item,
    );
    assert_eq!(
        doc["links"][0]["href"],
        "https://example.com/collections/c1/items/i1/renders"
    );

    let ok = &doc["renders"]["ok"];
    assert_eq!(ok["valid"], true);
    let ok_links = ok["links"].as_array().unwrap();
    assert_eq!(ok_links.len(), 3);
    assert!(
        ok_links[0]["href"]
            .as_str()
            .unwrap()
            .contains("/renders/ok?url=%3CItem+id%3Di1%3E")
    );
    assert!(
        ok_links[1]["href"]
            .as_str()
            .unwrap()
            .contains("/%7BtileMatrixSetId%7D/tilejson.json?url=%3CItem+id%3Di1%3E&assets=red")
    );
    assert!(
        ok_links[2]["href"]
            .as_str()
            .unwrap()
            .contains("/WMTSCapabilities.xml?url=%3CItem+id%3Di1%3E&assets=red")
    );

    let empty = &doc["renders"]["empty"];
    assert_eq!(empty["valid"], false);
    assert_eq!(empty["links"].as_array().unwrap().len(), 1);
}

#[test]
fn proj_crs_and_grid_parsing() {
    assert_eq!(
        proj_crs_string(&json!({"proj:code": "EPSG:32610", "proj:epsg": 4326})).as_deref(),
        Some("EPSG:32610")
    );
    assert_eq!(
        proj_crs_string(&json!({"proj:epsg": 3857})).as_deref(),
        Some("EPSG:3857")
    );
    assert_eq!(proj_crs_string(&json!({})), None);

    let valid = json!({
        "proj:transform": [10.0, 0.0, 500000.0, 0.0, -10.0, 4100000.0],
        "proj:shape": [200, 100]
    });
    assert_eq!(
        proj_grid_of(&valid),
        Some(ProjGrid {
            bounds: [500000.0, 4098000.0, 501000.0, 4100000.0],
            width: 100.0,
            height: 200.0,
        })
    );
    // Zero scale or short transform or wrong shape len -> None
    assert_eq!(
        proj_grid_of(
            &json!({"proj:transform": [0.0, 0.0, 0.0, 0.0, -10.0, 0.0], "proj:shape": [10, 10]})
        ),
        None
    );
    assert_eq!(
        proj_grid_of(&json!({"proj:transform": [10.0, 0.0, 0.0], "proj:shape": [10, 10]})),
        None
    );
    assert_eq!(
        proj_grid_of(
            &json!({"proj:transform": [10.0, 0.0, 0.0, 0.0, -10.0, 0.0], "proj:shape": [10]})
        ),
        None
    );
}

#[test]
fn item_proj_grid_unions_same_crs_and_falls_back_on_mismatch() {
    let item = json!({
        "properties": {
            "proj:epsg": 32610,
            "proj:transform": [30.0, 0.0, 500000.0, 0.0, -30.0, 4100000.0],
            "proj:shape": [100, 100]
        },
        "assets": {
            "coarse": {
                "proj:transform": [20.0, 0.0, 500000.0, 0.0, -20.0, 4100000.0],
                "proj:shape": [100, 100]
            },
            "fine": {
                "proj:code": "EPSG:32610",
                "proj:transform": [10.0, 0.0, 501000.0, 0.0, -10.0, 4100000.0],
                "proj:shape": [300, 200]
            }
        }
    });
    let readable = vec!["coarse".to_string(), "fine".to_string()];
    let grid = item_proj_grid(&item, &readable).unwrap();
    // Union bounds: x in [500000, 503000], y in [4097000, 4100000], finest res = 10x10
    assert_eq!(grid.bounds, [500000.0, 4097000.0, 503000.0, 4100000.0]);
    assert_eq!(grid.width, 300.0);
    assert_eq!(grid.height, 300.0);

    // Mismatched CRS falls back to item properties grid
    let mixed = json!({
        "properties": {
            "proj:epsg": 32610,
            "proj:transform": [30.0, 0.0, 500000.0, 0.0, -30.0, 4100000.0],
            "proj:shape": [10, 20]
        },
        "assets": {
            "other": {
                "proj:epsg": 32611,
                "proj:transform": [10.0, 0.0, 500000.0, 0.0, -10.0, 4100000.0],
                "proj:shape": [10, 10]
            }
        }
    });
    let fallback = item_proj_grid(&mixed, &["other".to_string()]).unwrap();
    assert_eq!(fallback.width, 20.0);
    assert_eq!(fallback.height, 10.0);

    // Missing item CRS and missing asset CRS -> None
    assert_eq!(item_proj_grid(&json!({"properties": {}}), &[]), None);
}

#[test]
fn edge_points_returns_84_boundary_points() {
    let b = [-10.0, 20.0, 30.0, 60.0];
    let pts = edge_points(b);
    assert_eq!(pts.len(), 84);
    assert!(pts.contains(&(-10.0, 20.0)));
    assert!(pts.contains(&(30.0, 60.0)));
    for (x, y) in pts {
        assert!(
            (x == b[0] || x == b[2]) || (y == b[1] || y == b[3]),
            "point ({x}, {y}) must lie on bbox edge"
        );
    }
}

#[test]
fn route_predicates_and_methods() {
    assert!(asset_math_asked(&pairs(&[(
        "assets",
        "red|expression=b1*2"
    )])));
    assert!(asset_math_asked(&pairs(&[(
        "assets",
        "red|bidx=1|expression=b1+1"
    )])));
    assert!(!asset_math_asked(&pairs(&[("assets", "red|bidx=1")])));
    assert!(!asset_math_asked(&pairs(&[("other", "red|expression=b1")])));

    assert!(item_preview_route(&["preview"]));
    assert!(item_preview_route(&["preview.png"]));
    assert!(item_preview_route(&["preview", "256x256.png"]));
    assert!(!item_preview_route(&["info"]));

    assert!(applies_algorithm(&[
        "tiles",
        "WebMercatorQuad",
        "0",
        "0",
        "0"
    ]));
    assert!(!applies_algorithm(&[
        "tiles",
        "WebMercatorQuad",
        "0",
        "0",
        "0",
        "assets"
    ]));
    assert!(applies_algorithm(&["WebMercatorQuad", "tilejson.json"]));
    assert!(applies_algorithm(&["WMTSCapabilities.xml"]));
    assert!(applies_algorithm(&["feature.png"]));
    assert!(!applies_algorithm(&["info"]));

    assert!(item_applies_algorithm(&["preview.png"]));
    assert!(item_applies_algorithm(&["statistics"]));
    assert!(!item_applies_algorithm(&["point", "0,0"]));

    assert_eq!(item_route_methods(&["statistics"]), Some((true, true)));
    assert_eq!(item_route_methods(&["feature.png"]), Some((false, true)));
    assert_eq!(item_route_methods(&["info"]), Some((true, false)));
    assert_eq!(item_route_methods(&["preview.webp"]), Some((true, false)));
    assert_eq!(
        item_route_methods(&["tiles", "WebMercatorQuad", "0", "0", "0"]),
        Some((true, false))
    );
    assert_eq!(item_route_methods(&["unknown", "x", "y"]), None);

    assert!(item_route_needs_assets(&["info"]));
    assert!(item_route_needs_assets(&[
        "tiles",
        "WebMercatorQuad",
        "0",
        "0",
        "0"
    ]));
    assert!(item_route_needs_assets(&["preview.png"]));
    assert!(item_route_needs_assets(&["feature"]));
    assert!(!item_route_needs_assets(&["assets"]));
    assert!(!item_route_needs_assets(&["renders"]));
    assert!(!item_route_needs_assets(&[]));
}

#[test]
fn item_route_reads_and_query_filtering() {
    assert!(item_route_reads(
        false,
        &["tiles", "WebMercatorQuad", "0", "0", "0"],
        "buffer"
    ));
    assert!(!item_route_reads(
        false,
        &["tiles", "WebMercatorQuad", "0", "0", "0"],
        "width"
    ));
    assert!(item_route_reads(false, &["point", "0,0"], "coord_crs"));
    assert!(!item_route_reads(false, &["point", "0,0"], "dst_crs"));
    assert!(!item_route_reads(
        false,
        &["bbox", "0,0,1,1", "64x64.png"],
        "width"
    ));
    assert!(item_route_reads(false, &["bbox", "0,0,1,1"], "width"));
    assert!(!item_route_reads(false, &["preview.png"], "coord_crs"));
    assert!(item_route_reads(false, &["preview.png"], "width"));
    assert!(item_route_reads(true, &["statistics"], "coord_crs"));
    assert!(!item_route_reads(false, &["statistics"], "coord_crs"));
    assert!(item_route_reads(false, &["preview.png"], "algorithm"));
    assert!(!item_route_reads(
        false,
        &["point", "0,0"],
        "algorithm_params"
    ));

    for (query, want) in [
        (
            "assets=red&pixel_selection=first&items_limit=10&algorithm_params=%7B%7D&rescale=0,1",
            "assets=red&rescale=0,1",
        ),
        (
            "assets=red&pixel_selection=first&items_limit=10&scan_limit=50&time_limit=5&exitwhenfull=false&skipcovered=false&algorithm_params=%7B%7D&rescale=0,255",
            "assets=red&rescale=0,255",
        ),
        (
            "assets=red%7Cexpression=b1*2&pixel_selection=count&items_limit=many&rescale=0,9&scan_limit=-1&algorithm_params={}",
            "assets=red%7Cexpression=b1*2&rescale=0,9",
        ),
        // `algorithm_params` stays while `algorithm` is there to read it.
        (
            "assets=red&algorithm=hillshade&algorithm_params=%7B%7D&skipcovered=true",
            "assets=red&algorithm=hillshade&algorithm_params=%7B%7D",
        ),
        (
            "algorithm=hillshade&algorithm_params=%7B%7D&scan_limit=10",
            "algorithm=hillshade&algorithm_params=%7B%7D",
        ),
        (
            "algorithm=hillshade&algorithm_params={}",
            "algorithm=hillshade&algorithm_params={}",
        ),
    ] {
        assert_eq!(without_search_options(query), want, "{query}");
    }

    let filtered = filter_item_search_query(
        "assets=red&coord_crs=EPSG:4326&width=64&nodata=0&items_limit=5",
        false,
        &["preview.png"],
    );
    assert_eq!(filtered, "assets=red&width=64&nodata=0");
}

#[test]
fn item_self_href_and_mosaic_item_building() {
    let doc = json!({
        "bbox": [-10.0, 20.0, 0.0, 30.0, 40.0, 100.0],
        "links": [
            { "rel": "collection", "href": "https://example.com/c1" },
            { "rel": "self", "href": "https://example.com/c1/items/i1" }
        ],
        "assets": {
            "red": { "href": "red.tif" },
            "thumb": { "href": "thumb.png" }
        }
    });
    assert_eq!(item_self_href(&doc), "https://example.com/c1/items/i1");
    assert_eq!(item_self_href(&json!({})), "");

    let mi = item_mosaic_item(
        "c1",
        "i1",
        &doc,
        &["red".to_string()],
        "https://example.com/c1/items/i1",
    );
    assert_eq!(mi.id, "i1");
    assert_eq!(mi.collection.as_deref(), Some("c1"));
    assert_eq!(mi.bbox, Some([-10.0, 20.0, 30.0, 40.0]));
    assert_eq!(mi.assets.len(), 1);
    assert!(mi.assets.contains_key("red"));
    assert_eq!(
        mi.self_href.as_deref(),
        Some("https://example.com/c1/items/i1")
    );

    let mi_empty_href = item_mosaic_item("c1", "i1", &json!({"bbox": [1.0, 2.0]}), &[], "");
    assert_eq!(mi_empty_href.bbox, None);
    assert_eq!(mi_empty_href.self_href, None);
}

#[test]
fn validate_item_asset_bidx_and_readable_assets() {
    let readable = vec!["red".to_string(), "green".to_string()];

    assert!(validate_item_asset_bidx(&pairs(&[]), &readable).is_ok());
    assert!(
        validate_item_asset_bidx(
            &pairs(&[("assets", "red,green"), ("asset_bidx", "red|1")]),
            &readable
        )
        .is_ok()
    );
    assert!(validate_item_asset_bidx(&pairs(&[("asset_bidx", "green|1,2")]), &readable).is_ok());
    assert!(matches!(
        validate_item_asset_bidx(
            &pairs(&[("assets", "red"), ("asset_bidx", "green|1")]),
            &readable
        ),
        Err(ParamError::BadRequest(msg)) if msg.contains("not in requested assets")
    ));
    assert!(matches!(
        validate_item_asset_bidx(&pairs(&[("asset_bidx", "nir|1")]), &readable),
        Err(ParamError::BadRequest(msg)) if msg.contains("unknown asset 'nir'")
    ));

    assert_eq!(
        validate_item_readable_assets(&[], &readable),
        Err(ParamError::Missing("assets"))
    );
    assert!(validate_item_readable_assets(&["red|bidx=1".to_string()], &readable).is_ok());
    assert!(matches!(
        validate_item_readable_assets(&["nir".to_string()], &readable),
        Err(ParamError::NotFoundMsg(msg)) if msg.contains("'nir'") && msg.contains("'red'")
    ));
}

#[test]
fn parse_preview_zero_dims_and_respelled_headers() {
    assert_eq!(
        parse_preview_zero_dims(&["preview", "0x256.png"], 1024),
        Some((None, Some(256), "preview.png".to_string()))
    );
    assert_eq!(
        parse_preview_zero_dims(&["preview", "512x0.jpg"], 1024),
        Some((Some(512), None, "preview.jpg".to_string()))
    );
    assert_eq!(
        parse_preview_zero_dims(&["preview", "0x0.webp"], 1024),
        Some((None, None, "preview.webp".to_string()))
    );
    assert_eq!(
        parse_preview_zero_dims(&["preview", "256x256.png"], 1024),
        None
    );
    assert_eq!(
        parse_preview_zero_dims(&["preview", "2048x0.png"], 1024),
        None
    );
    assert_eq!(parse_preview_zero_dims(&["bbox", "0x256.png"], 1024), None);

    assert_eq!(
        parse_respelled_headers(
            "-10, 20, 30, 40",
            "<http://www.opengis.net/def/crs/OGC/0/CRS84>"
        ),
        Some(([-10.0, 20.0, 30.0, 40.0], 4326))
    );
    assert_eq!(
        parse_respelled_headers(
            "0,0,1000,2000",
            "<http://www.opengis.net/def/crs/EPSG/0/3857>"
        ),
        Some(([0.0, 0.0, 1000.0, 2000.0], 3857))
    );
    assert_eq!(parse_respelled_headers("0,0,1", "EPSG/0/4326"), None);
    assert_eq!(parse_respelled_headers("0,0,1,2", "unknown-crs"), None);
}

#[test]
fn check_item_asset_options_enforces_route_rules() {
    // Preview and statistics short-circuit to None
    assert_eq!(
        check_item_asset_options(
            &["preview.png"],
            &pairs(&[("assets", "red|expression=b1*2")])
        ),
        Ok(None)
    );
    assert_eq!(
        check_item_asset_options(&["statistics"], &pairs(&[("assets", "red|bidx=1")])),
        Ok(None)
    );
    // |expression= rejected on non-point routes
    assert!(matches!(
        check_item_asset_options(&["info"], &pairs(&[("assets", "red|expression=b1*2")])),
        Err(ParamError::BadRequest(msg)) if msg.contains("expression=")
    ));
    // |expression= allowed on point route and drops |bidx= on that asset
    assert_eq!(
        check_item_asset_options(
            &["point", "0,0"],
            &pairs(&[("assets", "red|bidx=1|expression=b1*2"), ("bidx", "2")])
        ),
        Ok(Some((vec![], vec![2])))
    );
    // Multi-asset |bidx= allowed on info, rejected on tiles
    assert_eq!(
        check_item_asset_options(
            &["info"],
            &pairs(&[("assets", "red|bidx=1"), ("assets", "green|bidx=2")])
        ),
        Ok(Some((
            vec![("red".to_string(), vec![1]), ("green".to_string(), vec![2])],
            vec![]
        )))
    );
    assert!(matches!(
        check_item_asset_options(
            &["tiles", "WebMercatorQuad", "0", "0", "0"],
            &pairs(&[("assets", "red|bidx=1"), ("assets", "green|bidx=2")])
        ),
        Err(ParamError::BadRequest(msg)) if msg.contains("|bidx=")
    ));
}

#[test]
fn fixup_item_json_doc_handles_info_point_and_tilejson() {
    let mut info_doc = json!({
        "red": { "minzoom": 0, "maxzoom": 10, "wgs84_bounds": [0, 0, 1, 1], "dtype": "uint8" }
    });
    fixup_item_json_doc::<()>(
        &["info"],
        None,
        &[],
        &mut info_doc,
        |_, _| Ok(()),
        |_, _, _| unreachable!(),
    )
    .unwrap();
    assert_eq!(info_doc["red"], json!({"dtype": "uint8"}));

    let mut geojson_doc = json!({
        "type": "Feature",
        "properties": { "red": { "minzoom": 1, "dtype": "uint16" } }
    });
    fixup_item_json_doc::<()>(
        &["info.geojson"],
        Some(([-1.0, -2.0, 3.0, 4.0], 2, 12)),
        &[],
        &mut geojson_doc,
        |_, _| Ok(()),
        |_, _, _| unreachable!(),
    )
    .unwrap();
    assert_eq!(geojson_doc["properties"]["red"], json!({"dtype": "uint16"}));
    assert_eq!(geojson_doc["bbox"], json!([-1.0, -2.0, 3.0, 4.0]));
    assert_eq!(geojson_doc["geometry"]["type"], "Polygon");

    let mut pt_doc = json!({
        "values": [10.0, 20.0],
        "band_names": ["red", "nir"],
        "band_descriptions": ["Red", "NIR"]
    });
    fixup_item_json_doc::<()>(
        &["point", "0,0"],
        None,
        &pairs(&[("expression", "(b2-b1)/(b2+b1)")]),
        &mut pt_doc,
        |d, _| {
            assert_eq!(d["band_names"], json!(["b1", "b2"]));
            Ok(())
        },
        |expr, vals, descs| {
            assert_eq!(expr, "(b2-b1)/(b2+b1)");
            assert_eq!(vals.len(), 2);
            assert_eq!(descs, &["Red", "NIR"]);
            Ok((vec![json!(0.333)], vec!["b1".into()], vec![expr.into()]))
        },
    )
    .unwrap();
    assert_eq!(pt_doc["values"], json!([0.333]));
    assert_eq!(pt_doc["band_names"], json!(["b1"]));

    let mut tj = json!({ "minzoom": 5, "maxzoom": 15 });
    fixup_item_json_doc::<()>(
        &["WebMercatorQuad", "tilejson.json"],
        Some(([0.0, 10.0, 20.0, 30.0], 2, 18)),
        &pairs(&[("minzoom", "5")]),
        &mut tj,
        |_, _| Ok(()),
        |_, _, _| unreachable!(),
    )
    .unwrap();
    assert_eq!(tj["bounds"], json!([0.0, 10.0, 20.0, 30.0]));
    assert_eq!(tj["minzoom"], 5); // preserved because query had minzoom
    assert_eq!(tj["maxzoom"], 18); // filled from extent
    assert_eq!(tj["center"], json!([10.0, 20.0, 5]));
}

#[test]
fn is_item_picture_by_asset_detects_delegation_cases() {
    let tile = &["tiles", "WebMercatorQuad", "0", "0", "0.png"];
    assert!(!is_item_picture_by_asset(&["info"], &[],));
    assert!(is_item_picture_by_asset(
        &["tiles", "WebMercatorQuad", "0", "0", "0.npy"],
        &[],
    ));
    assert!(is_item_picture_by_asset(
        &["tiles", "WebMercatorQuad", "0", "0", "0"],
        &pairs(&[("format", "tif")]),
    ));
    assert!(is_item_picture_by_asset(
        tile,
        &pairs(&[("assets", "red|expression=b1*2")]),
    ));
    assert!(is_item_picture_by_asset(
        tile,
        &pairs(&[("assets", "red|bidx=1"), ("assets", "green")]),
    ));
    assert!(!is_item_picture_by_asset(
        tile,
        &pairs(&[("assets", "red|bidx=1")]),
    ));
    assert!(is_item_picture_by_asset(
        &["bbox", "0,0,1,1", "0x128.png"],
        &[],
    ));
}
