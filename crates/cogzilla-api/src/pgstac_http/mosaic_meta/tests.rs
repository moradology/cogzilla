use std::collections::BTreeMap;

use super::*;

#[test]
fn remote_pgstac_item_rejects_local_file_asset_href() {
    let remote_evil = MosaicItem {
        id: "evil".into(),
        collection: None,
        bbox: None,
        assets: BTreeMap::from([(
            "visual".into(),
            serde_json::json!({ "href": "file:///data/private.tif" }),
        )]),
        self_href: Some("https://stac.example/collections/c/items/evil".into()),
    };
    let err = resolve_asset_hrefs(&remote_evil, ["visual"]).unwrap_err();
    assert!(matches!(err, ParamError::Forbidden(_)), "{err:?}");

    // Local/no-self item referencing a local file continues to work.
    let local_item = MosaicItem {
        id: "local".into(),
        collection: None,
        bbox: None,
        assets: BTreeMap::from([(
            "visual".into(),
            serde_json::json!({ "href": "file:///data/local.tif" }),
        )]),
        self_href: None,
    };
    assert_eq!(
        resolve_asset_hrefs(&local_item, ["visual"]).unwrap(),
        vec!["file:///data/local.tif"]
    );

    // Remote item referencing a remote asset succeeds.
    let remote_ok = MosaicItem {
        id: "ok".into(),
        collection: None,
        bbox: None,
        assets: BTreeMap::from([(
            "visual".into(),
            serde_json::json!({ "href": "https://cdn.example/ok.tif" }),
        )]),
        self_href: Some("https://stac.example/collections/c/items/ok".into()),
    };
    assert_eq!(
        resolve_asset_hrefs(&remote_ok, ["visual"]).unwrap(),
        vec!["https://cdn.example/ok.tif"]
    );
}

#[test]
fn validate_item_path_errors_is_message_invariant() {
    let errs = vec![QueryParseError::invalid_value(
        "dst_crs",
        "completely reworded crs error without prefix",
    )];
    let err = validate_item_path_errors(
        false,
        &["bbox", "0,0,1,1.png"],
        &[("dst_crs".into(), "bogus".into())],
        &errs,
        |_| true,
        |_| None,
        |s| s.to_string(),
    )
    .unwrap();
    assert!(matches!(
        err,
        ParamError::Invalid { loc: "query", name: "dst_crs", ref msg } if msg.contains("CRS")
    ));
}

#[test]
fn pgstac_tileset_detail_and_list_wire_parity() {
    let pairs = vec![("assets".into(), "red".into()), ("f".into(), "json".into())];
    let bounds = [-10.0, 20.0, 30.0, 40.0];
    let lim = json!({"tileMatrix": "0", "minTileRow": 0, "maxTileRow": 0, "minTileCol": 0, "maxTileCol": 0});
    let detail = build_tileset_doc(
        "https://h",
        "/searches/s1",
        "WebMercatorQuad",
        "http://www.opengis.net/def/crs/EPSG/0/3857",
        vec![lim.clone()],
        bounds,
        &pairs,
    );
    assert_eq!(
        detail,
        json!({
            "title": "tileset tiled using WebMercatorQuad TileMatrixSet",
            "dataType": "map",
            "crs": "http://www.opengis.net/def/crs/EPSG/0/3857",
            "links": [
                { "href": "https://h/searches/s1/tiles/WebMercatorQuad", "rel": "self", "type": "application/json", "title": "Tileset tiled using WebMercatorQuad TileMatrixSet" },
                { "href": "https://h/searches/s1/tiles/WebMercatorQuad/%7Bz%7D/%7Bx%7D/%7By%7D?assets=red", "rel": "tile", "templated": true, "title": "Templated link for retrieving Raster tiles" },
                { "href": "https://h/tileMatrixSets/WebMercatorQuad", "rel": "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme", "type": "application/json", "title": "Definition of 'WebMercatorQuad' tileMatrixSet" },
                { "href": "https://h/searches/s1/WebMercatorQuad/map.html?assets=red", "rel": "data", "type": "text/html", "title": "Map viewer for 'WebMercatorQuad' tileMatrixSet" }
            ],
            "tileMatrixSetLimits": [lim],
            "boundingBox": { "lowerLeft": [-10.0, 20.0], "upperRight": [30.0, 40.0], "crs": "http://www.opengis.net/def/crs/EPSG/0/4326" },
            "accessConstraints": "unclassified"
        })
    );

    let list = build_tilesets_doc(
        "https://h",
        "/searches/s1",
        [(
            "WebMercatorQuad",
            "http://www.opengis.net/def/crs/EPSG/0/3857",
        )],
        bounds,
        &pairs,
    );
    assert_eq!(
        list,
        json!({
            "tilesets": [{
                "title": "tileset tiled using WebMercatorQuad TileMatrixSet",
                "dataType": "map",
                "crs": "http://www.opengis.net/def/crs/EPSG/0/3857",
                "links": [
                    { "href": "https://h/searches/s1/tiles/WebMercatorQuad?assets=red", "rel": "self", "type": "application/json", "title": "Tileset tiled using WebMercatorQuad TileMatrixSet" },
                    { "href": "https://h/searches/s1/tiles/WebMercatorQuad/%7Bz%7D/%7Bx%7D/%7By%7D?assets=red", "rel": "tile", "title": "Templated link for retrieving Raster tiles" },
                    { "href": "https://h/tileMatrixSets/WebMercatorQuad", "rel": "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme", "type": "application/json", "title": "Definition of 'WebMercatorQuad' tileMatrixSet" }
                ],
                "boundingBox": { "lowerLeft": [-10.0, 20.0], "upperRight": [30.0, 40.0], "crs": "http://www.opengis.net/def/crs/EPSG/0/4326" },
                "accessConstraints": "unclassified"
            }]
        })
    );
}
