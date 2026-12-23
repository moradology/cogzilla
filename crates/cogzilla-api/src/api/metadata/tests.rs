use super::*;
use cogzilla_tiler::Affine2D;
use cogzilla_tiler::CrsModel;
use cogzilla_tms::lookup_tms;
use cogzilla_zarr::{ZarrCrs, ZarrGrid};

fn sample_zarr_geo() -> ZarrGeo {
    ZarrGeo {
        crs: ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".into(),
        },
        grid: ZarrGrid::Regular(Affine2D::from_gdal([-10.0, 0.25, 0.0, 50.0, 0.0, -0.25])),
        width: 80,
        height: 40,
        bounds: [-10.0, 40.0, 10.0, 50.0],
        x_dim: "lon".into(),
        y_dim: "lat".into(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    }
}

#[test]
fn build_wmts_capabilities_single_tms_with_scale_and_queries() {
    let params = WmtsParams {
        host: "tiles.example.com/",
        family: "cog",
        title: "My COG",
        bounds: [-10.0, 40.0, 10.0, 50.0],
        tile_format: "png",
        tile_scale: 2,
        tile_query: "url=s3://b/a.tif&rescale=0,100",
        capabilities_query: "url=s3://b/a.tif&tile_scale=2",
        use_epsg: false,
        layer_identifier: None,
    };
    let xml = build_wmts_capabilities("WebMercatorQuad", 2, 12, &params);
    assert!(xml.contains("http://tiles.example.com/cog/WebMercatorQuad/WMTSCapabilities.xml?url=s3://b/a.tif&amp;tile_scale=2"));
    assert!(xml.contains(
        r#"<ResourceURL format="image/png" resourceType="tile" template="http://tiles.example.com/cog/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}@2x.png?url=s3://b/a.tif&amp;rescale=0,100"/>"#
    ));
    assert!(xml.contains("<ows:Identifier>cogeo</ows:Identifier>"));
    assert!(xml.contains("<ows:Title>My COG</ows:Title>"));
}

#[test]
fn build_wmts_capabilities_multi_advertises_root_and_per_tms_layers() {
    let params = WmtsParams {
        host: "https://tiles.example.com",
        family: "stac",
        title: "Scene",
        bounds: [-5.0, 35.0, 5.0, 45.0],
        tile_format: "jpeg",
        tile_scale: 1,
        tile_query: "",
        capabilities_query: "",
        use_epsg: true,
        layer_identifier: None,
    };
    let xml = build_wmts_capabilities_multi(
        &[("WebMercatorQuad", 0, 8), ("WorldCRS84Quad", 0, 6)],
        None,
        &params,
    );
    assert!(xml.contains("https://tiles.example.com/stac/WMTSCapabilities.xml"));
    assert!(xml.contains("<ows:Title>Scene_WebMercatorQuad</ows:Title>"));
    assert!(xml.contains("<ows:Title>Scene_WorldCRS84Quad</ows:Title>"));
    assert!(xml.contains("<ows:Identifier>WebMercatorQuad</ows:Identifier>"));
    assert!(xml.contains("<ows:Identifier>WorldCRS84Quad</ows:Identifier>"));
    assert!(xml.contains(
        r#"<ResourceURL format="image/jpeg" resourceType="tile" template="https://tiles.example.com/stac/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}.jpeg"/>"#
    ));
    assert!(xml.contains(
        r#"<ResourceURL format="image/jpeg" resourceType="tile" template="https://tiles.example.com/stac/tiles/WorldCRS84Quad/{TileMatrix}/{TileCol}/{TileRow}.jpeg"/>"#
    ));
}

#[test]
fn build_stac_zarr_tilejson_formats_url_with_and_without_query() {
    let with_q = build_tilejson_3(stac_zarr_tilejson_spec(&StacZarrTileJsonParams {
        item_id: "item-1",
        host: "https://api.example.com/",
        stac_prefix: "stac",
        tms: "WebMercatorQuad",
        raw_query: "url=https://s/item.json&assets=data",
        minz: 1,
        maxz: 9,
        wgs: [-10.0, 40.0, 10.0, 50.0],
    }));
    assert_eq!(with_q["tilejson"], "3.0.0");
    assert_eq!(with_q["name"], "item-1");
    assert_eq!(with_q["minzoom"], 1);
    assert_eq!(with_q["maxzoom"], 9);
    assert_eq!(with_q["bounds"], json!([-10.0, 40.0, 10.0, 50.0]));
    assert_eq!(
        with_q["tiles"][0],
        "https://api.example.com/stac/tiles/WebMercatorQuad/{z}/{x}/{y}?url=https://s/item.json&assets=data"
    );

    let no_q = build_tilejson_3(stac_zarr_tilejson_spec(&StacZarrTileJsonParams {
        item_id: "item-2",
        host: "localhost:8080",
        stac_prefix: "collections/c1/items/i2",
        tms: "WorldCRS84Quad",
        raw_query: "",
        minz: 0,
        maxz: 5,
        wgs: [0.0, 0.0, 10.0, 10.0],
    }));
    assert_eq!(
        no_q["tiles"][0],
        "http://localhost:8080/collections/c1/items/i2/tiles/WorldCRS84Quad/{z}/{x}/{y}"
    );
}

#[test]
fn build_zarr_tileset_list_and_single_tileset_json() {
    let geo = sample_zarr_geo();
    let list = build_zarr_tileset_list_json(
        &geo,
        "https://zarr.example.com",
        "url=s3://b/z&variable=t2m",
    );
    let tilesets = list["tilesets"].as_array().unwrap();
    assert_eq!(tilesets.len(), ALL_TMS.len());
    assert_eq!(tilesets[0]["dataType"], "map");
    assert_eq!(
        tilesets[0]["boundingBox"]["crs"],
        "http://www.opengis.net/def/crs/OGC/1.3/CRS84"
    );
    assert!(
        tilesets[0]["links"][0]["href"]
            .as_str()
            .unwrap()
            .ends_with("?url=s3://b/z&variable=t2m")
    );
    assert_eq!(tilesets[0]["links"][2]["templated"], true);

    let tms = lookup_tms("WebMercatorQuad").unwrap();
    let single = build_zarr_tileset_json(tms, &geo, "https://zarr.example.com", "");
    assert_eq!(single["title"], "Zarr tileset (WebMercatorQuad)");
    assert_eq!(
        single["tileMatrixSetURI"],
        "http://www.opengis.net/def/tilematrixset/OGC/1.0/WebMercatorQuad"
    );
    let limits = single["tileMatrixSetLimits"].as_array().unwrap();
    assert!(!limits.is_empty());
    assert_eq!(
        single["links"][0]["href"],
        "https://zarr.example.com/zarr/tiles/WebMercatorQuad"
    );
}

#[test]
fn build_zarr_tilejson_and_wmts_xml_honor_defaults_clamping_and_query_filtering() {
    let geo = sample_zarr_geo();
    let tms = lookup_tms("WebMercatorQuad").unwrap();

    let tj = build_zarr_tilejson(
        tms,
        &geo,
        "temperature",
        "https://zarr.example.com/",
        "variable=temperature",
    );
    assert_eq!(tj["tilejson"], "3.0.0");
    assert_eq!(tj["name"], "temperature");
    assert_eq!(
        tj["tiles"][0],
        "https://zarr.example.com/zarr/tiles/WebMercatorQuad/{z}/{x}/{y}?variable=temperature"
    );

    let xml = build_zarr_wmts_xml_with_zoom(
        tms,
        &geo,
        "temperature",
        &ZarrWmtsOptions {
            host: "https://zarr.example.com",
            raw_query: "url=s3://b/z&variable=temperature&tile_format=png&tile_scale=8",
            tile_format: "",
            tile_scale: 8,
            use_epsg: false,
        },
        None,
        None,
    );
    // Empty tile_format defaults to png; tile_scale 8 clamps to 4 (@4x); identifier uses var_name
    assert!(xml.contains("<ows:Identifier>temperature</ows:Identifier>"));
    assert!(xml.contains("image/png"));
    assert!(xml.contains("@4x.png"));
    assert!(xml.contains("/zarr/WebMercatorQuad/WMTSCapabilities.xml?url=s3://b/z&amp;variable=temperature&amp;tile_format=png&amp;tile_scale=8"));
    // Tile template strips WMTS-only tile_format/tile_scale params via filter_tile_template_query
    assert!(xml.contains("/zarr/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}@4x.png?url=s3://b/z&amp;variable=temperature\""));

    let xml_min_scale = build_zarr_wmts_xml_with_zoom(
        tms,
        &geo,
        "temp",
        &ZarrWmtsOptions {
            host: "localhost:8000",
            raw_query: "",
            tile_format: "webp",
            tile_scale: 0,
            use_epsg: true,
        },
        None,
        None,
    );
    assert!(xml_min_scale.contains(
        r#"<ResourceURL format="image/webp" resourceType="tile" template="http://localhost:8000/zarr/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}.webp"/>"#
    ));
}
