//! HTTP metadata document builders (WMTS 1.0.0, TileJSON 3.0.0, and Zarr OGC Tilesets).

use cogzilla_tiler::deps::io::OpenedCog;
use cogzilla_tiler::deps::tms::{ALL_TMS, TmsDef};
use cogzilla_tiler::deps::zarr::ZarrGeo;
use cogzilla_tiler::ortho::{OrthoOptions, cog_tms_zoom_range_with_ortho, resolve_cog_rpc};
use cogzilla_tiler::zarr::zoom_range_for_zarr_geo;
use cogzilla_tiler::{CogBlockStore, TilerContext, TilerError};
use serde_json::{Value, json};

use super::normalize_http_origin;
pub use super::ogc_docs::{
    TileJsonSpec, WmtsCapabilitiesSpec, WmtsLayerSpec, build_tilejson_3,
    build_wmts_capabilities_xml, wmts_media_type,
};
use super::parsing::filter_tile_template_query;

/// Shared parameters for building an OGC WMTS 1.0.0 `WMTSCapabilities.xml` document.
#[derive(Debug, Clone, Copy)]
pub struct WmtsParams<'a> {
    pub host: &'a str,
    pub family: &'a str,
    pub title: &'a str,
    pub bounds: [f64; 4],
    pub tile_format: &'a str,
    pub tile_scale: u32,
    pub tile_query: &'a str,
    pub capabilities_query: &'a str,
    pub use_epsg: bool,
}

/// Build an OGC WMTS 1.0.0 `WMTSCapabilities.xml` document for `/cog`, `/stac`, or `/mosaicjson`
/// advertising a single TileMatrixSet.
pub fn build_wmts_capabilities(
    tms: &str,
    minzoom: u8,
    maxzoom: u8,
    params: &WmtsParams<'_>,
) -> String {
    build_wmts_capabilities_multi(&[(tms, minzoom, maxzoom)], Some(tms), params)
}

/// Build an OGC WMTS 1.0.0 `WMTSCapabilities.xml` document advertising one or more TileMatrixSets.
/// When `explicit_tms` is `None` (root `/{family}/WMTSCapabilities.xml`), advertises a `<Layer>`
/// and `<TileMatrixSet>` for every entry in `tms_entries` (all 13 supported TMSs).
pub fn build_wmts_capabilities_multi(
    tms_entries: &[(&str, u8, u8)],
    explicit_tms: Option<&str>,
    params: &WmtsParams<'_>,
) -> String {
    let WmtsParams {
        host,
        family,
        title,
        bounds,
        tile_format,
        tile_scale,
        tile_query,
        capabilities_query,
        use_epsg,
    } = *params;
    let origin = normalize_http_origin(host);
    let scale_str = if tile_scale > 1 {
        format!("@{tile_scale}x")
    } else {
        String::new()
    };
    let media_type = wmts_media_type(tile_format);
    let q_tile = if tile_query.is_empty() {
        String::new()
    } else {
        format!("?{tile_query}")
    };
    let q_cap = if capabilities_query.is_empty() {
        String::new()
    } else {
        format!("?{capabilities_query}")
    };
    let capabilities_url = if let Some(tms) = explicit_tms {
        format!("{origin}/{family}/{tms}/WMTSCapabilities.xml{q_cap}")
    } else {
        format!("{origin}/{family}/WMTSCapabilities.xml{q_cap}")
    };
    let tile_base = if let Some(tms) = explicit_tms {
        format!("{origin}/{family}/tiles/{tms}")
    } else {
        format!("{origin}/{family}/tiles")
    };
    let multi = explicit_tms.is_none() && tms_entries.len() > 1;

    let layer_titles: Vec<String> = tms_entries
        .iter()
        .map(|&(tms, _, _)| {
            if multi {
                format!("{title}_{tms}")
            } else {
                title.to_string()
            }
        })
        .collect();
    let layers: Vec<WmtsLayerSpec<'_>> = tms_entries
        .iter()
        .zip(&layer_titles)
        .map(|(&(tms, minzoom, maxzoom), layer_title)| WmtsLayerSpec {
            title: layer_title.as_str(),
            identifier: if multi { tms } else { "cogeo" },
            style_id: "default",
            style_title: None,
            bounds,
            tms_id: tms,
            minzoom,
            maxzoom,
            media_type,
            tile_template: format!(
                "{origin}/{family}/tiles/{tms}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}{scale_str}.{tile_format}{q_tile}"
            ),
        })
        .collect();

    build_wmts_capabilities_xml(&WmtsCapabilitiesSpec {
        service_title: title,
        capabilities_url: &capabilities_url,
        tile_base_url: &tile_base,
        tile_scale,
        use_epsg,
        layers: &layers,
    })
}

/// TiTiler-compatible TileJSON 3.0.0 (`/cog/{tms}/tilejson.json`) honouring RPC orthorectification.
pub fn build_tilejson_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    host: &str,
    tms: &str,
    raw_query: &str,
    ortho: &OrthoOptions,
) -> Result<Value, TilerError> {
    let _ = engine.get_or_build_crs_arc(cog)?;
    let full = cog.index.full_res();
    let bounds = if let Some(resolved) = resolve_cog_rpc(cog, ortho)? {
        resolved
            .model
            .wgs84_bounds(full.width, full.height, resolved.base_height)
    } else {
        engine.cached_wgs84_bounds(cog)?
    };
    let (minzoom, maxzoom) = cog_tms_zoom_range_with_ortho(engine, cog, tms, ortho)?;
    let origin = normalize_http_origin(host);
    let tile_url = if raw_query.is_empty() {
        format!("{origin}/cog/tiles/{tms}/{{z}}/{{x}}/{{y}}")
    } else {
        format!("{origin}/cog/tiles/{tms}/{{z}}/{{x}}/{{y}}?{raw_query}")
    };
    let count = full.samples_per_pixel as usize;
    let band_descriptions: Vec<_> = (0..count)
        .map(|i| {
            let bname = format!("b{}", i + 1);
            let desc = cog
                .index
                .band_descriptions
                .get(i)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| bname.clone());
            json!([bname, desc])
        })
        .collect();
    let mut tj = build_tilejson_3(&TileJsonSpec {
        name: Some(&cog.uri),
        version: "1.0.0",
        tiles: vec![tile_url],
        minzoom: i64::from(minzoom),
        maxzoom: i64::from(maxzoom),
        bounds,
    });
    if let Some(obj) = tj.as_object_mut() {
        obj.insert("raster_layers".into(), json!({}));
        obj.insert("band_descriptions".into(), json!(band_descriptions));
        obj.insert("data_type".into(), json!(full.sample_type.numpy_name()));
    }
    Ok(tj)
}

/// Parameters for [`build_stac_zarr_tilejson`].
#[derive(Debug, Clone, Copy)]
pub struct StacZarrTileJsonParams<'a> {
    pub item_id: &'a str,
    pub host: &'a str,
    pub stac_prefix: &'a str,
    pub tms: &'a str,
    pub raw_query: &'a str,
    pub minz: u8,
    pub maxz: u8,
    pub wgs: [f64; 4],
}

/// Build a TileJSON 3.0.0 document for a Zarr asset served under a STAC route prefix.
pub fn build_stac_zarr_tilejson(params: &StacZarrTileJsonParams<'_>) -> Value {
    let StacZarrTileJsonParams {
        item_id,
        host,
        stac_prefix,
        tms,
        raw_query,
        minz,
        maxz,
        wgs,
    } = *params;
    let origin = normalize_http_origin(host);
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    build_tilejson_3(&TileJsonSpec {
        name: Some(item_id),
        version: "1.0.0",
        tiles: vec![format!("{origin}/{stac_prefix}/tiles/{tms}/{{z}}/{{x}}/{{y}}{qs}")],
        minzoom: i64::from(minz),
        maxzoom: i64::from(maxz),
        bounds: wgs,
    })
}

/// Build the OGC Tilesets list JSON for `/zarr/tiles`.
pub fn build_zarr_tileset_list_json(geo: &ZarrGeo, host: &str, raw_query: &str) -> Value {
    let origin = normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tilesets: Vec<Value> = ALL_TMS
        .iter()
        .map(|tms| {
            json!({
                "title": format!("Zarr tileset ({})", tms.id),
                "dataType": "map",
                "crs": tms.crs_uri,
                "tileMatrixSetURI": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", tms.id),
                "boundingBox": {
                    "lowerLeft": [wgs84[0], wgs84[1]],
                    "upperRight": [wgs84[2], wgs84[3]],
                    "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
                },
                "links": [
                    {
                        "href": format!("{origin}/zarr/tiles/{}{qs}", tms.id),
                        "rel": "self",
                        "type": "application/json",
                    },
                    {
                        "href": format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id),
                        "rel": "item",
                        "templated": true,
                    },
                ],
            })
        })
        .collect();
    json!({ "tilesets": tilesets })
}

/// Build an OGC Tileset JSON document for `/zarr/tiles/{tms}`.
pub fn build_zarr_tileset_json(
    tms: &TmsDef,
    geo: &ZarrGeo,
    host: &str,
    raw_query: &str,
) -> Value {
    let origin = normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = zoom_range_for_zarr_geo(tms, geo);
    let limits: Vec<Value> = (minz..=maxz)
        .filter_map(|z| {
            let m = tms.matrix(z)?;
            let (min_col, max_col, min_row, max_row) = tms.tile_limits_for_wgs84_bounds(m, wgs84);
            Some(json!({
                "tileMatrix": m.id,
                "minTileRow": min_row,
                "maxTileRow": max_row,
                "minTileCol": min_col,
                "maxTileCol": max_col,
            }))
        })
        .collect();
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    json!({
        "title": format!("Zarr tileset ({})", tms.id),
        "dataType": "map",
        "crs": tms.crs_uri,
        "tileMatrixSetURI": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", tms.id),
        "tileMatrixSetLimits": limits,
        "boundingBox": {
            "lowerLeft": [wgs84[0], wgs84[1]],
            "upperRight": [wgs84[2], wgs84[3]],
            "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
        },
        "links": [
            {
                "href": format!("{origin}/zarr/tiles/{}{qs}", tms.id),
                "rel": "self",
                "type": "application/json",
            },
            {
                "href": format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id),
                "rel": "item",
                "templated": true,
            },
        ],
    })
}

/// Build a TileJSON 3.0 document for `/zarr/{tms}/tilejson.json`.
pub fn build_zarr_tilejson(
    tms: &TmsDef,
    geo: &ZarrGeo,
    var_name: &str,
    host: &str,
    raw_query: &str,
) -> Value {
    let origin = normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = zoom_range_for_zarr_geo(tms, geo);
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tile_url = format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id);
    build_tilejson_3(&TileJsonSpec {
        name: Some(var_name),
        version: "1.0.0",
        tiles: vec![tile_url],
        minzoom: i64::from(minz),
        maxzoom: i64::from(maxz),
        bounds: wgs84,
    })
}

/// Options for [`build_zarr_wmts_xml`].
#[derive(Debug, Clone, Copy)]
pub struct ZarrWmtsOptions<'a> {
    pub host: &'a str,
    pub raw_query: &'a str,
    pub tile_format: &'a str,
    pub tile_scale: u32,
    pub use_epsg: bool,
}

/// Build a WMTS 1.0.0 Capabilities XML document for `/zarr/{tms}/WMTSCapabilities.xml`.
pub fn build_zarr_wmts_xml(
    tms: &TmsDef,
    geo: &ZarrGeo,
    var_name: &str,
    opts: &ZarrWmtsOptions<'_>,
) -> String {
    let ZarrWmtsOptions {
        host,
        raw_query,
        tile_format,
        tile_scale,
        use_epsg,
    } = *opts;
    let origin = normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = zoom_range_for_zarr_geo(tms, geo);
    let eff_fmt = if tile_format.is_empty() {
        "png"
    } else {
        tile_format
    };
    let scale = tile_scale.clamp(1, 4);
    let scale_str = if scale > 1 {
        format!("@{scale}x")
    } else {
        String::new()
    };
    let tile_q = filter_tile_template_query(raw_query);
    let q_tile = if tile_q.is_empty() {
        String::new()
    } else {
        format!("?{tile_q}")
    };
    let q_cap = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let capabilities_url = format!("{origin}/zarr/{}/WMTSCapabilities.xml{q_cap}", tms.id);
    let tile_base_url = format!("{origin}/zarr/tiles/{}", tms.id);
    let tile_template = format!(
        "{origin}/zarr/tiles/{}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}{scale_str}.{eff_fmt}{q_tile}",
        tms.id
    );
    let layer = WmtsLayerSpec {
        title: var_name,
        identifier: var_name,
        style_id: "default",
        style_title: None,
        bounds: wgs84,
        tms_id: tms.id,
        minzoom: minz,
        maxzoom: maxz,
        media_type: wmts_media_type(eff_fmt),
        tile_template,
    };
    build_wmts_capabilities_xml(&WmtsCapabilitiesSpec {
        service_title: var_name,
        capabilities_url: &capabilities_url,
        tile_base_url: &tile_base_url,
        tile_scale: scale,
        use_epsg,
        layers: &[layer],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_tiler::deps::proj::CrsModel;
    use cogzilla_tiler::deps::raster::Affine2D;
    use cogzilla_tiler::deps::tms::lookup_tms;
    use cogzilla_tiler::deps::zarr::{ZarrCrs, ZarrGrid};

    fn sample_zarr_geo() -> ZarrGeo {
        ZarrGeo {
            crs: ZarrCrs {
                model: CrsModel::Geographic,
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
        let with_q = build_stac_zarr_tilejson(&StacZarrTileJsonParams {
            item_id: "item-1",
            host: "https://api.example.com/",
            stac_prefix: "stac",
            tms: "WebMercatorQuad",
            raw_query: "url=https://s/item.json&assets=data",
            minz: 1,
            maxz: 9,
            wgs: [-10.0, 40.0, 10.0, 50.0],
        });
        assert_eq!(with_q["tilejson"], "3.0.0");
        assert_eq!(with_q["name"], "item-1");
        assert_eq!(with_q["minzoom"], 1);
        assert_eq!(with_q["maxzoom"], 9);
        assert_eq!(with_q["bounds"], json!([-10.0, 40.0, 10.0, 50.0]));
        assert_eq!(
            with_q["tiles"][0],
            "https://api.example.com/stac/tiles/WebMercatorQuad/{z}/{x}/{y}?url=https://s/item.json&assets=data"
        );

        let no_q = build_stac_zarr_tilejson(&StacZarrTileJsonParams {
            item_id: "item-2",
            host: "localhost:8080",
            stac_prefix: "collections/c1/items/i2",
            tms: "WorldCRS84Quad",
            raw_query: "",
            minz: 0,
            maxz: 5,
            wgs: [0.0, 0.0, 10.0, 10.0],
        });
        assert_eq!(
            no_q["tiles"][0],
            "http://localhost:8080/collections/c1/items/i2/tiles/WorldCRS84Quad/{z}/{x}/{y}"
        );
    }

    #[test]
    fn build_zarr_tileset_list_and_single_tileset_json() {
        let geo = sample_zarr_geo();
        let list = build_zarr_tileset_list_json(&geo, "https://zarr.example.com", "url=s3://b/z&variable=t2m");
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
        assert_eq!(tilesets[0]["links"][1]["templated"], true);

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

        let tj = build_zarr_tilejson(tms, &geo, "temperature", "https://zarr.example.com/", "variable=temperature");
        assert_eq!(tj["tilejson"], "3.0.0");
        assert_eq!(tj["name"], "temperature");
        assert_eq!(
            tj["tiles"][0],
            "https://zarr.example.com/zarr/tiles/WebMercatorQuad/{z}/{x}/{y}?variable=temperature"
        );

        let xml = build_zarr_wmts_xml(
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
        );
        // Empty tile_format defaults to png; tile_scale 8 clamps to 4 (@4x)
        assert!(xml.contains("image/png"));
        assert!(xml.contains("@4x.png"));
        assert!(xml.contains("/zarr/WebMercatorQuad/WMTSCapabilities.xml?url=s3://b/z&amp;variable=temperature&amp;tile_format=png&amp;tile_scale=8"));
        // Tile template strips WMTS-only tile_format/tile_scale params via filter_tile_template_query
        assert!(xml.contains("/zarr/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}@4x.png?url=s3://b/z&amp;variable=temperature\""));

        let xml_min_scale = build_zarr_wmts_xml(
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
        );
        assert!(xml_min_scale.contains(
            r#"<ResourceURL format="image/webp" resourceType="tile" template="http://localhost:8000/zarr/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}.webp"/>"#
        ));
    }
}
