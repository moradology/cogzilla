//! Shared OGC Tileset, `TileMatrixSetLimits`, WMTS 1.0.0 Capabilities XML, and TileJSON 3.0.0
//! document builders.
//!
//! Centralizes TMS zoom clamping, antimeridian-aware `TileMatrixSetLimits`, tile size
//! scaling, media types, OGC Tileset serialization, and XML escaping so downstream metadata
//! producers share one consistent implementation.

use cogzilla_tiler::deps::raster::text::{python_float, xml_escape};
use cogzilla_tiler::deps::tms::{TileMatrixDef, TmsDef, lookup_tms};
use serde_json::{Map, Value, json};

pub(crate) const CRS84_URI: &str = "http://www.opengis.net/def/crs/OGC/1.3/CRS84";
pub(crate) const TILING_SCHEME_REL: &str =
    "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme";

/// Specification for an OGC API Tiles tileset document.
#[derive(Debug, Clone)]
pub(crate) struct OgcTilesetSpec<'a> {
    pub title: String,
    pub crs: &'a str,
    pub bounds: [f64; 4],
    pub bbox_crs: &'a str,
    pub id: Option<&'a str>,
    pub tile_matrix_set_id: Option<&'a str>,
    pub tile_matrix_set_uri: Option<String>,
    pub access_constraints: Option<&'a str>,
    pub limits: Option<Vec<Value>>,
    pub links: Vec<Value>,
}

/// Serialize one `tileMatrixSetLimits` entry from `(min_col, max_col, min_row, max_row)`.
pub(crate) fn tile_matrix_limit_json(
    matrix_id: &str,
    (min_col, max_col, min_row, max_row): (u64, u64, u64, u64),
) -> Value {
    json!({
        "tileMatrix": matrix_id,
        "minTileRow": min_row,
        "maxTileRow": max_row,
        "minTileCol": min_col,
        "maxTileCol": max_col,
    })
}

/// Compute and serialize one `tileMatrixSetLimits` entry for `matrix` over WGS84 `bounds`.
pub(crate) fn tile_matrix_limits_json(
    tms: &TmsDef,
    matrix: &TileMatrixDef,
    bounds: [f64; 4],
) -> Value {
    tile_matrix_limit_json(matrix.id, tms.tile_limits_for_wgs84_bounds(matrix, bounds))
}

/// Build an OGC API Tiles tileset JSON object from [`OgcTilesetSpec`].
pub(crate) fn build_ogc_tileset_doc(spec: OgcTilesetSpec<'_>) -> Value {
    let mut out = Map::new();
    out.insert("title".into(), json!(spec.title));
    if let Some(id) = spec.id {
        out.insert("id".into(), json!(id));
    }
    if let Some(tms_id) = spec.tile_matrix_set_id {
        out.insert("tileMatrixSetId".into(), json!(tms_id));
    }
    if let Some(uri) = spec.tile_matrix_set_uri {
        out.insert("tileMatrixSetURI".into(), json!(uri));
    }
    out.insert("dataType".into(), json!("map"));
    out.insert("crs".into(), json!(spec.crs));
    if let Some(ac) = spec.access_constraints {
        out.insert("accessConstraints".into(), json!(ac));
    }
    let [w, s, e, n] = spec.bounds;
    out.insert(
        "boundingBox".into(),
        json!({
            "lowerLeft": [w, s],
            "upperRight": [e, n],
            "crs": spec.bbox_crs,
        }),
    );
    if let Some(limits) = spec.limits {
        out.insert("tileMatrixSetLimits".into(), Value::Array(limits));
    }
    out.insert("links".into(), Value::Array(spec.links));
    Value::Object(out)
}

/// Wrap tileset entries in an OGC API Tiles `{"tilesets": [...]}` envelope.
pub(crate) fn build_ogc_tilesets_list_doc(entries: impl IntoIterator<Item = Value>) -> Value {
    json!({ "tilesets": entries.into_iter().collect::<Vec<_>>() })
}

/// Canonical MIME media type for WMTS `<Format>` and `<ResourceURL format="...">`.
pub fn wmts_media_type(tile_format: &str) -> &'static str {
    match tile_format.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "tif" | "tiff" => "image/tiff; application=geotiff",
        "npy" => "application/x-binary",
        "f32" | "bin" | "raw" => "application/octet-stream",
        _ => "image/png",
    }
}

/// Specification for a TileJSON 3.0.0 document.
#[derive(Debug, Clone)]
pub struct TileJsonSpec<'a> {
    pub name: Option<&'a str>,
    pub version: &'a str,
    pub tiles: Vec<String>,
    pub minzoom: i64,
    pub maxzoom: i64,
    pub bounds: [f64; 4],
}

/// Build a canonical TileJSON 3.0.0 JSON object.
pub fn build_tilejson_3(spec: &TileJsonSpec<'_>) -> Value {
    let mut out = Map::new();
    out.insert("tilejson".into(), json!("3.0.0"));
    if let Some(name) = spec.name {
        out.insert("name".into(), json!(name));
    }
    out.insert("version".into(), json!(spec.version));
    out.insert("scheme".into(), json!("xyz"));
    out.insert("tiles".into(), json!(spec.tiles));
    out.insert("minzoom".into(), json!(spec.minzoom));
    out.insert("maxzoom".into(), json!(spec.maxzoom));
    out.insert("bounds".into(), json!(spec.bounds));
    out.insert(
        "center".into(),
        json!([
            0.5 * (spec.bounds[0] + spec.bounds[2]),
            0.5 * (spec.bounds[1] + spec.bounds[3]),
            spec.minzoom,
        ]),
    );
    Value::Object(out)
}

/// Description of one `<Layer>` entry in a WMTS 1.0.0 `WMTSCapabilities.xml` document.
#[derive(Debug, Clone)]
pub struct WmtsLayerSpec<'a> {
    pub title: &'a str,
    pub identifier: &'a str,
    pub style_id: &'a str,
    pub style_title: Option<&'a str>,
    pub bounds: [f64; 4],
    pub tms_id: &'a str,
    pub minzoom: u8,
    pub maxzoom: u8,
    pub media_type: &'a str,
    pub tile_template: String,
}

/// Full specification for an OGC WMTS 1.0.0 `WMTSCapabilities.xml` document.
#[derive(Debug, Clone)]
pub struct WmtsCapabilitiesSpec<'a> {
    pub service_title: &'a str,
    pub capabilities_url: &'a str,
    pub tile_base_url: &'a str,
    pub tile_scale: u32,
    pub use_epsg: bool,
    pub layers: &'a [WmtsLayerSpec<'a>],
}

fn tms_zoom_bounds(tms_def: &TmsDef) -> (u8, u8) {
    let min_z = tms_def
        .matrices
        .iter()
        .filter_map(|m| m.id.parse::<u8>().ok())
        .min()
        .unwrap_or(0);
    let max_z = tms_def
        .matrices
        .iter()
        .filter_map(|m| m.id.parse::<u8>().ok())
        .max()
        .unwrap_or(0);
    (min_z, max_z)
}

/// Render a standards-compliant OGC WMTS 1.0.0 `WMTSCapabilities.xml` document.
///
/// Handles XML escaping for all dynamic strings, antimeridian-crossing `WGS84BoundingBox`
/// limits via [`TmsDef::tile_limits_for_wgs84_bounds`], TMS-defined tile dimensions and axis
/// order, `tile_scale` scaling, and `use_epsg` CRS formatting.
pub fn build_wmts_capabilities_xml(spec: &WmtsCapabilitiesSpec<'_>) -> String {
    let service_title_esc = xml_escape(spec.service_title);
    let capabilities_url_esc = xml_escape(spec.capabilities_url);
    let tile_base_esc = xml_escape(spec.tile_base_url);
    let scale = spec.tile_scale.clamp(1, 4);

    let mut layers_xml = String::new();
    let mut tms_ranges: Vec<(&'static TmsDef, String, u8, u8)> = Vec::new();

    for layer in spec.layers {
        let Some(tms_def) =
            lookup_tms(layer.tms_id).or_else(|| lookup_tms("WebMercatorQuad"))
        else {
            continue;
        };
        let (min_tms_z, max_tms_z) = tms_zoom_bounds(tms_def);
        let eff_minz = layer.minzoom.clamp(min_tms_z, max_tms_z);
        let eff_maxz = layer.maxzoom.clamp(eff_minz, max_tms_z);

        if let Some(entry) = tms_ranges.iter_mut().find(|(def, id, _, _)| {
            def.id == tms_def.id && id == layer.tms_id
        }) {
            entry.2 = entry.2.min(eff_minz);
            entry.3 = entry.3.max(eff_maxz);
        } else {
            tms_ranges.push((tms_def, layer.tms_id.to_string(), eff_minz, eff_maxz));
        }

        let mut limits_xml = String::new();
        for m in tms_def.matrices {
            if let Ok(z) = m.id.parse::<u8>()
                && (eff_minz..=eff_maxz).contains(&z)
            {
                let (min_col, max_col, min_row, max_row) =
                    tms_def.tile_limits_for_wgs84_bounds(m, layer.bounds);
                limits_xml.push_str(&format!(
                    "                    <TileMatrixLimits>\n\
                     \x20                       <TileMatrix>{}</TileMatrix>\n\
                     \x20                       <MinTileRow>{min_row}</MinTileRow>\n\
                     \x20                       <MaxTileRow>{max_row}</MaxTileRow>\n\
                     \x20                       <MinTileCol>{min_col}</MinTileCol>\n\
                     \x20                       <MaxTileCol>{max_col}</MaxTileCol>\n\
                     \x20                   </TileMatrixLimits>\n",
                    m.id
                ));
            }
        }

        let title_esc = xml_escape(layer.title);
        let id_esc = xml_escape(layer.identifier);
        let style_id_esc = xml_escape(layer.style_id);
        let style_title_line = match layer.style_title {
            Some(st) => format!(
                "                <ows:Title>{}</ows:Title>\n",
                xml_escape(st)
            ),
            None => String::new(),
        };
        let tms_esc = xml_escape(layer.tms_id);
        let media_esc = xml_escape(layer.media_type);
        let template_esc = xml_escape(&layer.tile_template);
        let [w, s, e, n] = layer.bounds;

        layers_xml.push_str(&format!(
            "        <Layer>\n\
             \x20           <ows:Title>{title_esc}</ows:Title>\n\
             \x20           <ows:Identifier>{id_esc}</ows:Identifier>\n\
             \x20           <ows:WGS84BoundingBox crs=\"urn:ogc:def:crs:OGC:2:84\">\n\
             \x20               <ows:LowerCorner>{} {}</ows:LowerCorner>\n\
             \x20               <ows:UpperCorner>{} {}</ows:UpperCorner>\n\
             \x20           </ows:WGS84BoundingBox>\n\
             \x20           <Style isDefault=\"true\">\n\
             {style_title_line}\x20               <ows:Identifier>{style_id_esc}</ows:Identifier>\n\
             \x20           </Style>\n\
             \x20           <Format>{media_esc}</Format>\n\
             \x20           <TileMatrixSetLink>\n\
             \x20               <TileMatrixSet>{tms_esc}</TileMatrixSet>\n\
             \x20               <TileMatrixSetLimits>\n\
             {limits_xml}\x20               </TileMatrixSetLimits>\n\
             \x20           </TileMatrixSetLink>\n\
             \x20           <ResourceURL format=\"{media_esc}\" resourceType=\"tile\" template=\"{template_esc}\"/>\n\
             \x20       </Layer>\n",
            python_float(w),
            python_float(s),
            python_float(e),
            python_float(n),
        ));
    }

    let mut tms_sets_xml = String::new();
    for (tms_def, tms_id, eff_minz, eff_maxz) in &tms_ranges {
        let tms_esc = xml_escape(tms_id);
        let crs_urn = if spec.use_epsg {
            format!("EPSG:{}", tms_def.epsg)
        } else {
            tms_def.crs_uri.to_string()
        };
        let mut matrices_xml = String::new();
        for m in tms_def.matrices {
            if let Ok(z) = m.id.parse::<u8>()
                && (*eff_minz..=*eff_maxz).contains(&z)
            {
                let (tl0, tl1) = if tms_def.invert_axis {
                    (m.origin_y, m.origin_x)
                } else {
                    (m.origin_x, m.origin_y)
                };
                let tw = m.tile_width * scale;
                let th = m.tile_height * scale;
                let scale_denom = m.scale_denominator / (scale as f64);
                matrices_xml.push_str(&format!(
                    "            <TileMatrix>\n\
                     \x20               <ows:Identifier>{}</ows:Identifier>\n\
                     \x20               <ScaleDenominator>{scale_denom:.6}</ScaleDenominator>\n\
                     \x20               <TopLeftCorner>{tl0} {tl1}</TopLeftCorner>\n\
                     \x20               <TileWidth>{tw}</TileWidth>\n\
                     \x20               <TileHeight>{th}</TileHeight>\n\
                     \x20               <MatrixWidth>{}</MatrixWidth>\n\
                     \x20               <MatrixHeight>{}</MatrixHeight>\n\
                     \x20           </TileMatrix>\n",
                    m.id, m.matrix_width, m.matrix_height
                ));
            }
        }
        tms_sets_xml.push_str(&format!(
            "        <TileMatrixSet>\n\
             \x20           <ows:Title>{tms_esc}</ows:Title>\n\
             \x20           <ows:Identifier>{tms_esc}</ows:Identifier>\n\
             \x20           <ows:SupportedCRS>{crs_urn}</ows:SupportedCRS>\n\
             {matrices_xml}        </TileMatrixSet>\n"
        ));
    }

    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<Capabilities xmlns="http://www.opengis.net/wmts/1.0"
    xmlns:ows="http://www.opengis.net/ows/1.1"
    xmlns:xlink="http://www.w3.org/1999/xlink"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
    xmlns:gml="http://www.opengis.net/gml"
    xsi:schemaLocation="http://www.opengis.net/wmts/1.0 http://schemas.opengis.net/wmts/1.0/wmtsGetCapabilities_response.xsd"
    version="1.0.0">
    <ows:ServiceIdentification>
        <ows:Title>{service_title_esc}</ows:Title>
        <ows:ServiceType>OGC WMTS</ows:ServiceType>
        <ows:ServiceTypeVersion>1.0.0</ows:ServiceTypeVersion>
    </ows:ServiceIdentification>
    <ows:OperationsMetadata>
        <ows:Operation name="GetCapabilities">
            <ows:DCP>
                <ows:HTTP>
                    <ows:Get xlink:href="{capabilities_url_esc}">
                        <ows:Constraint name="GetEncoding">
                            <ows:AllowedValues>
                                <ows:Value>RESTful</ows:Value>
                            </ows:AllowedValues>
                        </ows:Constraint>
                    </ows:Get>
                </ows:HTTP>
            </ows:DCP>
        </ows:Operation>
        <ows:Operation name="GetTile">
            <ows:DCP>
                <ows:HTTP>
                    <ows:Get xlink:href="{tile_base_esc}">
                        <ows:Constraint name="GetEncoding">
                            <ows:AllowedValues>
                                <ows:Value>RESTful</ows:Value>
                            </ows:AllowedValues>
                        </ows:Constraint>
                    </ows:Get>
                </ows:HTTP>
            </ows:DCP>
        </ows:Operation>
    </ows:OperationsMetadata>
    <Contents>
{layers_xml}{tms_sets_xml}    </Contents>
    <ServiceMetadataURL xlink:href="{capabilities_url_esc}"/>
</Capabilities>
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_type_normalizes_jpeg() {
        assert_eq!(wmts_media_type("jpg"), "image/jpeg");
        assert_eq!(wmts_media_type("JPEG"), "image/jpeg");
        assert_eq!(wmts_media_type("webp"), "image/webp");
        assert_eq!(wmts_media_type("tif"), "image/tiff; application=geotiff");
        assert_eq!(wmts_media_type("png"), "image/png");
    }

    #[test]
    fn wmts_builder_escapes_and_handles_antimeridian() {
        let layer = WmtsLayerSpec {
            title: "Temp <A&B>",
            identifier: "temp&1",
            style_id: "default",
            style_title: None,
            bounds: [170.0, -10.0, -170.0, 10.0],
            tms_id: "WebMercatorQuad",
            minzoom: 1,
            maxzoom: 2,
            media_type: wmts_media_type("jpg"),
            tile_template: "http://host/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}.jpg?a=1&b=2".into(),
        };
        let xml = build_wmts_capabilities_xml(&WmtsCapabilitiesSpec {
            service_title: "Svc & Co",
            capabilities_url: "http://host/WMTSCapabilities.xml?a=1&b=2",
            tile_base_url: "http://host/tiles/WebMercatorQuad",
            tile_scale: 2,
            use_epsg: true,
            layers: &[layer],
        });
        assert!(xml.contains("<ows:Title>Temp &lt;A&amp;B&gt;</ows:Title>"));
        assert!(xml.contains("<ows:Identifier>temp&amp;1</ows:Identifier>"));
        assert!(xml.contains("<Format>image/jpeg</Format>"));
        assert!(xml.contains("<TileWidth>512</TileWidth>"));
        assert!(xml.contains("<ows:SupportedCRS>EPSG:3857</ows:SupportedCRS>"));
        // Antimeridian at z=1 spans both columns 0..=1.
        assert!(xml.contains("<MinTileCol>0</MinTileCol>"));
        assert!(xml.contains("<MaxTileCol>1</MaxTileCol>"));
        assert_eq!(xml.matches("<TileMatrix>").count(), 4); // 2 in limits + 2 defs
    }

    #[test]
    fn tilejson_3_builder_emits_spec_fields() {
        let tj = build_tilejson_3(&TileJsonSpec {
            name: Some("layer"),
            version: "1.0.0",
            tiles: vec!["http://host/tiles/{z}/{x}/{y}".into()],
            minzoom: 2,
            maxzoom: 10,
            bounds: [10.0, 20.0, 30.0, 40.0],
        });
        assert_eq!(tj["tilejson"], "3.0.0");
        assert_eq!(tj["name"], "layer");
        assert_eq!(tj["center"], json!([20.0, 30.0, 2]));
    }

    #[test]
    fn media_type_all_variants_and_metadata_edge_cases() {
        assert_eq!(wmts_media_type("tiff"), "image/tiff; application=geotiff");
        assert_eq!(wmts_media_type("npy"), "application/x-binary");
        assert_eq!(wmts_media_type("f32"), "application/octet-stream");
        assert_eq!(wmts_media_type("bin"), "application/octet-stream");
        assert_eq!(wmts_media_type("raw"), "application/octet-stream");
        assert_eq!(wmts_media_type("unknown"), "image/png");

        // TileJSON omits "name" when None
        let tj_anon = build_tilejson_3(&TileJsonSpec {
            name: None,
            version: "2.0.0",
            tiles: vec!["http://host/{z}/{x}/{y}.png".into()],
            minzoom: 0,
            maxzoom: 5,
            bounds: [-180.0, -85.0, 180.0, 85.0],
        });
        assert!(tj_anon.get("name").is_none());
        assert_eq!(tj_anon["scheme"], "xyz");

        // WMTS with use_epsg=false, style_title=Some, clamped tile_scale=0 -> 1, and inverted-axis TMS
        let laea_layer = WmtsLayerSpec {
            title: "Europe",
            identifier: "eu",
            style_id: "default",
            style_title: Some("Default <Style>"),
            bounds: [-10.0, 35.0, 30.0, 65.0],
            tms_id: "EuropeanETRS89_LAEAQuad",
            minzoom: 0,
            maxzoom: 1,
            media_type: wmts_media_type("png"),
            tile_template: "http://host/tiles/eu/{TileMatrix}/{TileCol}/{TileRow}.png".into(),
        };
        let xml = build_wmts_capabilities_xml(&WmtsCapabilitiesSpec {
            service_title: "EU Service",
            capabilities_url: "http://host/wmts",
            tile_base_url: "http://host/tiles",
            tile_scale: 0, // clamped to 1
            use_epsg: false,
            layers: &[laea_layer],
        });
        assert!(xml.contains("<ows:Title>Default &lt;Style&gt;</ows:Title>"));
        assert!(xml.contains("<TileWidth>256</TileWidth>"));
        assert!(xml.contains("http://www.opengis.net/def/crs/EPSG/0/3035"));
        // Verify inverted-axis TopLeftCorner emits (origin_y, origin_x) instead of (origin_x, origin_y).
        let laea_m0 = TmsDef::by_id("EuropeanETRS89_LAEAQuad")
            .unwrap()
            .matrix(0)
            .unwrap();
        assert!(
            xml.contains(&format!(
                "<TopLeftCorner>{} {}</TopLeftCorner>",
                laea_m0.origin_y, laea_m0.origin_x
            )),
            "inverted-axis TMS must emit (origin_y, origin_x) in TopLeftCorner"
        );
    }

    #[test]
    fn ogc_tileset_doc_omits_none_fields_and_preserves_empty_limits() {
        let minimal = build_ogc_tileset_doc(OgcTilesetSpec {
            title: "T".into(),
            crs: "http://example/crs",
            bounds: [-10.0, 20.0, 30.0, 40.0],
            bbox_crs: CRS84_URI,
            id: None,
            tile_matrix_set_id: None,
            tile_matrix_set_uri: None,
            access_constraints: None,
            limits: None,
            links: vec![],
        });
        for absent in ["id", "tileMatrixSetId", "tileMatrixSetURI", "accessConstraints", "tileMatrixSetLimits"] {
            assert!(minimal.get(absent).is_none(), "unexpected {absent}");
        }

        let with_empty_limits = build_ogc_tileset_doc(OgcTilesetSpec {
            title: "T".into(),
            crs: "http://example/crs",
            bounds: [-10.0, 20.0, 30.0, 40.0],
            bbox_crs: CRS84_URI,
            id: Some("T"),
            tile_matrix_set_id: Some("T"),
            tile_matrix_set_uri: Some("http://example/tms/T".into()),
            access_constraints: Some("unclassified"),
            limits: Some(vec![]),
            links: vec![],
        });
        assert_eq!(with_empty_limits["tileMatrixSetLimits"], json!([]));
        assert_eq!((&with_empty_limits["id"], &with_empty_limits["tileMatrixSetId"]), (&json!("T"), &json!("T")));
    }
}
