//! Shared OGC Tileset, `TileMatrixSetLimits`, WMTS 1.0.0 Capabilities XML, and TileJSON 3.0.0
//! document builders.
//!
//! Centralizes TMS zoom clamping, antimeridian-aware `TileMatrixSetLimits`, tile size
//! scaling, media types, OGC Tileset serialization, and XML escaping so downstream metadata
//! producers share one consistent implementation.

use cogzilla_tiler::text::{python_float, xml_escape};
use cogzilla_tiler::{ResolvedMatrix, TmsDef, lookup_tms};
use serde_json::{Map, Value, json};

pub(crate) const CRS84_URI: &str = "http://www.opengis.net/def/crs/OGC/1.3/CRS84";
pub(crate) const TILING_SCHEME_REL: &str = "http://www.opengis.net/def/rel/ogc/1.0/tiling-scheme";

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
pub(crate) fn tile_matrix_limits_json(matrix: ResolvedMatrix<'_>, bounds: [f64; 4]) -> Value {
    tile_matrix_limit_json(matrix.id, matrix.tile_limits_for_wgs84_bounds(bounds))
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
    super::representation::media_type(&tile_format.to_ascii_lowercase())
        .unwrap_or(super::representation::PNG.media_type)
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
    /// Explicit center, including zoom. Defaults to the bounds midpoint at minzoom.
    pub center: Option<[f64; 3]>,
    /// Additional source-specific metadata fields.
    pub extras: Vec<(&'a str, Value)>,
}

/// Build a canonical TileJSON 3.0.0 JSON object.
pub fn build_tilejson_3(spec: TileJsonSpec<'_>) -> Value {
    let mut out: Map<_, _> = spec
        .extras
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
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
    let center = match spec.center {
        Some(center) => json!(center),
        None => {
            let center_lon = if spec.bounds[0] > spec.bounds[2] {
                let mid = 0.5 * (spec.bounds[0] + spec.bounds[2] + 360.0);
                if mid > 180.0 { mid - 360.0 } else { mid }
            } else {
                0.5 * (spec.bounds[0] + spec.bounds[2])
            };
            json!([
                center_lon,
                0.5 * (spec.bounds[1] + spec.bounds[3]),
                spec.minzoom,
            ])
        }
    };
    out.insert("center".into(), center);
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

pub(crate) fn tms_zoom_bounds(tms_def: &TmsDef) -> (u8, u8) {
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
/// limits via [`ResolvedMatrix::tile_limits_for_wgs84_bounds`], TMS-defined tile dimensions and axis
/// order, `tile_scale` scaling, and `use_epsg` CRS formatting.
pub fn build_wmts_capabilities_xml(spec: &WmtsCapabilitiesSpec<'_>) -> String {
    build_wmts_xml_with_size(spec, None)
}

pub(super) fn build_wmts_xml_with_size(
    spec: &WmtsCapabilitiesSpec<'_>,
    tile_size: Option<u32>,
) -> String {
    let service_title_esc = xml_escape(spec.service_title);
    let capabilities_url_esc = xml_escape(spec.capabilities_url);
    let tile_base_esc = xml_escape(spec.tile_base_url);
    let scale = spec.tile_scale.clamp(1, 4);

    let mut layers_xml = String::new();
    let mut tms_ranges: Vec<(&'static TmsDef, String, u8, u8)> = Vec::new();

    for layer in spec.layers {
        let Some(tms_def) = lookup_tms(layer.tms_id).or_else(|| lookup_tms("WebMercatorQuad"))
        else {
            continue;
        };
        let (min_tms_z, max_tms_z) = tms_zoom_bounds(tms_def);
        let eff_minz = layer.minzoom.clamp(min_tms_z, max_tms_z);
        let eff_maxz = layer.maxzoom.clamp(eff_minz, max_tms_z);

        if let Some(entry) = tms_ranges
            .iter_mut()
            .find(|(def, id, _, _)| def.id == tms_def.id && id == layer.tms_id)
        {
            entry.2 = entry.2.min(eff_minz);
            entry.3 = entry.3.max(eff_maxz);
        } else {
            tms_ranges.push((tms_def, layer.tms_id.to_string(), eff_minz, eff_maxz));
        }

        let mut limits_xml = String::new();
        for m in tms_def.resolved_matrices() {
            if let Ok(z) = m.id.parse::<u8>()
                && (eff_minz..=eff_maxz).contains(&z)
            {
                let (min_col, max_col, min_row, max_row) =
                    m.tile_limits_for_wgs84_bounds(layer.bounds);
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
        let (crs_urn, invert_axis) = if spec.use_epsg {
            // CRS84 is longitude-first, but its EPSG equivalent is latitude-first.
            (
                format!("EPSG:{}", tms_def.epsg),
                tms_def.epsg == 4326 || tms_def.invert_axis,
            )
        } else {
            (tms_def.crs_uri.to_string(), tms_def.invert_axis)
        };
        let mut matrices_xml = String::new();
        for m in tms_def.resolved_matrices() {
            if let Ok(z) = m.id.parse::<u8>()
                && (*eff_minz..=*eff_maxz).contains(&z)
            {
                let (tl0, tl1) = if invert_axis {
                    (m.origin_y, m.origin_x)
                } else {
                    (m.origin_x, m.origin_y)
                };
                let tw = tile_size.unwrap_or(m.tile_width * scale);
                let th = tile_size.unwrap_or(m.tile_height * scale);
                let scale_denom = m.scale_denominator / (f64::from(tw) / f64::from(m.tile_width));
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
mod tests;
