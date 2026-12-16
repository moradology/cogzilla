//! OGC WMS 1.1.1 / 1.3.0 capabilities XML builders, version negotiation and format parser.

use cogzilla_tiler::OutputFormat;

use super::parsing::query_key;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::output::select::parse_ext_format_with_quality;

/// Strip WMS protocol parameters (case-insensitively) from a query string so `OnlineResource`
/// in `GetCapabilities` retains only dataset/rendering parameters (e.g. `url`, `bidx`, `rescale`)
/// and ends with `?` or `&` per OGC WMS 1.3.0 §6.3.3.
pub fn wms_online_resource(host: &str, raw_query: &str) -> String {
    wms_online_resource_at(host, "/cog/wms", raw_query)
}

/// [`wms_online_resource`] for the WMS endpoint at `path` (e.g. `/mosaic/{name}/wms`).
pub fn wms_online_resource_at(host: &str, path: &str, raw_query: &str) -> String {
    let base_url = format!("{}{path}", super::normalize_http_origin(host));
    let kept = wms_dataset_query(raw_query);
    if kept.is_empty() {
        format!("{base_url}?")
    } else {
        format!("{base_url}?{kept}&")
    }
}

/// The pairs of `raw_query` that are not WMS protocol parameters, joined with `&`: the dataset
/// and rendering parameters (e.g. `url`, `bidx`, `rescale`).
pub fn wms_dataset_query(raw_query: &str) -> String {
    const WMS_STRIP: &[&str] = &[
        "service",
        "request",
        "version",
        "wmtver",
        "layers",
        "styles",
        "crs",
        "srs",
        "bbox",
        "width",
        "height",
        "format",
        "f",
        "transparent",
        "bgcolor",
        "exceptions",
        "time",
        "elevation",
        "query_layers",
        "info_format",
        "feature_count",
        "i",
        "j",
        "x",
        "y",
        "updatesequence",
        "minzoom",
        "maxzoom",
        "tile_format",
        "tile_scale",
        "use_epsg",
        "zooms",
    ];
    let kept: Vec<&str> = raw_query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .filter(|pair| {
            let k = pair.split_once('=').map_or(*pair, |(k, _)| k);
            let kl = query_key(k).to_ascii_lowercase();
            !WMS_STRIP.contains(&kl.as_str())
        })
        .collect();
    kept.join("&")
}

/// The WMS versions `GetCapabilities` can answer in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WmsVersion {
    V1_1_1,
    V1_3_0,
}

/// The version a `GetCapabilities` response is written in, by the negotiation rules of
/// OGC WMS 1.3.0 §6.2.4 (the same as WMS 1.1.1 §6.1.4): no `VERSION` gets the highest
/// supported version, a supported one gets itself, an unknown one gets the highest supported
/// version below it, and one below every supported version gets the lowest. A `VERSION` that
/// is not dot-separated integers has no place in that order and is an error.
pub fn negotiate_wms_version(requested: Option<&str>) -> Result<WmsVersion, TilerError> {
    let Some(raw) = requested.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(WmsVersion::V1_3_0);
    };
    let mut parts = [0u32; 3];
    for (at, part) in raw.split('.').enumerate() {
        match part.parse::<u32>() {
            Ok(n) if at < 3 => parts[at] = n,
            _ => {
                return Err(TilerError::BadRequest(format!(
                    "invalid WMS VERSION '{raw}' (supported versions: 1.1.1, 1.3.0)"
                )));
            }
        }
    }
    Ok(if parts >= [1, 3, 0] {
        WmsVersion::V1_3_0
    } else {
        WmsVersion::V1_1_1
    })
}

/// A dataset's own CRS as a WMS layer CRS: its EPSG code, the dataset's extent in it as
/// `[min_x, min_y, max_x, max_y]` (east or longitude first), and whether WMS 1.3.0 takes its
/// coordinates latitude first, as `GetMap` does for a geographic `EPSG` CRS.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WmsNativeCrs {
    pub epsg: u16,
    pub bounds: [f64; 4],
    pub latitude_first: bool,
}

/// The reference systems the layer offers in `version`, as `build_wms_capabilities` lists
/// them in `<CRS>` (1.3.0) or `<SRS>` (1.1.1) and as `GetMap` and `GetFeatureInfo` accept
/// them, in this order: `CRS:84` (1.3.0 only; WMS 1.1.1 has no such name), `EPSG:4326`,
/// `EPSG:3857`, the dataset's own, and the reference system of each TileMatrixSet the server
/// ships, each once. Every one is named `EPSG:<code>`, the form WMS uses (1.3.0 §6.7.3.3),
/// whatever URI or URN the TileMatrixSet definition stores.
///
/// A TileMatrixSet's reference system need not contain the layer: a UTM zone or a polar
/// stereographic grid is listed for a dataset far from it. The standard foresees a request
/// outside a reference system's range and has it answered with empty content (1.3.0
/// §7.3.3.6: "If the Bounding Box values are not defined for the given CRS ... the server
/// should return empty content for areas outside the valid range of the CRS"), which is
/// what `GetMap` returns there.
pub fn wms_layer_crs(native: Option<WmsNativeCrs>, version: WmsVersion) -> Vec<String> {
    let mut codes: Vec<u16> = vec![4326, 3857];
    codes.extend(native.map(|c| c.epsg));
    codes.extend(
        cogzilla_tiler::ALL_TMS
            .iter()
            .filter_map(|tms| u16::try_from(tms.epsg).ok()),
    );
    let mut offered = Vec::with_capacity(codes.len() + 1);
    if version == WmsVersion::V1_3_0 {
        offered.push("CRS:84".to_string());
    }
    for (at, code) in codes.iter().enumerate() {
        if !codes[..at].contains(code) {
            offered.push(format!("EPSG:{code}"));
        }
    }
    offered
}

/// Whether WMS 1.3.0 takes the coordinates of projected `EPSG:<epsg>` northing first. "The
/// order in which ordinates in each pair are listed shall be as defined by the Layer CRS; x
/// corresponds to the first axis in the Layer CRS and y to the second." (WMS 1.3.0 §6.7.4)
/// The locked pure-proj tables omit axis order. Use the first axis name, since
/// polar grids can have both axes pointing north or both pointing south.
/// Regenerate from PROJ's proj.db (EPSG v12.029), merging consecutive codes:
/// ```sql
/// SELECT p.code FROM projected_crs p JOIN axis a
/// USING (coordinate_system_auth_name, coordinate_system_code)
/// WHERE p.auth_name = 'EPSG' AND a.coordinate_system_order = 1
/// AND a.name = 'Northing' ORDER BY p.code
/// ```
pub fn wms_projected_crs_is_northing_first(epsg: u16) -> bool {
    matches!(
        epsg,
        2036 | 2044..=2045 | 2081..=2083 | 2085..=2086 | 2091..=2093 | 2096..=2098 | 2105..=2132
            | 2166..=2180 | 2193 | 2199..=2200 | 2206..=2212 | 2218 | 2221 | 2296..=2307
            | 2319..=2549 | 2551..=2735 | 2738..=2758 | 2935..=2941 | 2953 | 3006..=3030
            | 3034..=3035 | 3038..=3051 | 3058..=3059 | 3068 | 3114..=3118 | 3120 | 3126..=3140
            | 3144..=3147 | 3150..=3152 | 3173 | 3300..=3301 | 3328..=3335 | 3346 | 3350..=3352
            | 3366 | 3386..=3390 | 3396..=3399 | 3407 | 3414 | 3416 | 3764 | 3788..=3791 | 3793
            | 3795..=3796 | 3833..=3852 | 3854 | 3873..=3885 | 3907..=3911 | 4026 | 4037..=4038
            | 4417 | 4434 | 4491..=4554 | 4568..=4589 | 4652..=4656 | 4766..=4800 | 4812 | 4822
            | 4839 | 4855..=4880 | 5048 | 5105..=5130 | 5167..=5188 | 5253..=5259 | 5269..=5275
            | 5343..=5349 | 5367 | 5479..=5482 | 5518..=5520 | 5562..=5583 | 5588 | 5632..=5639
            | 5651..=5653 | 6244..=6275 | 6362 | 6372 | 6381..=6387 | 6669..=6687 | 6707..=6709
            | 6870 | 6875..=6876 | 6962 | 7799..=7801 | 7825..=7831 | 8433 | 8441 | 9039..=9040
            | 9221..=9222 | 9249..=9250 | 9252 | 9254 | 9271..=9273 | 9284..=9285 | 9377 | 9498
            | 9821 | 9831..=9841 | 9851..=9865 | 9895 | 10286 | 10288 | 10290 | 10306 | 10329
            | 10833 | 10836..=10837 | 10979..=10980 | 11012..=11019 | 11114..=11118
            | 20004..=20032 | 20064..=20092 | 20904..=20932 | 21004..=21032 | 21207..=21264
            | 21307..=21364 | 21413..=21423 | 21453..=21463 | 21473..=21483 | 21896..=21899
            | 22171..=22177 | 22181..=22187 | 22191..=22197 | 22240 | 23301..=23333 | 25884
            | 27205..=27232 | 27391..=27398 | 27492 | 28402..=28432 | 28462..=28492
            | 29701..=29702 | 30161..=30179 | 30800 | 31251..=31259 | 31275..=31279
            | 31281..=31290 | 31466..=31469 | 31700 | 32661 | 32761
    )
}

/// Build the OGC WMS `GetCapabilities` document for a COG dataset: `WMS_Capabilities` for
/// 1.3.0, `WMT_MS_Capabilities` for 1.1.1. `bounds` is the WGS84 extent; `native` adds the
/// dataset's own CRS with its bounding box (WMS 1.3.0 §7.2.4.6.8).
pub fn build_wms_capabilities(
    host: &str,
    raw_query: &str,
    bounds: [f64; 4],
    native: Option<WmsNativeCrs>,
    version: WmsVersion,
) -> String {
    let layer = WmsLayer {
        path: "/cog/wms",
        name: WMS_COG_LAYER,
        title: "Cloud Optimized GeoTIFF",
        service: "COG",
    };
    build_wms_layer_capabilities(&layer, host, raw_query, bounds, native, version)
}

/// Where a WMS service is and what its one layer is called.
#[derive(Debug, Clone, Copy)]
pub struct WmsLayer<'a> {
    /// Request path of the WMS endpoint, e.g. `/stac/wms`.
    pub path: &'a str,
    pub name: &'a str,
    pub title: &'a str,
    /// The route family, as the service title names it (`COG`, `STAC`, ...).
    pub service: &'a str,
}

/// [`build_wms_capabilities`] for the service and layer `layer`.
pub fn build_wms_layer_capabilities(
    layer: &WmsLayer<'_>,
    host: &str,
    raw_query: &str,
    bounds: [f64; 4],
    native: Option<WmsNativeCrs>,
    version: WmsVersion,
) -> String {
    let (layer_name, service) = (
        cogzilla_tiler::metadata::xml_escape(layer.name),
        layer.service,
    );
    let layer_title = cogzilla_tiler::metadata::xml_escape(layer.title);
    let bounds = if bounds.iter().all(|v| v.is_finite()) {
        bounds
    } else {
        [-180.0, -90.0, 180.0, 90.0]
    };
    let online_href = wms_online_resource_at(host, layer.path, raw_query);
    let href_esc = cogzilla_tiler::metadata::xml_escape(&online_href);
    let [w, s, e, n] = bounds;
    let [mw, ms, me, mn] = cogzilla_tiler::wgs84_bbox_to_3857(bounds);
    let native = native.filter(|c| c.epsg != 4326 && c.epsg != 3857);
    let info_formats: String = WMS_INFO_FORMATS
        .iter()
        .map(|format| format!("        <Format>{format}</Format>\n"))
        .collect();
    let avif_fmt = if cfg!(feature = "avif-encode") {
        "        <Format>image/avif</Format>\n"
    } else {
        ""
    };
    let jxl_fmt = if cogzilla_tiler::JXL_ENCODE_ENABLED {
        "        <Format>image/jxl</Format>\n"
    } else {
        ""
    };
    let element = if version == WmsVersion::V1_1_1 {
        "SRS"
    } else {
        "CRS"
    };
    let crs_lines: String = wms_layer_crs(native, version)
        .iter()
        .map(|crs| format!("      <{element}>{crs}</{element}>\n"))
        .collect();
    if version == WmsVersion::V1_1_1 {
        // WMS 1.1.1 has no CRS:84, and every bounding box is east or longitude first (§6.5.5.1).
        let native_bbox = match native {
            Some(WmsNativeCrs {
                epsg,
                bounds: [x0, y0, x1, y1],
                ..
            }) => {
                format!(
                    "      <BoundingBox SRS=\"EPSG:{epsg}\" minx=\"{x0}\" miny=\"{y0}\" maxx=\"{x1}\" maxy=\"{y1}\"/>\n"
                )
            }
            None => String::new(),
        };
        return format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE WMT_MS_Capabilities SYSTEM "http://schemas.opengis.net/wms/1.1.1/capabilities_1_1_1.dtd">
<WMT_MS_Capabilities version="1.1.1">
  <Service>
    <Name>OGC:WMS</Name>
    <Title>cogzilla {service} WMS</Title>
    <OnlineResource xmlns:xlink="http://www.w3.org/1999/xlink" xlink:type="simple" xlink:href="{href_esc}"/>
  </Service>
  <Capability>
    <Request>
      <GetCapabilities>
        <Format>application/vnd.ogc.wms_xml</Format>
        <DCPType><HTTP><Get><OnlineResource xmlns:xlink="http://www.w3.org/1999/xlink" xlink:type="simple" xlink:href="{href_esc}"/></Get></HTTP></DCPType>
      </GetCapabilities>
      <GetMap>
        <Format>image/png</Format>
        <Format>image/jpeg</Format>
        <Format>image/webp</Format>
{avif_fmt}{jxl_fmt}        <Format>image/tiff</Format>
        <DCPType><HTTP><Get><OnlineResource xmlns:xlink="http://www.w3.org/1999/xlink" xlink:type="simple" xlink:href="{href_esc}"/></Get></HTTP></DCPType>
      </GetMap>
      <GetFeatureInfo>
{info_formats}        <DCPType><HTTP><Get><OnlineResource xmlns:xlink="http://www.w3.org/1999/xlink" xlink:type="simple" xlink:href="{href_esc}"/></Get></HTTP></DCPType>
      </GetFeatureInfo>
    </Request>
    <Exception>
      <Format>application/vnd.ogc.se_xml</Format>
    </Exception>
    <Layer queryable="1">
      <Name>{layer_name}</Name>
      <Title>{layer_title}</Title>
{crs_lines}      <LatLonBoundingBox minx="{w}" miny="{s}" maxx="{e}" maxy="{n}"/>
      <BoundingBox SRS="EPSG:4326" minx="{w}" miny="{s}" maxx="{e}" maxy="{n}"/>
      <BoundingBox SRS="EPSG:3857" minx="{mw}" miny="{ms}" maxx="{me}" maxy="{mn}"/>
{native_bbox}    </Layer>
  </Capability>
</WMT_MS_Capabilities>"#
        );
    }
    // WMS 1.3.0 §6.7.4: x is the first axis of the layer CRS and y the second.
    let native_bbox = match native {
        Some(WmsNativeCrs {
            epsg,
            bounds: [x0, y0, x1, y1],
            latitude_first,
        }) => {
            let [minx, miny, maxx, maxy] = if latitude_first {
                [y0, x0, y1, x1]
            } else {
                [x0, y0, x1, y1]
            };
            format!(
                "      <BoundingBox CRS=\"EPSG:{epsg}\" minx=\"{minx}\" miny=\"{miny}\" maxx=\"{maxx}\" maxy=\"{maxy}\"/>\n"
            )
        }
        None => String::new(),
    };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<WMS_Capabilities version="1.3.0" xmlns="http://www.opengis.net/wms" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.opengis.net/wms http://schemas.opengis.net/wms/1.3.0/capabilities_1_3_0.xsd">
  <Service>
    <Name>WMS</Name>
    <Title>cogzilla {service} WMS</Title>
    <OnlineResource xlink:type="simple" xlink:href="{href_esc}"/>
    <MaxWidth>4096</MaxWidth>
    <MaxHeight>4096</MaxHeight>
  </Service>
  <Capability>
    <Request>
      <GetCapabilities>
        <Format>text/xml</Format>
        <Format>application/xml</Format>
        <DCPType><HTTP><Get><OnlineResource xlink:type="simple" xlink:href="{href_esc}"/></Get></HTTP></DCPType>
      </GetCapabilities>
      <GetMap>
        <Format>image/png</Format>
        <Format>image/jpeg</Format>
        <Format>image/webp</Format>
{avif_fmt}{jxl_fmt}        <Format>image/tiff</Format>
        <DCPType><HTTP><Get><OnlineResource xlink:type="simple" xlink:href="{href_esc}"/></Get></HTTP></DCPType>
      </GetMap>
      <GetFeatureInfo>
{info_formats}        <DCPType><HTTP><Get><OnlineResource xlink:type="simple" xlink:href="{href_esc}"/></Get></HTTP></DCPType>
      </GetFeatureInfo>
    </Request>
    <Exception>
      <Format>XML</Format>
    </Exception>
    <Layer queryable="1">
      <Name>{layer_name}</Name>
      <Title>{layer_title}</Title>
{crs_lines}      <EX_GeographicBoundingBox>
        <westBoundLongitude>{w}</westBoundLongitude>
        <eastBoundLongitude>{e}</eastBoundLongitude>
        <southBoundLatitude>{s}</southBoundLatitude>
        <northBoundLatitude>{n}</northBoundLatitude>
      </EX_GeographicBoundingBox>
      <BoundingBox CRS="CRS:84" minx="{w}" miny="{s}" maxx="{e}" maxy="{n}"/>
      <BoundingBox CRS="EPSG:4326" minx="{s}" miny="{w}" maxx="{n}" maxy="{e}"/>
      <BoundingBox CRS="EPSG:3857" minx="{mw}" miny="{ms}" maxx="{me}" maxy="{mn}"/>
{native_bbox}    </Layer>
  </Capability>
</WMS_Capabilities>"#
    )
}

/// The formats `GetFeatureInfo` answers in, as `<GetFeatureInfo><Format>` lists them: the one
/// TiTiler's WMS advertises first (the default of a 1.1.1 request), then plain text and
/// GeoJSON.
pub const WMS_INFO_FORMATS: &[&str] = &[
    "text/html",
    "text/plain",
    "application/json",
    "application/geo+json",
];

/// The single layer name advertised by `GET /cog/wms` `GetCapabilities`.
pub const WMS_COG_LAYER: &str = "cog";

/// Validate the OGC WMS `GetMap` `LAYERS` parameter against the advertised `cog` layer.
///
/// Per OGC WMS 1.3.0 §7.3.3.3, `LAYERS` is a mandatory comma-separated list of one or more
/// valid layer names; any missing, empty, or unknown name (including inside a comma-separated
/// list) returns an error message suitable for a `LayerNotDefined` service exception.
pub fn validate_wms_layers(raw: Option<&str>) -> Result<(), String> {
    validate_wms_layer_names(raw, WMS_COG_LAYER)
}

/// [`validate_wms_layers`] for a service whose one layer is named `layer`.
pub fn validate_wms_layer_names(raw: Option<&str>, layer: &str) -> Result<(), String> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Err(format!(
            "WMS GetMap requires LAYERS (available layer: {layer})"
        ));
    };
    for name in raw.split(',').map(str::trim) {
        if name != layer {
            return Err(format!(
                "unknown WMS layer '{name}' (available layer: {layer})"
            ));
        }
    }
    Ok(())
}

/// Build an OGC WMS `ServiceExceptionReport` XML document and its MIME content type.
pub fn build_wms_service_exception(
    code: Option<&str>,
    message: &str,
    version: WmsVersion,
) -> (String, &'static str) {
    let code_attr = code.map_or(String::new(), |c| {
        format!(" code=\"{}\"", cogzilla_tiler::metadata::xml_escape(c))
    });
    let msg_esc = cogzilla_tiler::metadata::xml_escape(message);
    match version {
        WmsVersion::V1_1_1 => (
            format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE ServiceExceptionReport SYSTEM "http://schemas.opengis.net/wms/1.1.1/exception_1_1_1.dtd">
<ServiceExceptionReport version="1.1.1">
  <ServiceException{code_attr}>{msg_esc}</ServiceException>
</ServiceExceptionReport>"#
            ),
            "application/vnd.ogc.se_xml",
        ),
        WmsVersion::V1_3_0 => (
            format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<ServiceExceptionReport version="1.3.0" xmlns="http://www.opengis.net/ogc" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.opengis.net/ogc http://schemas.opengis.net/wms/1.3.0/exceptions_1_3_0.xsd">
  <ServiceException{code_attr}>{msg_esc}</ServiceException>
</ServiceExceptionReport>"#
            ),
            "text/xml",
        ),
    }
}

/// Parse an OGC WMS `FORMAT` parameter (`image/png`, `image/jpeg`, `image/webp`, `image/tiff`,
/// or short extensions) into `(OutputFormat, content_type)`.
pub fn parse_wms_format(
    raw: Option<&str>,
    webp_quality: Option<f32>,
    jpeg_quality: u8,
) -> Result<(OutputFormat, &'static str), TilerError> {
    parse_wms_format_with_quality(raw, webp_quality, jpeg_quality, None, false)
}

pub fn parse_wms_format_with_quality(
    raw: Option<&str>,
    webp_quality: Option<f32>,
    jpeg_quality: u8,
    jxl_quality: Option<f32>,
    quality_lossless: bool,
) -> Result<(OutputFormat, &'static str), TilerError> {
    let norm = raw.map(|s| s.split(';').next().unwrap_or(s).trim().to_ascii_lowercase());
    let ext = match norm.as_deref() {
        None | Some("") | Some("image/png") | Some("png") => "png",
        Some("image/jpeg") | Some("image/jpg") | Some("jpeg") | Some("jpg") => "jpg",
        Some("image/webp") | Some("webp") => "webp",
        #[cfg(feature = "avif-encode")]
        Some("image/avif") | Some("avif") => "avif",
        Some("image/jxl") | Some("jxl") if cogzilla_tiler::JXL_ENCODE_ENABLED => "jxl",
        Some("image/tiff") | Some("image/geotiff") | Some("tif") | Some("tiff") => "tif",
        Some(other) => {
            return Err(TilerError::BadRequest(format!(
                "unsupported WMS FORMAT '{other}' (use image/png, image/jpeg, image/webp, image/avif, image/jxl, or image/tiff)"
            )));
        }
    };
    parse_ext_format_with_quality(
        ext,
        webp_quality,
        jpeg_quality,
        jxl_quality,
        quality_lossless,
    )
}

#[cfg(test)]
mod tests;
