//! OGC WMS 1.1.1 / 1.3.0 capabilities XML builders, version negotiation and format parser.

use cogzilla_tiler::deps::kernel::OutputFormat;

use cogzilla_tiler::TilerError;
use cogzilla_tiler::output::select::parse_ext_format;
use super::parsing::query_key;

/// Strip WMS protocol parameters (case-insensitively) from a query string so `OnlineResource`
/// in `GetCapabilities` retains only dataset/rendering parameters (e.g. `url`, `bidx`, `rescale`)
/// and ends with `?` or `&` per OGC WMS 1.3.0 §6.3.3.
pub fn wms_online_resource(host: &str, raw_query: &str) -> String {
    const WMS_STRIP: &[&str] = &[
        "service", "request", "version", "wmtver", "layers", "styles", "crs", "srs", "bbox",
        "width", "height", "format", "transparent", "bgcolor", "exceptions", "time", "elevation",
        "query_layers", "info_format", "feature_count", "i", "j", "x", "y",
        "updatesequence", "minzoom", "maxzoom", "tile_format", "tile_scale", "use_epsg", "zooms",
    ];
    let base_url = format!("{}/cog/wms", super::normalize_http_origin(host));
    let kept: Vec<&str> = raw_query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .filter(|pair| {
            let k = pair.split_once('=').map_or(*pair, |(k, _)| k);
            let kl = query_key(k).to_ascii_lowercase();
            !WMS_STRIP.contains(&kl.as_str())
        })
        .collect();
    if kept.is_empty() {
        format!("{base_url}?")
    } else {
        format!("{base_url}?{}&", kept.join("&"))
    }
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
    Ok(if parts >= [1, 3, 0] { WmsVersion::V1_3_0 } else { WmsVersion::V1_1_1 })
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
    codes.extend(cogzilla_tiler::deps::tms::ALL_TMS.iter().map(|tms| tms.epsg));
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
/// Known for the TileMatrixSet reference systems, whose definitions state their axis order
/// (ETRS89-LAEA, NZTM2000 and the Ross Sea grid are northing, easting); any other projected
/// reference system is taken easting first.
pub fn wms_projected_crs_is_northing_first(epsg: u16) -> bool {
    epsg != 4326 && cogzilla_tiler::deps::tms::ALL_TMS.iter().any(|tms| tms.epsg == epsg && tms.invert_axis)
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
    let bounds = if bounds.iter().all(|v| v.is_finite()) {
        bounds
    } else {
        [-180.0, -90.0, 180.0, 90.0]
    };
    let online_href = wms_online_resource(host, raw_query);
    let href_esc = cogzilla_tiler::metadata::xml_escape(&online_href);
    let [w, s, e, n] = bounds;
    let [mw, ms, me, mn] = cogzilla_tiler::deps::catalog::catalog::wgs84_bbox_to_3857(bounds);
    let native = native.filter(|c| c.epsg != 4326 && c.epsg != 3857);
    let info_formats: String =
        WMS_INFO_FORMATS.iter().map(|format| format!("        <Format>{format}</Format>\n")).collect();
    let element = if version == WmsVersion::V1_1_1 { "SRS" } else { "CRS" };
    let crs_lines: String = wms_layer_crs(native, version)
        .iter()
        .map(|crs| format!("      <{element}>{crs}</{element}>\n"))
        .collect();
    if version == WmsVersion::V1_1_1 {
        // WMS 1.1.1 has no CRS:84, and every bounding box is east or longitude first (§6.5.5.1).
        let native_bbox = match native {
            Some(WmsNativeCrs { epsg, bounds: [x0, y0, x1, y1], .. }) => {
                format!("      <BoundingBox SRS=\"EPSG:{epsg}\" minx=\"{x0}\" miny=\"{y0}\" maxx=\"{x1}\" maxy=\"{y1}\"/>\n")
            }
            None => String::new(),
        };
        return format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE WMT_MS_Capabilities SYSTEM "http://schemas.opengis.net/wms/1.1.1/capabilities_1_1_1.dtd">
<WMT_MS_Capabilities version="1.1.1">
  <Service>
    <Name>OGC:WMS</Name>
    <Title>cogzilla COG WMS</Title>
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
        <Format>image/tiff</Format>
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
      <Name>{WMS_COG_LAYER}</Name>
      <Title>Cloud Optimized GeoTIFF</Title>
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
        Some(WmsNativeCrs { epsg, bounds: [x0, y0, x1, y1], latitude_first }) => {
            let [minx, miny, maxx, maxy] = if latitude_first { [y0, x0, y1, x1] } else { [x0, y0, x1, y1] };
            format!("      <BoundingBox CRS=\"EPSG:{epsg}\" minx=\"{minx}\" miny=\"{miny}\" maxx=\"{maxx}\" maxy=\"{maxy}\"/>\n")
        }
        None => String::new(),
    };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<WMS_Capabilities version="1.3.0" xmlns="http://www.opengis.net/wms" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.opengis.net/wms http://schemas.opengis.net/wms/1.3.0/capabilities_1_3_0.xsd">
  <Service>
    <Name>WMS</Name>
    <Title>cogzilla COG WMS</Title>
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
        <Format>image/tiff</Format>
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
      <Name>{WMS_COG_LAYER}</Name>
      <Title>Cloud Optimized GeoTIFF</Title>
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
/// TiTiler's WMS advertises.
pub const WMS_INFO_FORMATS: &[&str] = &["text/html"];

/// The single layer name advertised by `GET /cog/wms` `GetCapabilities`.
pub const WMS_COG_LAYER: &str = "cog";

/// Validate the OGC WMS `GetMap` `LAYERS` parameter against the advertised `cog` layer.
///
/// Per OGC WMS 1.3.0 §7.3.3.3, `LAYERS` is a mandatory comma-separated list of one or more
/// valid layer names; any missing, empty, or unknown name (including inside a comma-separated
/// list) returns an error message suitable for a `LayerNotDefined` service exception.
pub fn validate_wms_layers(raw: Option<&str>) -> Result<(), String> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Err(format!(
            "WMS GetMap requires LAYERS (available layer: {WMS_COG_LAYER})"
        ));
    };
    for layer in raw.split(',') {
        let name = layer.trim();
        if name != WMS_COG_LAYER {
            return Err(format!(
                "unknown WMS layer '{name}' (available layer: {WMS_COG_LAYER})"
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
    let code_attr = code.map_or(String::new(), |c| format!(" code=\"{}\"", cogzilla_tiler::metadata::xml_escape(c)));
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
    let norm = raw.map(|s| s.split(';').next().unwrap_or(s).trim().to_ascii_lowercase());
    let ext = match norm.as_deref() {
        None | Some("") | Some("image/png") | Some("png") => "png",
        Some("image/jpeg") | Some("image/jpg") | Some("jpeg") | Some("jpg") => "jpg",
        Some("image/webp") | Some("webp") => "webp",
        Some("image/tiff") | Some("image/geotiff") | Some("tif") | Some("tiff") => "tif",
        Some(other) => {
            return Err(TilerError::BadRequest(format!(
                "unsupported WMS FORMAT '{other}' (use image/png, image/jpeg, image/webp, or image/tiff)"
            )));
        }
    };
    parse_ext_format(ext, webp_quality, jpeg_quality)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wms_online_resource_strips_protocol_params_and_keeps_dataset_params() {
        let kept = wms_online_resource(
            "https://tiles.example.com/",
            "SERVICE=WMS&Request=GetCapabilities&VERSION=1.3.0&url=s3%3A%2F%2Fb%2Fa.tif&bidx=1&FORMAT=image/png&rescale=0,255",
        );
        assert_eq!(
            kept,
            "https://tiles.example.com/cog/wms?url=s3%3A%2F%2Fb%2Fa.tif&bidx=1&rescale=0,255&"
        );

        let empty = wms_online_resource("tiles.example.com", "SERVICE=WMS&REQUEST=GetMap&LAYERS=cog");
        assert_eq!(empty, "http://tiles.example.com/cog/wms?");
    }

    #[test]
    fn negotiate_wms_version_follows_ogc_rules_and_rejects_malformed() {
        assert_eq!(negotiate_wms_version(None).unwrap(), WmsVersion::V1_3_0);
        assert_eq!(negotiate_wms_version(Some("")).unwrap(), WmsVersion::V1_3_0);
        assert_eq!(negotiate_wms_version(Some("  ")).unwrap(), WmsVersion::V1_3_0);
        assert_eq!(negotiate_wms_version(Some("1.3.0")).unwrap(), WmsVersion::V1_3_0);
        assert_eq!(negotiate_wms_version(Some("2.0.0")).unwrap(), WmsVersion::V1_3_0);
        assert_eq!(negotiate_wms_version(Some("1.1.1")).unwrap(), WmsVersion::V1_1_1);
        assert_eq!(negotiate_wms_version(Some("1.2.9")).unwrap(), WmsVersion::V1_1_1);
        assert_eq!(negotiate_wms_version(Some("0.9.0")).unwrap(), WmsVersion::V1_1_1);

        assert!(negotiate_wms_version(Some("abc")).is_err());
        assert!(negotiate_wms_version(Some("1.2.3.4")).is_err());
        assert!(negotiate_wms_version(Some("1..0")).is_err());
    }

    #[test]
    fn wms_layer_crs_and_axis_order_helpers() {
        let native = Some(WmsNativeCrs {
            epsg: 32610,
            bounds: [400_000.0, 4_000_000.0, 500_000.0, 4_100_000.0],
            latitude_first: false,
        });
        let v130 = wms_layer_crs(native, WmsVersion::V1_3_0);
        assert_eq!(v130[0], "CRS:84");
        assert_eq!(v130[1], "EPSG:4326");
        assert_eq!(v130[2], "EPSG:3857");
        assert!(v130.contains(&"EPSG:32610".to_string()));
        // No duplicates even if native is 4326.
        let dup_check = wms_layer_crs(
            Some(WmsNativeCrs { epsg: 4326, bounds: [0.0, 0.0, 1.0, 1.0], latitude_first: true }),
            WmsVersion::V1_1_1,
        );
        assert!(!dup_check.contains(&"CRS:84".to_string()));
        assert_eq!(dup_check.iter().filter(|c| *c == "EPSG:4326").count(), 1);

        assert!(!wms_projected_crs_is_northing_first(4326));
        assert!(!wms_projected_crs_is_northing_first(3857));
        assert!(wms_projected_crs_is_northing_first(3035));
    }

    #[test]
    fn build_wms_capabilities_renders_v130_v111_and_nan_fallback() {
        let native = Some(WmsNativeCrs {
            epsg: 4269,
            bounds: [-120.0, 35.0, -119.0, 36.0],
            latitude_first: true,
        });

        let xml130 = build_wms_capabilities(
            "https://example.com",
            "url=a.tif&bidx=1&SERVICE=WMS",
            [-120.0, 35.0, -119.0, 36.0],
            native,
            WmsVersion::V1_3_0,
        );
        assert!(xml130.contains("<WMS_Capabilities version=\"1.3.0\""));
        assert!(xml130.contains("<CRS>CRS:84</CRS>"));
        assert!(xml130.contains("url=a.tif&amp;bidx=1&amp;"));
        // WMS 1.3.0 swaps EPSG:4326 and latitude-first native CRS axes.
        assert!(xml130.contains("<BoundingBox CRS=\"EPSG:4326\" minx=\"35\" miny=\"-120\" maxx=\"36\" maxy=\"-119\"/>"));
        assert!(xml130.contains("<BoundingBox CRS=\"EPSG:4269\" minx=\"35\" miny=\"-120\" maxx=\"36\" maxy=\"-119\"/>"));

        let xml111 = build_wms_capabilities(
            "https://example.com",
            "url=a.tif",
            [f64::NAN, 0.0, 1.0, 1.0],
            native,
            WmsVersion::V1_1_1,
        );
        assert!(xml111.contains("<WMT_MS_Capabilities version=\"1.1.1\">"));
        assert!(xml111.contains("<SRS>EPSG:4326</SRS>"));
        // Non-finite bounds fall back to global WGS84 extent.
        assert!(xml111.contains("<LatLonBoundingBox minx=\"-180\" miny=\"-90\" maxx=\"180\" maxy=\"90\"/>"));
        // WMS 1.1.1 keeps lon/easting first even when latitude_first is true.
        assert!(xml111.contains("<BoundingBox SRS=\"EPSG:4269\" minx=\"-120\" miny=\"35\" maxx=\"-119\" maxy=\"36\"/>"));
    }

    #[test]
    fn validate_wms_layers_accepts_cog_and_rejects_missing_or_unknown() {
        assert!(validate_wms_layers(Some("cog")).is_ok());
        assert!(validate_wms_layers(Some(" cog , cog ")).is_ok());
        assert!(validate_wms_layers(None).unwrap_err().contains("requires LAYERS"));
        assert!(validate_wms_layers(Some("   ")).unwrap_err().contains("requires LAYERS"));
        assert!(validate_wms_layers(Some("dem")).unwrap_err().contains("unknown WMS layer 'dem'"));
        assert!(validate_wms_layers(Some("cog,extra")).unwrap_err().contains("unknown WMS layer 'extra'"));
    }

    #[test]
    fn build_wms_service_exception_escapes_xml_and_sets_content_type() {
        let (xml111, ct111) = build_wms_service_exception(
            Some("LayerNotDefined"),
            "bad <layer> & 'name'",
            WmsVersion::V1_1_1,
        );
        assert_eq!(ct111, "application/vnd.ogc.se_xml");
        assert!(xml111.contains("version=\"1.1.1\""));
        assert!(xml111.contains("code=\"LayerNotDefined\""));
        assert!(xml111.contains("bad &lt;layer&gt; &amp;"));

        let (xml130, ct130) = build_wms_service_exception(None, "oops", WmsVersion::V1_3_0);
        assert_eq!(ct130, "text/xml");
        assert!(xml130.contains("version=\"1.3.0\""));
        assert!(xml130.contains("<ServiceException>oops</ServiceException>"));
    }

    #[test]
    fn parse_wms_format_handles_mime_types_parameters_and_invalid_values() {
        assert_eq!(parse_wms_format(None, None, 85).unwrap(), (OutputFormat::Png, "image/png"));
        assert_eq!(
            parse_wms_format(Some("image/png; mode=8bit"), None, 85).unwrap(),
            (OutputFormat::Png, "image/png")
        );
        assert_eq!(
            parse_wms_format(Some("IMAGE/JPEG"), None, 80).unwrap(),
            (OutputFormat::Jpeg { quality: 80 }, "image/jpeg")
        );
        assert_eq!(
            parse_wms_format(Some("image/webp"), Some(75.0), 85).unwrap(),
            (OutputFormat::Webp { quality: Some(75.0) }, "image/webp")
        );
        let (tif_fmt, tif_ct) = parse_wms_format(Some("image/geotiff"), None, 85).unwrap();
        assert_eq!(tif_fmt, OutputFormat::RawRgba);
        assert!(tif_ct.contains("tiff"));

        assert!(parse_wms_format(Some("image/gif"), None, 85).is_err());
    }
}
