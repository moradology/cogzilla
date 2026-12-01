//! OGC WMS 1.1.1 / 1.3.0 capabilities XML builder and format parser.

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
        "updatesequence", "minzoom", "maxzoom", "tile_format", "tile_scale", "use_epsg", "zooms",
    ];
    let base_url = format!("{}/cog/wms", host.trim_end_matches('/'));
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

/// Build an OGC WMS 1.3.0 `WMS_Capabilities` XML document for a COG dataset.
pub fn build_wms_capabilities(
    host: &str,
    raw_query: &str,
    bounds: [f64; 4],
    native_epsg: Option<u16>,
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
    let extra_crs = match native_epsg {
        Some(code) if code != 4326 && code != 3857 => {
            format!("      <CRS>EPSG:{code}</CRS>\n")
        }
        _ => String::new(),
    };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<WMS_Capabilities version="1.3.0" xmlns="http://www.opengis.net/wms" xmlns:xlink="http://www.w3.org/1999/xlink">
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
    </Request>
    <Exception>
      <Format>XML</Format>
    </Exception>
    <Layer queryable="0">
      <Name>cog</Name>
      <Title>Cloud Optimized GeoTIFF</Title>
      <CRS>CRS:84</CRS>
      <CRS>EPSG:4326</CRS>
      <CRS>EPSG:3857</CRS>
{extra_crs}      <EX_GeographicBoundingBox>
        <westBoundLongitude>{w}</westBoundLongitude>
        <eastBoundLongitude>{e}</eastBoundLongitude>
        <southBoundLatitude>{s}</southBoundLatitude>
        <northBoundLatitude>{n}</northBoundLatitude>
      </EX_GeographicBoundingBox>
      <BoundingBox CRS="CRS:84" minx="{w}" miny="{s}" maxx="{e}" maxy="{n}"/>
      <BoundingBox CRS="EPSG:4326" minx="{s}" miny="{w}" maxx="{n}" maxy="{e}"/>
      <BoundingBox CRS="EPSG:3857" minx="{mw}" miny="{ms}" maxx="{me}" maxy="{mn}"/>
    </Layer>
  </Capability>
</WMS_Capabilities>"#
    )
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
