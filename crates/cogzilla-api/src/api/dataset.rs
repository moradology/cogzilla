//! Reusable generic HTTP endpoint helpers parameterized over [`DatasetReader`] (#861).

use cogzilla_tiler::DatasetReader;

use super::metadata::{WmtsParams, build_wmts_capabilities};

/// Parameters for [`serve_dataset_wmts_with_zooms`].
#[derive(Debug, Clone, Copy)]
pub struct DatasetWmtsRequest<'a> {
    pub host: &'a str,
    pub prefix: &'a str,
    pub tms_id: &'a str,
    pub layer_title: &'a str,
    pub minzoom: Option<u8>,
    pub maxzoom: Option<u8>,
    pub tile_format: &'a str,
    pub tile_scale: u32,
    pub tile_query: &'a str,
    pub capabilities_query: &'a str,
    pub use_epsg: bool,
}

/// Build an OGC `WMTSCapabilities.xml` document from [`DatasetReader::info`] with optional zoom overrides.
pub fn serve_dataset_wmts_with_zooms<R: DatasetReader>(
    reader: &R,
    req: &DatasetWmtsRequest<'_>,
) -> String {
    let info = reader.info();
    build_wmts_capabilities(
        req.tms_id,
        req.minzoom.unwrap_or(info.minzoom),
        req.maxzoom.unwrap_or(info.maxzoom),
        &WmtsParams {
            host: req.host,
            family: req.prefix,
            title: req.layer_title,
            bounds: info.bounds_wgs84,
            tile_format: req.tile_format,
            tile_scale: req.tile_scale,
            tile_query: req.tile_query,
            capabilities_query: req.capabilities_query,
            use_epsg: req.use_epsg,
            layer_identifier: None,
        },
    )
}
