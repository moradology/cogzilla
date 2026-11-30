//! Reusable generic HTTP endpoint helpers parameterized over [`DatasetReader`] (#861).

use cogzilla_tiler::DatasetReader;
use cogzilla_tiler::metadata::build_wmts_capabilities;

/// Build an OGC `WMTSCapabilities.xml` document from [`DatasetReader::info`] with optional zoom overrides.
#[allow(clippy::too_many_arguments)]
pub fn serve_dataset_wmts_with_zooms<R: DatasetReader>(
    reader: &R,
    host: &str,
    prefix: &str,
    tms_id: &str,
    layer_title: &str,
    minzoom: Option<u8>,
    maxzoom: Option<u8>,
    tile_format: &str,
    tile_scale: u32,
    tile_query: &str,
    capabilities_query: &str,
    use_epsg: bool,
) -> String {
    let info = reader.info();
    build_wmts_capabilities(
        host,
        prefix,
        tms_id,
        layer_title,
        info.bounds_wgs84,
        minzoom.unwrap_or(info.minzoom),
        maxzoom.unwrap_or(info.maxzoom),
        tile_format,
        tile_scale,
        tile_query,
        capabilities_query,
        use_epsg,
    )
}
