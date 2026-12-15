//! Discovery and rendering share extension and MIME resolution. Keep the wire
//! spelling of aliases (e.g. .pbf) while asking the encoder for their type.

use super::parsing::{filter_tile_template_query, parse_u32_like, percent_decode, query_key};
use cogzilla_tiler::{OutputFormat, raster_content_type, vector::VectorTileFormat};

pub(crate) const NPY_ALIAS: &str = "application/x-npy";

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Representation {
    pub ext: &'static str,
    pub media_type: &'static str,
}

pub(crate) const PNG: Representation = Representation {
    ext: "png",
    media_type: raster_content_type(OutputFormat::Png),
};
pub(crate) const TIFF: Representation = Representation {
    ext: "tif",
    media_type: cogzilla_tiler::encode::GEOTIFF_CONTENT_TYPE,
};
pub(crate) const NPY: Representation = Representation {
    ext: "npy",
    media_type: raster_content_type(OutputFormat::Npy),
};
pub(crate) const COVERAGES: [Representation; 4] = [
    TIFF,
    PNG,
    NPY,
    Representation {
        ext: NPY.ext,
        media_type: NPY_ALIAS,
    },
];

pub(crate) fn media_type(ext: &str) -> Option<&'static str> {
    VectorTileFormat::from_ext(ext)
        .map(VectorTileFormat::content_type)
        .or_else(|| {
            cogzilla_tiler::output::select::parse_ext_format(ext, None, 85)
                .ok()
                .map(|(_, ct)| ct)
        })
}

pub(crate) fn decode_format_alias(raw: &str) -> String {
    let fmt = percent_decode(raw).trim().to_ascii_lowercase();
    match fmt.as_str() {
        "geotiff" | "image/tiff" | "image/geotiff" | "image/tiff; application=geotiff" => {
            TIFF.ext.to_owned()
        }
        "raw_f32" => "f32".to_string(),
        "image/jpg" => "jpg".to_string(),
        NPY_ALIAS => NPY.ext.to_owned(),
        _ if !fmt.contains('/') => fmt,
        _ => RASTER_EXTENSIONS
            .into_iter()
            .chain(["mvt", "geojson"])
            .find(|ext| media_type(ext) == Some(&fmt))
            .map_or(fmt, str::to_owned),
    }
}

pub(crate) const RASTER_EXTENSIONS: [&str; 8] =
    ["png", "webp", "jpg", "avif", "jxl", "f32", "npy", "tif"];

pub(crate) enum Template {
    TileJson,
    Ogc,
    Wmts,
}

pub(crate) fn query_suffix(raw: &str) -> String {
    if raw.is_empty() {
        String::new()
    } else {
        format!("?{raw}")
    }
}

pub(crate) struct TileTemplate {
    pub href: String,
    pub media_type: Option<&'static str>,
}

impl TileTemplate {
    pub(crate) fn new(
        origin: &str,
        family: &str,
        tms: &str,
        kind: Template,
        ext: Option<&str>,
        scale: u32,
        query: &str,
    ) -> Self {
        let coords = match kind {
            Template::TileJson => "{z}/{x}/{y}",
            Template::Ogc => "{tileMatrix}/{tileCol}/{tileRow}",
            Template::Wmts => "{TileMatrix}/{TileCol}/{TileRow}",
        };
        let mut href = format!("{origin}/{family}/tiles/{tms}/{coords}");
        if scale > 1 {
            href.push_str(&format!("@{scale}x"));
        }
        if let Some(ext) = ext {
            href.push('.');
            href.push_str(ext);
        }
        let mut query = filter_tile_template_query(query);
        // Discovery has always accepted a vector format alone. Make the
        // extraction mode explicit on the tile URL, as required by /tiles.
        // Native vector archives pass through without raster extraction.
        if matches!(family, "cog" | "stac" | "zarr")
            && ext.and_then(VectorTileFormat::from_ext).is_some()
            && !query
                .split('&')
                .filter_map(|p| p.split_once('='))
                .any(|(k, _)| query_key(k) == "algorithm")
        {
            if !query.is_empty() {
                query.push('&');
            }
            query.push_str("algorithm=contours");
        }
        href.push_str(&query_suffix(&query));
        Self {
            href,
            media_type: ext.and_then(media_type),
        }
    }

    // Standalone document builders receive a raw query, not an HTTP ParsedQuery.
    pub(crate) fn from_query(
        origin: &str,
        family: &str,
        tms: &str,
        kind: Template,
        query: &str,
        default: Option<&str>,
    ) -> Self {
        let mut scale = 1;
        let mut format = None;
        let mut tile_format = None;
        for (k, v) in query.split('&').filter_map(|p| p.split_once('=')) {
            match query_key(k).as_ref() {
                "tile_scale" => scale = parse_u32_like(&percent_decode(v)).unwrap_or(1).clamp(1, 4),
                "tile_format" => tile_format = Some(decode_format_alias(v)),
                "format" | "f" if default.is_some() => format = Some(decode_format_alias(v)),
                _ => {}
            }
        }
        let ext = tile_format
            .or(format)
            .filter(|ext| media_type(ext).is_some());
        Self::new(
            origin,
            family,
            tms,
            kind,
            ext.as_deref().or(default),
            scale,
            query,
        )
    }
}
