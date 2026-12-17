//! Shared `#[cfg(test)]` fixture builders and assertion helpers for `cogzilla-tiler` unit tests.
#![allow(dead_code, clippy::too_many_arguments)]

use std::sync::Arc;

use cogzilla_codec::{DecodedBand, DecodedTile};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{AlignedF32Slab, BandData, BlockStats, SampleType};
use cogzilla_tiff::fixture::GeoTiffBuilder;

/// Static WGS84 CRS reference for test requests.
pub(crate) fn wgs84_ref() -> &'static CrsModel {
    static WGS84: std::sync::OnceLock<CrsModel> = std::sync::OnceLock::new();
    WGS84.get_or_init(|| CrsModel::WGS84)
}

/// Build an F32 `DecodedBand` with accurate `BlockStats`.
pub(crate) fn make_f32_band(w: u32, h: u32, values: &[f32]) -> DecodedBand {
    assert_eq!(values.len(), (w * h) as usize);
    let mut slab = AlignedF32Slab::filled(values.len(), 0.0);
    slab.as_mut_slice().copy_from_slice(values);
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut any_nan = false;
    let mut any_fin = false;
    for &v in values {
        if v.is_nan() {
            any_nan = true;
        } else {
            any_fin = true;
            min = min.min(v);
            max = max.max(v);
        }
    }
    DecodedBand {
        data: BandData::F32(slab),
        width: w,
        height: h,
        stats: BlockStats {
            all_nodata: !any_fin,
            no_nodata: !any_nan,
            min: if any_fin { min } else { 0.0 },
            max: if any_fin { max } else { 0.0 },
        },
    }
}

/// Build a constant-value F32 `DecodedBand`.
pub(crate) fn make_const_band(w: u32, h: u32, val: f32) -> DecodedBand {
    make_f32_band(w, h, &vec![val; (w * h) as usize])
}

/// Build a `ComplexF32` `DecodedBand`.
pub(crate) fn make_complex_band(w: u32, h: u32, re_vals: &[f32], im_vals: &[f32]) -> DecodedBand {
    assert_eq!(re_vals.len(), (w * h) as usize);
    assert_eq!(im_vals.len(), (w * h) as usize);
    let mut re = AlignedF32Slab::filled(re_vals.len(), 0.0);
    let mut im = AlignedF32Slab::filled(im_vals.len(), 0.0);
    re.as_mut_slice().copy_from_slice(re_vals);
    im.as_mut_slice().copy_from_slice(im_vals);
    DecodedBand {
        data: BandData::ComplexF32 { re, im },
        width: w,
        height: h,
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 0.0,
            max: 1.0,
        },
    }
}

/// Wrap decoded bands into a single 1x1 tile grid.
pub(crate) fn make_tile(bands: Vec<DecodedBand>) -> Vec<Vec<Option<Arc<DecodedTile>>>> {
    vec![vec![Some(Arc::new(DecodedTile { bands }))]]
}

/// Decode little-endian bytes into `Vec<f32>`.
pub(crate) fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Decode little-endian bytes into `Vec<f64>`.
pub(crate) fn bytes_to_f64s(bytes: &[u8]) -> Vec<f64> {
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Parse a NumPy `.npy` v1.0 buffer into `(header_str, payload_bytes)`.
pub(crate) fn parse_npy(bytes: &[u8]) -> (&str, &[u8]) {
    assert!(bytes.len() >= 10, "npy too short: {}", bytes.len());
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + hlen]).expect("utf8 npy header");
    (header, &bytes[10 + hlen..])
}

/// Extract the UTF-8 header string from a NumPy `.npy` v1.0 buffer.
pub(crate) fn npy_header_str(bytes: &[u8]) -> String {
    parse_npy(bytes).0.to_string()
}

/// Build a constant-valued WGS84 Float32 GeoTIFF with one constant per band.
pub(crate) fn make_const_cog_bytes(w: u32, h: u32, bbox: [f64; 4], band_vals: &[f32]) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .build_f32_const(band_vals)
}

/// Build a Float32 GeoTIFF from a per-band/pixel callback.
pub(crate) fn make_f32_cog_fn(
    bands: usize,
    w: u32,
    h: u32,
    bbox: [f64; 4],
    epsg: u16,
    pixel_fn: impl Fn(usize, u32, u32) -> f32,
) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .epsg(epsg)
        .build_f32_fn(bands, pixel_fn)
}

/// Build a typed GeoTIFF from a per-band/pixel f64 callback.
pub(crate) fn make_typed_cog_fn(
    bands: usize,
    w: u32,
    h: u32,
    bbox: [f64; 4],
    epsg: u16,
    kind: SampleType,
    nodata: Option<f64>,
    pixel_fn: impl Fn(usize, u32, u32) -> f64,
) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .epsg(epsg)
        .nodata(nodata)
        .build_typed_f64_fn(kind, bands, pixel_fn)
}

/// Build a Float32 GeoTIFF from planar band slices.
pub(crate) fn make_f32_cog_planes(
    planes: &[Vec<f32>],
    w: u32,
    h: u32,
    bbox: [f64; 4],
    epsg: u16,
    nodata: Option<f32>,
) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .epsg(epsg)
        .nodata(nodata.map(f64::from))
        .build_f32_planes(planes)
}

#[cfg(feature = "stac")]
pub(crate) fn make_stac_item(
    id: &str,
    prefix: &str,
    bbox: Option<[f64; 4]>,
    geometry: Option<serde_json::Value>,
    asset_names: &[&str],
) -> Arc<crate::stac::StacItem> {
    use std::collections::BTreeMap;
    let mut assets = BTreeMap::new();
    for &name in asset_names {
        assets.insert(
            name.to_string(),
            crate::stac::StacAssetMeta::cog(format!("mem://{prefix}_{id}_{name}.tif")),
        );
    }
    Arc::new(crate::stac::StacItem {
        id: id.to_string(),
        bbox,
        geometry,
        assets,
        cube_data_variables: Vec::new(),
        renders: BTreeMap::new(),
        item_rpc: None,
        rpc_sidecar_href: None,
    })
}

#[cfg(feature = "zonal")]
pub(crate) fn rect_polygon(
    min_lon: f64,
    min_lat: f64,
    max_lon: f64,
    max_lat: f64,
) -> (cogzilla_zonal::PolygonMask, [f64; 4]) {
    cogzilla_zonal::PolygonMask::from_geojson(&serde_json::json!({
        "type": "Polygon",
        "coordinates": [[
            [min_lon, min_lat],
            [max_lon, min_lat],
            [max_lon, max_lat],
            [min_lon, max_lat],
            [min_lon, min_lat]
        ]]
    }))
    .expect("valid polygon geojson")
}
