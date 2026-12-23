//! Shared `#[cfg(test)]` fixture builders and assertion helpers for `cogzilla-tiler` unit tests.
#![allow(dead_code, clippy::too_many_arguments)]

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_codec::{DecodedBand, DecodedTile, PlanarConfig};
use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_proj::{CrsModel, RpcCoeffs};
use cogzilla_raster::{AlignedF32Slab, BandData, BlockStats, GeoKeys, SampleType};
use cogzilla_tiff::fixture::GeoTiffBuilder;

#[cfg(feature = "zarr")]
#[path = "../tests/common/zarr_v2.rs"]
mod zarr_v2;
#[cfg(feature = "zarr")]
pub(crate) use zarr_v2::insert_const_zarr_v2;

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

/// Build a Float32 WGS84 GeoTIFF whose left half is `left_val` and right half `right_val`.
pub(crate) fn make_split_cog_bytes(
    w: u32,
    h: u32,
    bbox: [f64; 4],
    left_val: f32,
    right_val: f32,
) -> Vec<u8> {
    make_f32_cog_fn(1, w, h, bbox, 4326, |_, x, _| {
        if x < w / 2 { left_val } else { right_val }
    })
}

/// 3-band IFD of `tiles_across x tiles_down` tiles anchored so web-mercator `tile` is internal tile
/// `(tx=1, ty=1)`.
pub(crate) fn make_aligned_ifd(
    tile: cogzilla_proj::TileCoord,
    compression: cogzilla_tiff::Compression,
    photometric: u16,
    tile_size: u32,
    tiles_across: u32,
    tiles_down: u32,
) -> cogzilla_tiff::IfdMeta {
    let [min_x, min_y, max_x, max_y] = cogzilla_proj::tile_bounds_3857(tile).to_array();
    let res_x = (max_x - min_x) / tile_size as f64;
    let res_y = (max_y - min_y) / tile_size as f64;
    // Anchor COG origin 1 tile west and 1 tile north so `tile` lands at `(tx=1, ty=1)`.
    let origin_x = min_x - (max_x - min_x);
    let origin_y = max_y + (max_y - min_y);
    cogzilla_tiff::fixture::IfdMetaBuilder::new(tile_size * tiles_across, tile_size * tiles_down)
        .tile_size(tile_size, tile_size)
        .bands(3)
        .compression(compression)
        .photometric(photometric)
        .pixel_to_crs(cogzilla_raster::Affine2D {
            a: res_x,
            b: 0.0,
            c: origin_x,
            d: 0.0,
            e: -res_y,
            f: origin_y,
        })
        .build()
}

/// Serve `bytes` as `uri` from a fresh in-memory store and open them as a COG.
pub(crate) async fn open_mem_cog(
    uri: &str,
    bytes: impl Into<Bytes>,
) -> (crate::TilerContext<MemoryByteStore>, Arc<OpenedCog>) {
    let store = MemoryByteStore::new();
    store.insert(uri, bytes);
    let ctx = crate::TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog(uri).await.expect("open synthetic COG");
    (ctx, cog)
}

/// Header-only f32 COG for the statistics accumulators.
pub(crate) fn make_stats_cog(
    id: u64,
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    bands: u16,
    planar: PlanarConfig,
    extra_samples: Vec<u16>,
    scales: Vec<f32>,
    offsets: Vec<f32>,
) -> OpenedCog {
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(width, height)
        .tile_size(tile_w, tile_h)
        .sample_type(SampleType::Float32)
        .bands(bands)
        .planar(planar)
        .photometric(1)
        .extra_samples(extra_samples)
        .default_tile_byte_count(1)
        .build();
    let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
        .geo_keys(GeoKeys::default())
        .scales_offsets(scales, offsets)
        .build();
    OpenedCog::from_index(id, format!("mem://stats_{id}.tif"), index)
}

/// Linear RPC model centred on `(lon, lat)`: `line = -basis[line_term]`, `samp = basis[samp_term]`
/// (RPC00B term order), scaled by `half_px` pixels and `half_deg` degrees.
pub(crate) fn linear_rpc(
    [line_term, samp_term]: [usize; 2],
    half_px: f64,
    [lon, lat]: [f64; 2],
    half_deg: f64,
    height_off: f64,
) -> RpcCoeffs {
    let unit = |term: usize, v: f64| {
        let mut coeff = [0.0; 20];
        coeff[term] = v;
        coeff
    };
    RpcCoeffs {
        err_bias: 0.0,
        err_rand: 0.0,
        line_off: half_px,
        samp_off: half_px,
        lat_off: lat,
        long_off: lon,
        height_off,
        line_scale: half_px,
        samp_scale: half_px,
        lat_scale: half_deg,
        long_scale: half_deg,
        height_scale: 500.0,
        line_num_coeff: unit(line_term, -1.0),
        line_den_coeff: unit(0, 1.0),
        samp_num_coeff: unit(samp_term, 1.0),
        samp_den_coeff: unit(0, 1.0),
        pixel_is_area: true,
    }
}

/// `DecodedBand` for a tile the statistics code sees with an explicit `all_nodata` flag; min/max
/// cover finite values only.
pub(crate) fn make_stats_band(w: u32, h: u32, vals: &[f32], all_nodata: bool) -> DecodedBand {
    let finite = || vals.iter().copied().filter(|v| v.is_finite());
    DecodedBand {
        stats: BlockStats {
            all_nodata,
            no_nodata: !all_nodata && vals.iter().all(|v| v.is_finite()),
            min: finite().fold(f32::INFINITY, f32::min),
            max: finite().fold(f32::NEG_INFINITY, f32::max),
        },
        ..make_f32_band(w, h, vals)
    }
}

/// Single-band style with an explicit rescale and colormap.
pub(crate) fn band_style(
    band_1based: u16,
    rescale: (f32, f32),
    colormap: cogzilla_kernel::ColormapName,
) -> crate::RenderStyle {
    crate::RenderStyle::SingleBand {
        band_1based,
        rescale,
        colormap,
    }
}

/// RGB style that keeps pixels with any valid band.
pub(crate) fn rgb_style(
    bands_1based: [u16; 3],
    rescale_min: [f32; 3],
    rescale_max: [f32; 3],
) -> crate::RenderStyle {
    crate::RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based,
        rescale_min,
        rescale_max,
    }
}

/// Catalog entry for one scene.
#[cfg(feature = "mosaic")]
pub(crate) fn scene_entry(
    uri: impl Into<String>,
    bbox_3857: [f64; 4],
    priority: i64,
) -> cogzilla_catalog::SceneEntry {
    cogzilla_catalog::SceneEntry {
        uri: uri.into(),
        bbox_3857,
        priority,
    }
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
