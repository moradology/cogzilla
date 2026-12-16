//! Empirical Self-Oracle Invariant Matrix (#1739, parent #1654).
//!
//! Asserts five mathematical cross-format, cross-route, and algebraic invariants across
//! Cogzilla itself (no external TiTiler dependency, runs in-process in `CI / Test`):
//!
//! 1. **Cross-Format Value & Mask Parity** across `.tif`, `.npy`, `.f32`, and `.png`
//!    (covering `Int16`, `UInt16`, `Int32 > 2^24`, `UInt32 > 2^24`, `Int64 > 2^53`,
//!    `UInt64 > 2^53`, `Float32` with `NaN` nodata, `Float64 > 1e9`, internal 1-bit
//!    mask IFD, and planar multi-band).
//! 2. **Cross-Route Equivalence** across `/cog`, `/stac`, `/mosaicjson`,
//!    `/mosaic/{name}`, and `/mosaic/tiles`.
//! 3. **Scene-Order Commutativity & Dtype Widening** (`(A, B)` vs `(B, A)` for
//!    `UInt16 + UInt32`, `Int32 + UInt32 -> Int64`, and `Int16 + Float64 > 1e9` across
//!    `highest`, `lowest`, `mean`, `median`, `stdev`, `count`).
//! 4. **Exact `unscale=true` Affine Law** (`render(unscale=true) == render(unscale=false) * scale + offset`,
//!    including negative scale where raw nodata is `0` and a valid unscaled pixel equals `0`).
//! 5. **Single-Scene `return_mask=false` RGBA Alpha Preservation** (chunky & planar RGBA
//!    with `alpha=0` preserving hidden RGB identically across `/cog`, `/mosaicjson`,
//!    `/mosaic/tiles`, and `/mosaic/{name}`).

mod common;

use std::fs;
use std::path::Path;
use std::sync::Arc;

use bytes::BufMut;
use cogzilla_codec::BandData;
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiff::fixture::GeoTiffBuilder as FixtureGeoTiffBuilder;
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffLayout, GeoTiffSample, GeoTiffWriteOptions,
    write_geotiff_typed_f64_with_nodata_and_options,
};
use cogzilla_tiff::{MaskIfdMeta, PlanarConfig, parse_cog};
use common::{
    GeoTiffBuilder, TempDir, decode_png_rgba, get, post_json, test_engine, write_stac_item_json,
};
use hyper::StatusCode;
use serde_json::json;

// ---------------------------------------------------------------------------
// Strict Typed Decoders (NPY, GeoTIFF, RawF32, 16-bit/8-bit PNG)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum TypedArray {
    U8(Vec<u8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl TypedArray {
    fn dtype_tag(&self) -> &'static str {
        match self {
            Self::U8(_) => "u8",
            Self::I16(_) => "i16",
            Self::U16(_) => "u16",
            Self::I32(_) => "i32",
            Self::U32(_) => "u32",
            Self::I64(_) => "i64",
            Self::U64(_) => "u64",
            Self::F32(_) => "f32",
            Self::F64(_) => "f64",
        }
    }

    fn get_f64(&self, idx: usize) -> f64 {
        match self {
            Self::U8(v) => f64::from(v[idx]),
            Self::I16(v) => f64::from(v[idx]),
            Self::U16(v) => f64::from(v[idx]),
            Self::I32(v) => f64::from(v[idx]),
            Self::U32(v) => f64::from(v[idx]),
            Self::I64(v) => v[idx] as f64,
            Self::U64(v) => v[idx] as f64,
            Self::F32(v) => f64::from(v[idx]),
            Self::F64(v) => v[idx],
        }
    }

    fn get_str(&self, idx: usize) -> String {
        match self {
            Self::U8(v) => v[idx].to_string(),
            Self::I16(v) => v[idx].to_string(),
            Self::U16(v) => v[idx].to_string(),
            Self::I32(v) => v[idx].to_string(),
            Self::U32(v) => v[idx].to_string(),
            Self::I64(v) => v[idx].to_string(),
            Self::U64(v) => v[idx].to_string(),
            Self::F32(v) => format!("{:?}", v[idx]),
            Self::F64(v) => format!("{:?}", v[idx]),
        }
    }

    fn elem_exact_eq(&self, other: &Self, idx: usize) -> bool {
        match (self, other) {
            (Self::U8(a), Self::U8(b)) => a[idx] == b[idx],
            (Self::I16(a), Self::I16(b)) => a[idx] == b[idx],
            (Self::U16(a), Self::U16(b)) => a[idx] == b[idx],
            (Self::I32(a), Self::I32(b)) => a[idx] == b[idx],
            (Self::U32(a), Self::U32(b)) => a[idx] == b[idx],
            (Self::I64(a), Self::I64(b)) => a[idx] == b[idx],
            (Self::U64(a), Self::U64(b)) => a[idx] == b[idx],
            (Self::F32(a), Self::F32(b)) => {
                (a[idx].is_nan() && b[idx].is_nan()) || a[idx] == b[idx]
            }
            (Self::F64(a), Self::F64(b)) => {
                (a[idx].is_nan() && b[idx].is_nan()) || a[idx] == b[idx]
            }
            _ => false,
        }
    }
}

fn decode_le_slice(descr: &str, raw: &[u8]) -> TypedArray {
    match descr {
        "|u1" | "<u1" => TypedArray::U8(raw.to_vec()),
        "<i2" => TypedArray::I16(
            raw.chunks_exact(2)
                .map(|c| i16::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        "<u2" => TypedArray::U16(
            raw.chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        "<i4" => TypedArray::I32(
            raw.chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        "<u4" => TypedArray::U32(
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        "<i8" => TypedArray::I64(
            raw.chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        "<u8" => TypedArray::U64(
            raw.chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        "<f4" => TypedArray::F32(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        "<f8" => TypedArray::F64(
            raw.chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        other => panic!("unsupported NPY descr: {other}"),
    }
}

fn elem_size_for_descr(descr: &str) -> usize {
    match descr {
        "|u1" | "<u1" => 1,
        "<i2" | "<u2" => 2,
        "<i4" | "<u4" | "<f4" => 4,
        "<i8" | "<u8" | "<f8" => 8,
        other => panic!("unsupported descr: {other}"),
    }
}

struct DecodedNpy {
    descr: String,
    data: TypedArray,
    mask: Option<Vec<bool>>,
}

/// Strictly parse a NumPy `.npy` v1.0 response, checking magic, `descr`, CHW shape,
/// exact byte length, and typed mask-plane polarity.
fn decode_typed_npy(
    bytes: &[u8],
    expected_bands: usize,
    w: usize,
    h: usize,
    has_mask_plane: bool,
    ctx: &str,
) -> DecodedNpy {
    assert!(
        bytes.len() >= 10 && &bytes[..6] == b"\x93NUMPY",
        "{ctx}: response is not a valid NPY payload (len={})",
        bytes.len()
    );
    let hdr_len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let hdr_str = std::str::from_utf8(&bytes[10..10 + hdr_len]).expect("utf8 npy header");

    let descr_key = "'descr': '";
    let d_start = hdr_str.find(descr_key).expect("descr in npy header") + descr_key.len();
    let d_end = d_start
        + hdr_str[d_start..]
            .find('\'')
            .expect("closing quote for descr");
    let descr = hdr_str[d_start..d_end].to_string();

    let shape_key = "'shape': (";
    let s_start = hdr_str.find(shape_key).expect("shape in npy header") + shape_key.len();
    let s_end = s_start
        + hdr_str[s_start..]
            .find(')')
            .expect("closing paren for shape");
    let shape: Vec<usize> = hdr_str[s_start..s_end]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().expect("shape dim"))
        .collect();

    let expected_planes = expected_bands + usize::from(has_mask_plane);
    assert_eq!(
        shape,
        vec![expected_planes, h, w],
        "{ctx}: unexpected NPY CHW shape (descr={descr})"
    );

    let body = &bytes[10 + hdr_len..];
    let esize = elem_size_for_descr(&descr);
    let plane_bytes = w * h * esize;
    assert_eq!(
        body.len(),
        expected_planes * plane_bytes,
        "{ctx}: NPY payload length mismatch"
    );

    let data = decode_le_slice(&descr, &body[..expected_bands * plane_bytes]);
    let mask = if has_mask_plane {
        let mask_raw = &body[expected_bands * plane_bytes..];
        let mask_arr = decode_le_slice(&descr, mask_raw);
        let valid: Vec<bool> = match mask_arr {
            TypedArray::U8(v) => v.into_iter().map(|x| x > 0).collect(),
            TypedArray::I16(v) => v.into_iter().map(|x| x > i16::MIN).collect(),
            TypedArray::U16(v) => v.into_iter().map(|x| x > 0).collect(),
            TypedArray::I32(v) => v.into_iter().map(|x| x > i32::MIN).collect(),
            TypedArray::U32(v) => v.into_iter().map(|x| x > 0).collect(),
            TypedArray::I64(v) => v.into_iter().map(|x| x > i64::MIN).collect(),
            TypedArray::U64(v) => v.into_iter().map(|x| x > 0).collect(),
            TypedArray::F32(v) => v.into_iter().map(|x| x > f32::MIN && !x.is_nan()).collect(),
            TypedArray::F64(v) => v.into_iter().map(|x| x > f64::MIN && !x.is_nan()).collect(),
        };
        Some(valid)
    } else {
        None
    };

    DecodedNpy { descr, data, mask }
}

fn decode_mask_ifd(file: &[u8], mask: &MaskIfdMeta) -> Vec<bool> {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let mut out = vec![false; w * h];
    for ty in 0..mask.tiles_down {
        for tx in 0..mask.tiles_across {
            let idx = (ty as usize) * (mask.tiles_across as usize) + (tx as usize);
            let off = mask.tile_offsets[idx] as usize;
            let cnt = mask.tile_byte_counts[idx] as usize;
            let y0 = (ty as usize) * (mask.tile_height as usize);
            let x0 = (tx as usize) * (mask.tile_width as usize);
            let vh = h.saturating_sub(y0).min(mask.tile_height as usize);
            let vw = w.saturating_sub(x0).min(mask.tile_width as usize);
            let actual_rows = if mask.is_stripped {
                vh as u32
            } else {
                mask.tile_height
            };
            let decoded = cogzilla_codec::decode_mask_tile_rows(
                &file[off..off + cnt],
                &mask.layout,
                actual_rows,
            )
            .expect("decode mask IFD tile");
            for ry in 0..vh {
                for rx in 0..vw {
                    out[(y0 + ry) * w + (x0 + rx)] =
                        decoded[ry * (mask.tile_width as usize) + rx] > 0;
                }
            }
        }
    }
    out
}

struct DecodedGeoTiff {
    data: TypedArray,
    valid: Vec<bool>,
    nodata_str: Option<String>,
    has_mask_ifd: bool,
    has_alpha_band: bool,
}

fn decode_typed_geotiff(bytes: &[u8], ctx: &str) -> DecodedGeoTiff {
    let cog = parse_cog(bytes).unwrap_or_else(|e| panic!("{ctx}: parse_cog failed: {e}"));
    let ifd = &cog.ifds[0];
    let w = ifd.width as usize;
    let h = ifd.height as usize;
    let spp = ifd.samples_per_pixel as usize;
    let alpha_bands = ifd
        .extra_samples
        .iter()
        .filter(|&&e| e == 1 || e == 2)
        .count();
    let data_bands = spp - alpha_bands;
    let npix = w * h;

    // Decode all bands via cogzilla_codec::decode_tile_rows_exact_unmasked into exact typed vecs.
    let mut i16_buf = vec![0i16; spp * npix];
    let mut u16_buf = vec![0u16; spp * npix];
    let mut i32_buf = vec![0i32; spp * npix];
    let mut u32_buf = vec![0u32; spp * npix];
    let mut i64_buf = vec![0i64; spp * npix];
    let mut u64_buf = vec![0u64; spp * npix];
    let mut f32_buf = vec![0f32; spp * npix];
    let mut f64_buf = vec![0f64; spp * npix];

    let planar = ifd.planar_config == PlanarConfig::Planar;
    let planes_to_loop = if planar { spp } else { 1 };
    for plane in 0..planes_to_loop {
        for ty in 0..ifd.tiles_down {
            for tx in 0..ifd.tiles_across {
                let (off, cnt) = ifd
                    .tile_byte_range(tx, ty, plane as u16)
                    .expect("tile range");
                let tile_idx = ifd.tile_index(tx, ty, plane as u16);
                let tile_h = ifd.block_height(tile_idx as u32);
                let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
                    &bytes[off as usize..off as usize + cnt as usize],
                    &ifd.layout,
                    None,
                    tile_h,
                )
                .unwrap_or_else(|e| panic!("{ctx}: decode tile failed: {e}"));
                let x0 = (tx as usize) * (ifd.tile_width as usize);
                let y0 = (ty as usize) * (ifd.tile_height as usize);
                let vw = w.saturating_sub(x0).min(ifd.tile_width as usize);
                let vh = h.saturating_sub(y0).min(tile_h as usize);
                for (bi, band) in decoded.bands.iter().enumerate() {
                    let dst_band = if planar { plane } else { bi };
                    for ry in 0..vh {
                        for rx in 0..vw {
                            let src_i = ry * (ifd.tile_width as usize) + rx;
                            let dst_i = dst_band * npix + (y0 + ry) * w + (x0 + rx);
                            match ifd.sample_type {
                                SampleType::Int16 => {
                                    i16_buf[dst_i] = band.data.get_f64(src_i) as i16
                                }
                                SampleType::Uint16 => {
                                    u16_buf[dst_i] = band.data.get_f64(src_i) as u16
                                }
                                SampleType::Int32 => {
                                    i32_buf[dst_i] = band.data.get_f64(src_i) as i32
                                }
                                SampleType::Uint32 => {
                                    u32_buf[dst_i] = band.data.get_f64(src_i) as u32
                                }
                                SampleType::Int64 => {
                                    if let BandData::I64 { data, .. } = &band.data {
                                        i64_buf[dst_i] = data[src_i];
                                    } else {
                                        panic!("{ctx}: expected BandData::I64");
                                    }
                                }
                                SampleType::Uint64 => {
                                    if let BandData::U64 { data, .. } = &band.data {
                                        u64_buf[dst_i] = data[src_i];
                                    } else {
                                        panic!("{ctx}: expected BandData::U64");
                                    }
                                }
                                SampleType::Float32 => f32_buf[dst_i] = band.data.get_f32(src_i),
                                SampleType::Float64 => f64_buf[dst_i] = band.data.get_f64(src_i),
                                other => panic!("{ctx}: unsupported SampleType {other:?}"),
                            }
                        }
                    }
                }
            }
        }
    }

    let data_len = data_bands * npix;
    let data = match ifd.sample_type {
        SampleType::Int16 => TypedArray::I16(i16_buf[..data_len].to_vec()),
        SampleType::Uint16 => TypedArray::U16(u16_buf[..data_len].to_vec()),
        SampleType::Int32 => TypedArray::I32(i32_buf[..data_len].to_vec()),
        SampleType::Uint32 => TypedArray::U32(u32_buf[..data_len].to_vec()),
        SampleType::Int64 => TypedArray::I64(i64_buf[..data_len].to_vec()),
        SampleType::Uint64 => TypedArray::U64(u64_buf[..data_len].to_vec()),
        SampleType::Float32 => TypedArray::F32(f32_buf[..data_len].to_vec()),
        SampleType::Float64 => TypedArray::F64(f64_buf[..data_len].to_vec()),
        other => panic!("{ctx}: unsupported SampleType {other:?}"),
    };

    let nodata_str = if let Some(v) = cog.nodata_i64 {
        Some(v.to_string())
    } else if let Some(v) = cog.nodata_u64 {
        Some(v.to_string())
    } else if let Some(v) = cog.nodata_f64 {
        if v.is_nan() {
            Some("nan".to_string())
        } else {
            Some(format!("{v}"))
        }
    } else {
        cog.nodata_raw
    };

    let has_mask_ifd = ifd.mask_ifd.is_some();
    let has_alpha_band = alpha_bands > 0;
    let valid = if let Some(ref m) = ifd.mask_ifd {
        decode_mask_ifd(bytes, m)
    } else if has_alpha_band {
        let a_off = data_bands * npix;
        (0..npix)
            .map(|i| match ifd.sample_type {
                SampleType::Int16 => i16_buf[a_off + i] > 0,
                SampleType::Uint16 => u16_buf[a_off + i] > 0,
                SampleType::Int32 => i32_buf[a_off + i] > 0,
                SampleType::Uint32 => u32_buf[a_off + i] > 0,
                SampleType::Int64 => i64_buf[a_off + i] > 0,
                SampleType::Uint64 => u64_buf[a_off + i] > 0,
                SampleType::Float32 => f32_buf[a_off + i] > 0.0,
                SampleType::Float64 => f64_buf[a_off + i] > 0.0,
                _ => true,
            })
            .collect()
    } else if let Some(ref nd_s) = nodata_str {
        let trimmed = nd_s.trim();
        (0..npix)
            .map(|i| match &data {
                TypedArray::U8(v) => v[i] != trimmed.parse::<u8>().unwrap(),
                TypedArray::I16(v) => v[i] != trimmed.parse::<i16>().unwrap(),
                TypedArray::U16(v) => v[i] != trimmed.parse::<u16>().unwrap(),
                TypedArray::I32(v) => v[i] != trimmed.parse::<i32>().unwrap(),
                TypedArray::U32(v) => v[i] != trimmed.parse::<u32>().unwrap(),
                TypedArray::I64(v) => v[i] != trimmed.parse::<i64>().unwrap(),
                TypedArray::U64(v) => v[i] != trimmed.parse::<u64>().unwrap(),
                TypedArray::F32(v) => {
                    if trimmed.eq_ignore_ascii_case("nan") {
                        !v[i].is_nan()
                    } else {
                        v[i] != trimmed.parse::<f32>().unwrap()
                    }
                }
                TypedArray::F64(v) => {
                    if trimmed.eq_ignore_ascii_case("nan") {
                        !v[i].is_nan()
                    } else {
                        v[i] != trimmed.parse::<f64>().unwrap()
                    }
                }
            })
            .collect()
    } else {
        vec![true; npix]
    };

    DecodedGeoTiff {
        data,
        valid,
        nodata_str,
        has_mask_ifd,
        has_alpha_band,
    }
}

fn decode_raw_f32(bytes: &[u8], expected_len: usize, ctx: &str) -> Vec<f32> {
    assert_eq!(
        bytes.len(),
        expected_len * 4,
        "{ctx}: .f32 byte length mismatch (got {}, expected {})",
        bytes.len(),
        expected_len * 4
    );
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Decode a 16-bit greyscale (color_type=0) or greyscale+alpha (color_type=4) PNG.
fn decode_png_u16(png: &[u8], ctx: &str) -> (u32, u32, u8, Vec<u16>, Option<Vec<bool>>) {
    assert!(
        png.len() >= 33 && &png[..8] == b"\x89PNG\r\n\x1a\n",
        "{ctx}: bad PNG sig"
    );
    assert_eq!(&png[12..16], b"IHDR", "{ctx}: missing IHDR");
    let w = u32::from_be_bytes(png[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(png[20..24].try_into().unwrap());
    let bit_depth = png[24];
    let color_type = png[25];
    assert_eq!(
        bit_depth, 16,
        "{ctx}: expected 16-bit PNG, got {bit_depth}-bit"
    );
    let channels: usize = match color_type {
        0 => 1,
        4 => 2,
        other => panic!("{ctx}: expected greyscale(0) or grey+alpha(4) PNG, got {other}"),
    };

    let mut idat = Vec::new();
    let mut pos = 8usize;
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
        let ty = &png[pos + 4..pos + 8];
        if ty == b"IDAT" {
            idat.extend_from_slice(&png[pos + 8..pos + 8 + len]);
        }
        pos += 12 + len;
        if ty == b"IEND" {
            break;
        }
    }

    let bpp = channels * 2;
    let stride = (w as usize) * bpp;
    let mut raw = vec![0u8; (h as usize) * (1 + stride)];
    let mut dec = libdeflater::Decompressor::new();
    let n = dec
        .zlib_decompress(&idat, &mut raw)
        .expect("decompress PNG IDAT");
    assert_eq!(n, raw.len(), "{ctx}: decompressed PNG size mismatch");

    let mut recon = vec![0u8; (h as usize) * stride];
    for y in 0..h as usize {
        let filter = raw[y * (1 + stride)];
        let src = &raw[y * (1 + stride) + 1..y * (1 + stride) + 1 + stride];
        let row_off = y * stride;
        for x in 0..stride {
            let a = if x >= bpp {
                recon[row_off + x - bpp]
            } else {
                0
            };
            let b = if y > 0 {
                recon[row_off - stride + x]
            } else {
                0
            };
            let c = if x >= bpp && y > 0 {
                recon[row_off - stride + x - bpp]
            } else {
                0
            };
            recon[row_off + x] = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((u16::from(a) + u16::from(b)) / 2) as u8),
                4 => {
                    let p = i32::from(a) + i32::from(b) - i32::from(c);
                    let pa = (p - i32::from(a)).abs();
                    let pb = (p - i32::from(b)).abs();
                    let pc = (p - i32::from(c)).abs();
                    let pr = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    src[x].wrapping_add(pr)
                }
                other => panic!("{ctx}: unknown PNG filter {other}"),
            };
        }
    }

    let npix = (w as usize) * (h as usize);
    let mut vals = Vec::with_capacity(npix);
    let mut mask = if channels == 2 {
        Some(Vec::with_capacity(npix))
    } else {
        None
    };
    for i in 0..npix {
        let off = i * bpp;
        vals.push(u16::from_be_bytes([recon[off], recon[off + 1]]));
        if let Some(ref mut m) = mask {
            let a = u16::from_be_bytes([recon[off + 2], recon[off + 3]]);
            m.push(a > 0);
        }
    }
    (w, h, color_type, vals, mask)
}

fn png_ihdr(bytes: &[u8]) -> (u32, u32, u8, u8) {
    assert!(bytes.len() >= 26 && &bytes[..8] == b"\x89PNG\r\n\x1a\n");
    (
        u32::from_be_bytes(bytes[16..20].try_into().unwrap()),
        u32::from_be_bytes(bytes[20..24].try_into().unwrap()),
        bytes[24],
        bytes[25],
    )
}

fn quadkey(t: TileCoord) -> String {
    let mut s = String::with_capacity(t.z as usize);
    for i in (0..t.z).rev() {
        let mut digit = 0u8;
        if (t.x >> i) & 1 != 0 {
            digit += 1;
        }
        if (t.y >> i) & 1 != 0 {
            digit += 2;
        }
        s.push((b'0' + digit) as char);
    }
    s
}

fn encode_url_param(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn run_with_stack<F, Fut>(f: F)
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()>,
{
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio rt")
                .block_on(f());
        })
        .expect("spawn test thread")
        .join()
        .unwrap();
}

async fn get_ok(engine: &Arc<cogzilla_server::engine::TileEngine>, uri: &str) -> bytes::Bytes {
    let resp = Box::pin(get(engine, uri)).await;
    assert_eq!(
        resp.status,
        StatusCode::OK,
        "GET {uri} failed with {}: {}",
        resp.status,
        String::from_utf8_lossy(&resp.body)
    );
    resp.body
}

// ---------------------------------------------------------------------------
// Invariant 1: Cross-Format Value & Mask Parity
// ---------------------------------------------------------------------------

struct FormatFixture {
    name: &'static str,
    path: std::path::PathBuf,
    expected: TypedArray,
    expected_valid: Vec<bool>,
    expected_nodata_str: Option<&'static str>,
    expected_absent_fill: Option<TypedArray>, // 1-element array with expected nodata fill when return_mask=false
    bands: usize,
    check_u16_png: bool,
}

#[test]
fn invariant_1_cross_format_value_and_mask_parity() {
    run_with_stack(|| async {
        let tmp = TempDir::new("1739_inv1_formats");
        let engine = test_engine();
        let w = 4usize;
        let h = 4usize;
        let bbox = [0.0, 0.0, 4.0, 4.0];
        let bbox_q = "0,0,4,4";
        let mut fixtures: Vec<FormatFixture> = Vec::new();

        // 1. Int16 with nodata = -9999
        {
            let vals: Vec<i16> = vec![
                -9999, 0, 17, 32000, -1234, -9999, 42, 100, 500, -1, 0, -9999, 10, 20, 30, 40,
            ];
            let valid: Vec<bool> = vals.iter().map(|&v| v != -9999).collect();
            let p = tmp.join("i16_nd.tif");
            let bytes = FixtureGeoTiffBuilder::new(w as u32, h as u32)
                .bounds(bbox)
                .nodata(Some(-9999.0))
                .build_raw(1, GeoTiffSample::I16, GeoTiffLayout::Chunky, |b| {
                    for &v in &vals {
                        b.put_i16_le(v);
                    }
                });
            fs::write(&p, bytes).unwrap();
            fixtures.push(FormatFixture {
                name: "i16_nodata_neg9999",
                path: p,
                expected: TypedArray::I16(vals),
                expected_valid: valid,
                expected_nodata_str: Some("-9999"),
                expected_absent_fill: Some(TypedArray::I16(vec![-9999])),
                bands: 1,
                check_u16_png: false,
            });
        }

        // 2. UInt16 with nodata = 0 (also checks 16-bit PNG parity!)
        {
            let vals: Vec<u16> = vec![
                0, 1, 256, 65535, 1000, 0, 4096, 12345, 500, 600, 700, 0, 10, 20, 30, 40,
            ];
            let valid: Vec<bool> = vals.iter().map(|&v| v != 0).collect();
            let p = tmp.join("u16_nd0.tif");
            GeoTiffBuilder::new(w as u32, h as u32)
                .bps(16)
                .sample_format(1)
                .nodata("0")
                .geo_4326_bbox(bbox)
                .pixels_u16(&vals)
                .write(&p);
            fixtures.push(FormatFixture {
                name: "u16_nodata_0",
                path: p,
                expected: TypedArray::U16(vals),
                expected_valid: valid,
                expected_nodata_str: Some("0"),
                expected_absent_fill: Some(TypedArray::U16(vec![0])),
                bands: 1,
                check_u16_png: true,
            });
        }

        // 3. Int32 > 2^24 (f32 ULP == 8.0) with nodata = -9999
        {
            let vals: Vec<i32> = vec![
                -9999,
                100_000_001,
                100_000_002,
                100_000_003,
                100_000_005,
                -9999,
                100_000_007,
                100_000_009,
                100_000_011,
                100_000_013,
                100_000_015,
                -9999,
                100_000_017,
                100_000_019,
                100_000_021,
                100_000_023,
            ];
            let valid: Vec<bool> = vals.iter().map(|&v| v != -9999).collect();
            let p = tmp.join("i32_wide.tif");
            GeoTiffBuilder::new(w as u32, h as u32)
                .bps(32)
                .sample_format(2)
                .nodata("-9999")
                .geo_4326_bbox(bbox)
                .pixels_i32(&vals)
                .write(&p);
            fixtures.push(FormatFixture {
                name: "i32_wide",
                path: p,
                expected: TypedArray::I32(vals),
                expected_valid: valid,
                expected_nodata_str: Some("-9999"),
                expected_absent_fill: Some(TypedArray::I32(vec![-9999])),
                bands: 1,
                check_u16_png: false,
            });
        }

        // 4. UInt32 > 2^24 (f32 ULP == 16.0) with nodata = 0
        {
            let vals: Vec<u32> = vec![
                0,
                200_000_001,
                200_000_003,
                200_000_005,
                200_000_007,
                0,
                200_000_009,
                200_000_011,
                200_000_013,
                200_000_015,
                200_000_017,
                0,
                200_000_019,
                200_000_021,
                200_000_023,
                200_000_025,
            ];
            let valid: Vec<bool> = vals.iter().map(|&v| v != 0).collect();
            let p = tmp.join("u32_wide.tif");
            let bytes = FixtureGeoTiffBuilder::new(w as u32, h as u32)
                .bounds(bbox)
                .nodata(Some(0.0))
                .build_raw(1, GeoTiffSample::U32, GeoTiffLayout::Chunky, |b| {
                    for &v in &vals {
                        b.put_u32_le(v);
                    }
                });
            fs::write(&p, bytes).unwrap();
            fixtures.push(FormatFixture {
                name: "u32_wide",
                path: p,
                expected: TypedArray::U32(vals),
                expected_valid: valid,
                expected_nodata_str: Some("0"),
                expected_absent_fill: Some(TypedArray::U32(vec![0])),
                bands: 1,
                check_u16_png: false,
            });
        }

        // 5. Int64 > 2^53 (adjacent 2^53 and 2^53+1, nodata = 2^53+5)
        {
            let base: i64 = 1i64 << 53;
            let nd: i64 = base + 5;
            let vals: Vec<i64> = vec![
                nd,
                base,
                base + 1,
                base + 2,
                base + 3,
                nd,
                base + 7,
                base + 9,
                base + 11,
                base + 13,
                base + 15,
                nd,
                base + 17,
                base + 19,
                base + 21,
                base + 23,
            ];
            let valid: Vec<bool> = vals.iter().map(|&v| v != nd).collect();
            let p = tmp.join("i64_exact.tif");
            let bytes = FixtureGeoTiffBuilder::new(w as u32, h as u32)
                .bounds(bbox)
                .nodata_str("9007199254740997")
                .build_raw(1, GeoTiffSample::I64, GeoTiffLayout::Planar, |b| {
                    for &v in &vals {
                        b.put_i64_le(v);
                    }
                });
            fs::write(&p, bytes).unwrap();
            fixtures.push(FormatFixture {
                name: "i64_exact_gt_2p53",
                path: p,
                expected: TypedArray::I64(vals),
                expected_valid: valid,
                expected_nodata_str: Some("9007199254740997"),
                expected_absent_fill: Some(TypedArray::I64(vec![nd])),
                bands: 1,
                check_u16_png: false,
            });
        }

        // 6. UInt64 > 2^53 (adjacent 2^53 and 2^53+1, nodata = 2^53+5)
        {
            let base: u64 = 1u64 << 53;
            let nd: u64 = base + 5;
            let vals: Vec<u64> = vec![
                nd,
                base,
                base + 1,
                base + 2,
                base + 3,
                nd,
                base + 7,
                base + 9,
                base + 11,
                base + 13,
                base + 15,
                nd,
                base + 17,
                base + 19,
                base + 21,
                base + 23,
            ];
            let valid: Vec<bool> = vals.iter().map(|&v| v != nd).collect();
            let p = tmp.join("u64_exact.tif");
            let bytes = FixtureGeoTiffBuilder::new(w as u32, h as u32)
                .bounds(bbox)
                .nodata_str("9007199254740997")
                .build_raw(1, GeoTiffSample::U64, GeoTiffLayout::Planar, |b| {
                    for &v in &vals {
                        b.put_u64_le(v);
                    }
                });
            fs::write(&p, bytes).unwrap();
            fixtures.push(FormatFixture {
                name: "u64_exact_gt_2p53",
                path: p,
                expected: TypedArray::U64(vals),
                expected_valid: valid,
                expected_nodata_str: Some("9007199254740997"),
                expected_absent_fill: Some(TypedArray::U64(vec![nd])),
                bands: 1,
                check_u16_png: false,
            });
        }

        // 7. Float32 with NaN nodata
        {
            let vals: Vec<f32> = vec![
                f32::NAN,
                0.0,
                -12.5,
                42.25,
                1.5,
                f32::NAN,
                99.75,
                -0.125,
                3.25,
                4.5,
                5.75,
                f32::NAN,
                10.0,
                20.0,
                30.0,
                40.0,
            ];
            let valid: Vec<bool> = vals.iter().map(|v| !v.is_nan()).collect();
            let p = tmp.join("f32_nan.tif");
            GeoTiffBuilder::new(w as u32, h as u32)
                .bps(32)
                .sample_format(3)
                .nodata("nan")
                .geo_4326_bbox(bbox)
                .pixels_f32(&vals)
                .write(&p);
            fixtures.push(FormatFixture {
                name: "f32_nan_nodata",
                path: p,
                expected: TypedArray::F32(vals),
                expected_valid: valid,
                expected_nodata_str: Some("nan"),
                expected_absent_fill: Some(TypedArray::F32(vec![f32::NAN])),
                bands: 1,
                check_u16_png: false,
            });
        }

        // 8. Float64 > 1e9 (f32 ULP == 64.0) with nodata = -9999.0
        {
            let vals: Vec<f64> = vec![
                -9999.0,
                1_000_000_000.125,
                1_000_000_000.25,
                1_000_000_000.375,
                1_000_000_000.5,
                -9999.0,
                1_000_000_000.625,
                1_000_000_000.75,
                1_000_000_000.875,
                1_000_000_001.0,
                1_000_000_001.125,
                -9999.0,
                1_000_000_001.25,
                1_000_000_001.375,
                1_000_000_001.5,
                1_000_000_001.625,
            ];
            let valid: Vec<bool> = vals.iter().map(|&v| v != -9999.0).collect();
            let p = tmp.join("f64_wide.tif");
            GeoTiffBuilder::new(w as u32, h as u32)
                .bps(64)
                .sample_format(3)
                .nodata("-9999")
                .geo_4326_bbox(bbox)
                .pixels_f64(&vals)
                .write(&p);
            fixtures.push(FormatFixture {
                name: "f64_wide_gt_1e9",
                path: p,
                expected: TypedArray::F64(vals),
                expected_valid: valid,
                expected_nodata_str: Some("-9999"),
                expected_absent_fill: Some(TypedArray::F64(vec![-9999.0])),
                bands: 1,
                check_u16_png: false,
            });
        }

        // 9. Internal 1-bit mask IFD (no GDAL_NODATA tag; pixel value 0 is VALID at index 1, INVALID at index 0)
        {
            let raw_f64: Vec<f64> = vec![
                f64::NAN,
                0.0,
                15.0,
                25.0,
                35.0,
                f64::NAN,
                45.0,
                55.0,
                65.0,
                75.0,
                85.0,
                f64::NAN,
                95.0,
                105.0,
                115.0,
                125.0,
            ];
            let expected_i16: Vec<i16> = raw_f64
                .iter()
                .map(|&v| if v.is_nan() { 0 } else { v as i16 })
                .collect();
            let valid: Vec<bool> = raw_f64.iter().map(|v| !v.is_nan()).collect();
            let p = tmp.join("i16_mask_ifd.tif");
            let bytes = write_geotiff_typed_f64_with_nodata_and_options(
                &raw_f64,
                1,
                SampleType::Int16,
                None,
                GeoTiffGridSpec {
                    width: w as u32,
                    height: h as u32,
                    bbox,
                    epsg: 4326,
                    return_mask: true,
                    options: GeoTiffWriteOptions::default(),
                },
            );
            fs::write(&p, bytes).unwrap();
            fixtures.push(FormatFixture {
                name: "i16_internal_mask_ifd",
                path: p,
                expected: TypedArray::I16(expected_i16),
                expected_valid: valid,
                expected_nodata_str: None,
                expected_absent_fill: Some(TypedArray::I16(vec![0])),
                bands: 1,
                check_u16_png: false,
            });
        }

        // 10. Planar 2-band Int32 > 2^24 with nodata = -9999
        {
            let b1: Vec<i32> = vec![
                -9999,
                100_000_001,
                100_000_002,
                100_000_003,
                100_000_004,
                -9999,
                100_000_006,
                100_000_007,
                100_000_008,
                100_000_009,
                100_000_010,
                -9999,
                100_000_012,
                100_000_013,
                100_000_014,
                100_000_015,
            ];
            let b2: Vec<i32> = vec![
                -9999,
                200_000_001,
                200_000_002,
                200_000_003,
                200_000_004,
                -9999,
                200_000_006,
                200_000_007,
                200_000_008,
                200_000_009,
                200_000_010,
                -9999,
                200_000_012,
                200_000_013,
                200_000_014,
                200_000_015,
            ];
            let valid: Vec<bool> = b1.iter().map(|&v| v != -9999).collect();
            let mut chw = b1.clone();
            chw.extend_from_slice(&b2);
            let p = tmp.join("i32_planar_2band.tif");
            let b1_bytes: Vec<u8> = b1.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b2_bytes: Vec<u8> = b2.iter().flat_map(|v| v.to_le_bytes()).collect();
            GeoTiffBuilder::new(w as u32, h as u32)
                .bands(2)
                .bps(32)
                .sample_format(2)
                .planar(2)
                .nodata("-9999")
                .geo_4326_bbox(bbox)
                .tiles_bytes(vec![b1_bytes, b2_bytes])
                .write(&p);
            fixtures.push(FormatFixture {
                name: "i32_planar_2band",
                path: p,
                expected: TypedArray::I32(chw),
                expected_valid: valid,
                expected_nodata_str: Some("-9999"),
                expected_absent_fill: Some(TypedArray::I32(vec![-9999])),
                bands: 2,
                check_u16_png: false,
            });
        }

        for fx in &fixtures {
            let u = encode_url_param(&fx.path.to_string_lossy());
            let base_q = format!("url={u}&resampling=nearest");

            // --- A. return_mask=true: GeoTIFF vs NPY ---
            let tif_m = decode_typed_geotiff(
                &get_ok(
                    &engine,
                    &format!("/cog/bbox/{bbox_q}/{w}x{h}.tif?{base_q}&return_mask=true"),
                )
                .await,
                &format!("{} tif return_mask=true", fx.name),
            );
            let npy_m = decode_typed_npy(
                &get_ok(
                    &engine,
                    &format!("/cog/bbox/{bbox_q}/{w}x{h}.npy?{base_q}&return_mask=true"),
                )
                .await,
                fx.bands,
                w,
                h,
                true,
                &format!("{} npy return_mask=true", fx.name),
            );

            assert_eq!(
                tif_m.data.dtype_tag(),
                fx.expected.dtype_tag(),
                "{}: tif dtype drift",
                fx.name
            );
            assert_eq!(
                npy_m.data.dtype_tag(),
                fx.expected.dtype_tag(),
                "{}: npy dtype drift",
                fx.name
            );
            assert_eq!(
                tif_m.valid, fx.expected_valid,
                "{}: tif mask != expected",
                fx.name
            );
            assert_eq!(
                npy_m.mask.as_ref().unwrap(),
                &fx.expected_valid,
                "{}: npy mask != expected",
                fx.name
            );
            assert_eq!(
                tif_m.valid,
                *npy_m.mask.as_ref().unwrap(),
                "{}: tif vs npy mask drift",
                fx.name
            );

            // Verify valid pixels match ground truth bit-for-bit across formats,
            // and masked pixels in NPY return_mask=true are NaN (float) or 0 (int).
            let npix = w * h;
            for b in 0..fx.bands {
                for i in 0..npix {
                    let idx = b * npix + i;
                    let (x, y) = (i % w, i / w);
                    if fx.expected_valid[i] {
                        assert!(
                            tif_m.data.elem_exact_eq(&fx.expected, idx),
                            "fixture={} format=tif(mask=true) band={b} xy=({x},{y}) expected={} actual={}",
                            fx.name,
                            fx.expected.get_str(idx),
                            tif_m.data.get_str(idx)
                        );
                        assert!(
                            npy_m.data.elem_exact_eq(&fx.expected, idx),
                            "fixture={} format=npy(mask=true) band={b} xy=({x},{y}) expected={} actual={}",
                            fx.name,
                            fx.expected.get_str(idx),
                            npy_m.data.get_str(idx)
                        );
                    } else {
                        match &npy_m.data {
                            TypedArray::F32(v) => assert!(
                                v[idx].is_nan(),
                                "fixture={} format=npy(mask=true) xy=({x},{y}) masked f32 should be NaN, got {}",
                                fx.name,
                                v[idx]
                            ),
                            TypedArray::F64(v) => assert!(
                                v[idx].is_nan(),
                                "fixture={} format=npy(mask=true) xy=({x},{y}) masked f64 should be NaN, got {}",
                                fx.name,
                                v[idx]
                            ),
                            other => assert_eq!(
                                other.get_f64(idx),
                                0.0,
                                "fixture={} format=npy(mask=true) xy=({x},{y}) masked int should be 0, got {}",
                                fx.name,
                                other.get_str(idx)
                            ),
                        }
                    }
                }
            }

            // --- B. return_mask=false: GeoTIFF vs NPY ---
            let tif_nm = decode_typed_geotiff(
                &get_ok(
                    &engine,
                    &format!("/cog/bbox/{bbox_q}/{w}x{h}.tif?{base_q}&return_mask=false"),
                )
                .await,
                &format!("{} tif return_mask=false", fx.name),
            );
            let npy_nm = decode_typed_npy(
                &get_ok(
                    &engine,
                    &format!("/cog/bbox/{bbox_q}/{w}x{h}.npy?{base_q}&return_mask=false"),
                )
                .await,
                fx.bands,
                w,
                h,
                false,
                &format!("{} npy return_mask=false", fx.name),
            );
            assert!(
                !tif_nm.has_mask_ifd && !tif_nm.has_alpha_band,
                "{}: return_mask=false must omit mask/alpha",
                fx.name
            );
            if let Some(exp_nd) = fx.expected_nodata_str {
                let got_nd = tif_nm.nodata_str.as_deref().unwrap_or("");
                if exp_nd.eq_ignore_ascii_case("nan") {
                    assert!(
                        got_nd.eq_ignore_ascii_case("nan"),
                        "{}: tif nodata should be nan, got {got_nd:?}",
                        fx.name
                    );
                } else {
                    assert_eq!(
                        got_nd.trim(),
                        exp_nd,
                        "{}: tif GDAL_NODATA tag mismatch",
                        fx.name
                    );
                }
            }
            if let Some(ref fill) = fx.expected_absent_fill {
                for b in 0..fx.bands {
                    for i in 0..npix {
                        let idx = b * npix + i;
                        let (x, y) = (i % w, i / w);
                        if fx.expected_valid[i] {
                            assert!(
                                tif_nm.data.elem_exact_eq(&fx.expected, idx),
                                "fixture={} format=tif(mask=false) band={b} xy=({x},{y}) expected={} actual={}",
                                fx.name,
                                fx.expected.get_str(idx),
                                tif_nm.data.get_str(idx)
                            );
                            assert!(
                                npy_nm.data.elem_exact_eq(&fx.expected, idx),
                                "fixture={} format=npy(mask=false) band={b} xy=({x},{y}) expected={} actual={}",
                                fx.name,
                                fx.expected.get_str(idx),
                                npy_nm.data.get_str(idx)
                            );
                        } else {
                            let matches_fill = |arr: &TypedArray| match (arr, fill) {
                                (TypedArray::U8(a), TypedArray::U8(f)) => a[idx] == f[0],
                                (TypedArray::I16(a), TypedArray::I16(f)) => a[idx] == f[0],
                                (TypedArray::U16(a), TypedArray::U16(f)) => a[idx] == f[0],
                                (TypedArray::I32(a), TypedArray::I32(f)) => a[idx] == f[0],
                                (TypedArray::U32(a), TypedArray::U32(f)) => a[idx] == f[0],
                                (TypedArray::I64(a), TypedArray::I64(f)) => a[idx] == f[0],
                                (TypedArray::U64(a), TypedArray::U64(f)) => a[idx] == f[0],
                                (TypedArray::F32(a), TypedArray::F32(f)) => {
                                    (a[idx].is_nan() && f[0].is_nan()) || a[idx] == f[0]
                                }
                                (TypedArray::F64(a), TypedArray::F64(f)) => {
                                    (a[idx].is_nan() && f[0].is_nan()) || a[idx] == f[0]
                                }
                                _ => false,
                            };
                            assert!(
                                matches_fill(&npy_nm.data),
                                "fixture={} format=npy(mask=false) band={b} xy=({x},{y}) absent fill expected={} actual={}",
                                fx.name,
                                fill.get_str(0),
                                npy_nm.data.get_str(idx)
                            );
                            assert!(
                                matches_fill(&tif_nm.data),
                                "fixture={} format=tif(mask=false) band={b} xy=({x},{y}) absent fill expected={} actual={}",
                                fx.name,
                                fill.get_str(0),
                                tif_nm.data.get_str(idx)
                            );
                        }
                    }
                }
            }

            // --- C. RawF32 (.f32): single-band maskless f32 matches expected cast to f32 ---
            if fx.bands == 1 {
                let raw_f32 = decode_raw_f32(
                    &get_ok(&engine, &format!("/cog/bbox/{bbox_q}/{w}x{h}.f32?{base_q}")).await,
                    npix,
                    &format!("{} .f32", fx.name),
                );
                for i in 0..npix {
                    let (x, y) = (i % w, i / w);
                    if fx.expected_valid[i] {
                        let exp_f32 = fx.expected.get_f64(i) as f32;
                        assert_eq!(
                            raw_f32[i], exp_f32,
                            "fixture={} format=f32 xy=({x},{y}) expected={exp_f32} actual={}",
                            fx.name, raw_f32[i]
                        );
                    } else {
                        assert!(
                            raw_f32[i].is_nan(),
                            "fixture={} format=f32 xy=({x},{y}) invalid pixel should be NaN, got {}",
                            fx.name,
                            raw_f32[i]
                        );
                    }
                }
            }

            // --- D. 16-bit PNG parity for UInt16 ---
            if fx.check_u16_png {
                let (pw, ph, _ct, vals, mask) = decode_png_u16(
                    &get_ok(
                        &engine,
                        &format!("/cog/bbox/{bbox_q}/{w}x{h}.png?{base_q}&return_mask=true"),
                    )
                    .await,
                    &format!("{} 16-bit png", fx.name),
                );
                assert_eq!((pw as usize, ph as usize), (w, h));
                let m = mask.expect(
                    "16-bit PNG with return_mask=true and nodata must include alpha channel",
                );
                assert_eq!(
                    m, fx.expected_valid,
                    "{}: 16-bit png mask mismatch",
                    fx.name
                );
                if let TypedArray::U16(ref exp) = fx.expected {
                    for i in 0..npix {
                        if fx.expected_valid[i] {
                            assert_eq!(vals[i], exp[i], "fixture={} format=png16 idx={i}", fx.name);
                        }
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Invariant 2: Cross-Route Equivalence (/cog, /stac, /mosaicjson, /mosaic/{name}, /mosaic/tiles)
// ---------------------------------------------------------------------------

#[test]
fn invariant_2_cross_route_equivalence() {
    run_with_stack(|| async {
        let tmp = TempDir::new("1739_inv2_routes");
        let engine = test_engine();
        let tile = TileCoord::new(10, 164, 396);
        let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
        let bbox_3857 = [min_x, min_y, max_x, max_y];

        let w = 16usize;
        let h = 16usize;
        let mut f64_vals = Vec::with_capacity(w * h);
        let mut i32_vals = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                if (5..9).contains(&x) && (5..9).contains(&y) {
                    f64_vals.push(-9999.0);
                    i32_vals.push(-9999);
                } else {
                    f64_vals.push(1_000_000_000.0 + (x as f64) * 0.125 + (y as f64) * 0.0625);
                    i32_vals.push(100_000_000 + (x as i32) * 3 + (y as i32) * 37);
                }
            }
        }

        let p_f64 = tmp.join("route_f64.tif");
        GeoTiffBuilder::new(w as u32, h as u32)
            .bps(64)
            .sample_format(3)
            .nodata("-9999")
            .geo_bbox(3857, bbox_3857)
            .pixels_f64(&f64_vals)
            .write(&p_f64);

        let p_i32 = tmp.join("route_i32.tif");
        GeoTiffBuilder::new(w as u32, h as u32)
            .bps(32)
            .sample_format(2)
            .nodata("-9999")
            .geo_bbox(3857, bbox_3857)
            .pixels_i32(&i32_vals)
            .write(&p_i32);

        // Register STAC items, MosaicJSON files, and named mosaics for each fixture
        for (tag, path) in [("f64_wide", &p_f64), ("i32_wide", &p_i32)] {
            let stac_path = tmp.join(format!("stac_{tag}.json"));
            write_stac_item_json(
                &stac_path,
                tag,
                [-180.0, -85.0, 180.0, 85.0],
                &[("data", path)],
            );

            let mj_doc = json!({
                "mosaicjson": "0.0.3",
                "minzoom": 0,
                "maxzoom": 18,
                "quadkey_zoom": tile.z,
                "bounds": [-180.0, -85.0, 180.0, 85.0],
                "tiles": {
                    quadkey(tile): [path.to_string_lossy().as_ref()]
                }
            });
            let mj_path = tmp.join(format!("mj_{tag}.json"));
            fs::write(&mj_path, serde_json::to_vec(&mj_doc).unwrap()).unwrap();

            let named = format!("inv2_{tag}");
            let (reg_st, reg_body) = post_json(
                &engine,
                "/mosaic/register",
                &json!({ "name": named, "catalog": mj_doc }),
            )
            .await;
            assert_eq!(reg_st, StatusCode::OK, "register {named}: {reg_body}");

            let q_cog = encode_url_param(&path.to_string_lossy());
            let q_stac = encode_url_param(&stac_path.to_string_lossy());
            let q_mj = encode_url_param(&mj_path.to_string_lossy());
            let zxy = format!("WebMercatorQuad/{}/{}/{}", tile.z, tile.x, tile.y);

            for ext in ["npy", "tif"] {
                let routes: [(&str, String); 5] = [
                    (
                        "cog",
                        format!(
                            "/cog/tiles/{zxy}.{ext}?url={q_cog}&tilesize=64&resampling=nearest"
                        ),
                    ),
                    (
                        "stac",
                        format!(
                            "/stac/tiles/{zxy}.{ext}?url={q_stac}&assets=data&tilesize=64&resampling=nearest"
                        ),
                    ),
                    (
                        "mosaicjson",
                        format!(
                            "/mosaicjson/tiles/{zxy}.{ext}?url={q_mj}&tilesize=64&resampling=nearest"
                        ),
                    ),
                    (
                        "mosaic_named",
                        format!("/mosaic/{named}/tiles/{zxy}.{ext}?tilesize=64&resampling=nearest"),
                    ),
                    (
                        "mosaic_dynamic",
                        format!(
                            "/mosaic/tiles/{zxy}.{ext}?url={q_cog}&tilesize=64&resampling=nearest"
                        ),
                    ),
                ];

                let cog_bytes = get_ok(&engine, &routes[0].1).await;
                if ext == "npy" {
                    let ref_npy =
                        decode_typed_npy(&cog_bytes, 1, 64, 64, true, &format!("{tag} cog npy"));
                    // Verify /cog itself against independent source-derived ground truth (16->64 nearest maps (x,y) -> (x/4, y/4))
                    let ref_mask = ref_npy.mask.as_ref().unwrap();
                    for py in 0..64usize {
                        for px in 0..64usize {
                            let i = py * 64 + px;
                            let sx = px / 4;
                            let sy = py / 4;
                            let exp_valid = !((5..9).contains(&sx) && (5..9).contains(&sy));
                            assert_eq!(
                                ref_mask[i], exp_valid,
                                "{tag}: cog mask != source truth at ({px},{py})"
                            );
                            if exp_valid {
                                if tag == "f64_wide" {
                                    let exp = 1_000_000_000.0
                                        + (sx as f64) * 0.125
                                        + (sy as f64) * 0.0625;
                                    assert_eq!(
                                        ref_npy.data.get_f64(i),
                                        exp,
                                        "{tag}: cog f64 != source truth at ({px},{py})"
                                    );
                                } else {
                                    let exp =
                                        (100_000_000 + (sx as i32) * 3 + (sy as i32) * 37) as f64;
                                    assert_eq!(
                                        ref_npy.data.get_f64(i),
                                        exp,
                                        "{tag}: cog i32 != source truth at ({px},{py})"
                                    );
                                }
                            }
                        }
                    }
                    for (rname, uri) in &routes[1..] {
                        let got_bytes = get_ok(&engine, uri).await;
                        let got_npy = decode_typed_npy(
                            &got_bytes,
                            1,
                            64,
                            64,
                            true,
                            &format!("{tag} {rname} npy"),
                        );
                        assert_eq!(got_npy.descr, ref_npy.descr, "{tag}: {rname} vs cog descr");
                        assert_eq!(got_npy.mask, ref_npy.mask, "{tag}: {rname} vs cog mask");
                        for i in 0..4096 {
                            assert!(
                                got_npy.data.elem_exact_eq(&ref_npy.data, i),
                                "fixture={tag} route={rname} format=npy idx={i} expected={} actual={}",
                                ref_npy.data.get_str(i),
                                got_npy.data.get_str(i)
                            );
                        }
                    }
                } else {
                    let ref_tif = decode_typed_geotiff(&cog_bytes, &format!("{tag} cog tif"));
                    for (rname, uri) in &routes[1..] {
                        let got_bytes = get_ok(&engine, uri).await;
                        let got_tif =
                            decode_typed_geotiff(&got_bytes, &format!("{tag} {rname} tif"));
                        assert_eq!(
                            got_tif.data.dtype_tag(),
                            ref_tif.data.dtype_tag(),
                            "{tag}: {rname} vs cog tif dtype"
                        );
                        assert_eq!(
                            got_tif.valid, ref_tif.valid,
                            "{tag}: {rname} vs cog tif mask"
                        );
                        for i in 0..4096 {
                            if ref_tif.valid[i] {
                                assert!(
                                    got_tif.data.elem_exact_eq(&ref_tif.data, i),
                                    "fixture={tag} route={rname} format=tif idx={i} expected={} actual={}",
                                    ref_tif.data.get_str(i),
                                    got_tif.data.get_str(i)
                                );
                            }
                        }
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Invariant 3: Scene-Order Commutativity & Heterogeneous Dtype Widening
// ---------------------------------------------------------------------------

#[test]
fn invariant_3_mosaic_scene_order_commutativity_and_dtype_widening() {
    run_with_stack(|| async {
        let tmp = TempDir::new("1739_inv3_commute");
        let engine = test_engine();
        let tile = TileCoord::new(10, 164, 396);
        let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
        let bbox = [min_x, min_y, max_x, max_y];

        // 2x2 grid covering the tile exactly:
        //   px 0 (overlap): valid in BOTH A and B
        //   px 1 (A only):  valid in A, nodata in B
        //   px 2 (B only):  nodata in A, valid in B
        //   px 3 (shared):  nodata in BOTH A and B
        let w = 2u32;
        let h = 2u32;

        // Pair 1: UInt16 + UInt32 -> widens to UInt32
        let p_u16 = tmp.join("c_u16.tif");
        GeoTiffBuilder::new(w, h)
            .bps(16)
            .sample_format(1)
            .nodata("0")
            .geo_bbox(3857, bbox)
            .pixels_u16(&[1000, 2000, 0, 0])
            .write(&p_u16);

        let p_u32 = tmp.join("c_u32.tif");
        let bytes_u32 = FixtureGeoTiffBuilder::new(w, h)
            .epsg(3857)
            .bounds(bbox)
            .nodata(Some(0.0))
            .build_raw(1, GeoTiffSample::U32, GeoTiffLayout::Chunky, |buf| {
                for v in [200_000_002u32, 0, 200_000_010, 0] {
                    buf.put_u32_le(v);
                }
            });
        fs::write(&p_u32, bytes_u32).unwrap();

        // Pair 2: Int32 + UInt32 -> widens to Int64!
        let p_i32 = tmp.join("c_i32.tif");
        GeoTiffBuilder::new(w, h)
            .bps(32)
            .sample_format(2)
            .nodata("-9999")
            .geo_bbox(3857, bbox)
            .pixels_i32(&[-500, 100_000_001, -9999, -9999])
            .write(&p_i32);

        // Pair 3: Int16 + Float64 > 1e9 -> widens to Float64
        let p_i16 = tmp.join("c_i16.tif");
        let bytes_i16 = FixtureGeoTiffBuilder::new(w, h)
            .epsg(3857)
            .bounds(bbox)
            .nodata(Some(-9999.0))
            .build_raw(1, GeoTiffSample::I16, GeoTiffLayout::Chunky, |buf| {
                for v in [100i16, -200, -9999, -9999] {
                    buf.put_i16_le(v);
                }
            });
        fs::write(&p_i16, bytes_i16).unwrap();

        let p_f64 = tmp.join("c_f64.tif");
        GeoTiffBuilder::new(w, h)
            .bps(64)
            .sample_format(3)
            .nodata("-9999")
            .geo_bbox(3857, bbox)
            .pixels_f64(&[1_000_000_000.5, -9999.0, 1_000_000_002.25, -9999.0])
            .write(&p_f64);

        type CommutePair<'a> = (
            &'a str,
            &'a Path,
            &'a Path,
            &'a str,
            [Option<f64>; 4],
            [Option<f64>; 4],
        );
        let pairs: [CommutePair<'_>; 3] = [
            (
                "u16_plus_u32",
                &p_u16,
                &p_u32,
                "<u4",
                [Some(1000.0), Some(2000.0), None, None],
                [Some(200_000_002.0), None, Some(200_000_010.0), None],
            ),
            (
                "i32_plus_u32_widens_i64",
                &p_i32,
                &p_u32,
                "<i8",
                [Some(-500.0), Some(100_000_001.0), None, None],
                [Some(200_000_002.0), None, Some(200_000_010.0), None],
            ),
            (
                "i16_plus_f64_wide",
                &p_i16,
                &p_f64,
                "<f8",
                [Some(100.0), Some(-200.0), None, None],
                [Some(1_000_000_000.5), None, Some(1_000_000_002.25), None],
            ),
        ];

        let modes = ["highest", "lowest", "mean", "median", "stdev", "count"];
        let zxy = format!("WebMercatorQuad/{}/{}/{}", tile.z, tile.x, tile.y);

        for (pair_name, a_path, b_path, exp_descr, a_vals, b_vals) in pairs {
            let qa = encode_url_param(&a_path.to_string_lossy());
            let qb = encode_url_param(&b_path.to_string_lossy());
            for mode in modes {
                let uri_ab = format!(
                    "/mosaic/tiles/{zxy}.npy?url={qa}&url={qb}&tilesize=64&resampling=nearest&pixel_selection={mode}"
                );
                let uri_ba = format!(
                    "/mosaic/tiles/{zxy}.npy?url={qb}&url={qa}&tilesize=64&resampling=nearest&pixel_selection={mode}"
                );

                let npy_ab = decode_typed_npy(
                    &get_ok(&engine, &uri_ab).await,
                    1,
                    64,
                    64,
                    true,
                    &format!("{pair_name} {mode} AB"),
                );
                let npy_ba = decode_typed_npy(
                    &get_ok(&engine, &uri_ba).await,
                    1,
                    64,
                    64,
                    true,
                    &format!("{pair_name} {mode} BA"),
                );

                // 1. Order commutativity: (A, B) == (B, A) on dtype, mask, and every pixel!
                assert_eq!(
                    npy_ab.descr, npy_ba.descr,
                    "{pair_name} {mode}: AB vs BA descr drift"
                );
                assert_eq!(
                    npy_ab.mask, npy_ba.mask,
                    "{pair_name} {mode}: AB vs BA mask drift"
                );
                for i in 0..4096 {
                    assert!(
                        npy_ab.data.elem_exact_eq(&npy_ba.data, i),
                        "pair={pair_name} mode={mode} px={i} AB={} BA={}",
                        npy_ab.data.get_str(i),
                        npy_ba.data.get_str(i)
                    );
                }

                // 2. Dtype widening check: count/stdev have fixed numeric dtypes; value-preserving modes widen.
                if !matches!(mode, "count" | "stdev") {
                    assert_eq!(
                        npy_ab.descr, exp_descr,
                        "pair={pair_name} mode={mode}: expected widened descr {exp_descr}, got {}",
                        npy_ab.descr
                    );
                }

                // 3. Independent analytical expectation on the 4 quadrant centers (16,16), (48,16), (16,48), (48,48)
                let mask = npy_ab.mask.as_ref().unwrap();
                let is_int_out = !matches!(npy_ab.data, TypedArray::F32(_) | TypedArray::F64(_));
                let quad_px = [16 * 64 + 16, 16 * 64 + 48, 48 * 64 + 16, 48 * 64 + 48];
                for (q, &px_idx) in quad_px.iter().enumerate() {
                    let mut vs = Vec::new();
                    if let Some(v) = a_vals[q] {
                        vs.push(v);
                    }
                    if let Some(v) = b_vals[q] {
                        vs.push(v);
                    }

                    if mode == "count" {
                        assert!(
                            mask[px_idx],
                            "pair={pair_name} mode=count q={q} must be valid even when 0"
                        );
                        assert_eq!(
                            npy_ab.data.get_f64(px_idx),
                            vs.len() as f64,
                            "pair={pair_name} mode=count q={q}"
                        );
                        continue;
                    }

                    if vs.is_empty() {
                        assert!(
                            !mask[px_idx],
                            "pair={pair_name} mode={mode} q={q} shared hole must be invalid"
                        );
                        continue;
                    }
                    assert!(
                        mask[px_idx],
                        "pair={pair_name} mode={mode} q={q} must be valid"
                    );
                    let mut exp = match mode {
                        "highest" => vs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        "lowest" => vs.iter().copied().fold(f64::INFINITY, f64::min),
                        "mean" | "median" => vs.iter().sum::<f64>() / (vs.len() as f64),
                        "stdev" => {
                            let mean = vs.iter().sum::<f64>() / (vs.len() as f64);
                            let var = vs.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                                / (vs.len() as f64);
                            var.sqrt()
                        }
                        _ => unreachable!(),
                    };
                    if is_int_out && matches!(mode, "mean" | "median") {
                        exp = exp.trunc();
                    }
                    let got = npy_ab.data.get_f64(px_idx);
                    let tol = if mode == "stdev" {
                        1e-3 * exp.abs().max(1.0)
                    } else {
                        1e-6
                    };
                    assert!(
                        (got - exp).abs() <= tol,
                        "pair={pair_name} mode={mode} q={q} expected={exp} actual={got}"
                    );
                }
            }
        }

        // 4. 3-scene asymmetric mosaic where `mean` (40) != `median` (20) across all 6 permutations!
        let s1 = tmp.join("m3_s1.tif");
        let s2 = tmp.join("m3_s2.tif");
        let s3 = tmp.join("m3_s3.tif");
        GeoTiffBuilder::new(w, h)
            .bps(32)
            .sample_format(2)
            .nodata("-9999")
            .geo_bbox(3857, bbox)
            .pixels_i32(&[10, 10, -9999, -9999])
            .write(&s1);
        GeoTiffBuilder::new(w, h)
            .bps(32)
            .sample_format(2)
            .nodata("-9999")
            .geo_bbox(3857, bbox)
            .pixels_i32(&[20, 20, 20, -9999])
            .write(&s2);
        GeoTiffBuilder::new(w, h)
            .bps(32)
            .sample_format(2)
            .nodata("-9999")
            .geo_bbox(3857, bbox)
            .pixels_i32(&[90, -9999, 90, -9999])
            .write(&s3);
        let q1 = encode_url_param(&s1.to_string_lossy());
        let q2 = encode_url_param(&s2.to_string_lossy());
        let q3 = encode_url_param(&s3.to_string_lossy());
        let mean_123 = decode_typed_npy(&get_ok(&engine, &format!("/mosaic/tiles/{zxy}.npy?url={q1}&url={q2}&url={q3}&tilesize=64&resampling=nearest&pixel_selection=mean")).await, 1, 64, 64, true, "3scene mean 123");
        let mean_312 = decode_typed_npy(&get_ok(&engine, &format!("/mosaic/tiles/{zxy}.npy?url={q3}&url={q1}&url={q2}&tilesize=64&resampling=nearest&pixel_selection=mean")).await, 1, 64, 64, true, "3scene mean 312");
        let med_123 = decode_typed_npy(&get_ok(&engine, &format!("/mosaic/tiles/{zxy}.npy?url={q1}&url={q2}&url={q3}&tilesize=64&resampling=nearest&pixel_selection=median")).await, 1, 64, 64, true, "3scene median 123");
        let med_312 = decode_typed_npy(&get_ok(&engine, &format!("/mosaic/tiles/{zxy}.npy?url={q3}&url={q1}&url={q2}&tilesize=64&resampling=nearest&pixel_selection=median")).await, 1, 64, 64, true, "3scene median 312");
        let q0 = 16 * 64 + 16; // overlap of all 3: [10, 20, 90] -> mean=40, median=20
        assert_eq!(
            mean_123.data.get_f64(q0),
            40.0,
            "3-scene mean([10,20,90]) must be 40"
        );
        assert_eq!(
            mean_312.data.get_f64(q0),
            40.0,
            "3-scene mean permutation must be 40"
        );
        assert_eq!(
            med_123.data.get_f64(q0),
            20.0,
            "3-scene median([10,20,90]) must be 20"
        );
        assert_eq!(
            med_312.data.get_f64(q0),
            20.0,
            "3-scene median permutation must be 20"
        );
        assert_ne!(
            mean_123.data.get_f64(q0),
            med_123.data.get_f64(q0),
            "mean and median must differ on [10,20,90]"
        );
    });
}

// ---------------------------------------------------------------------------
// Invariant 4: Exact `unscale=true` Affine Law
// ---------------------------------------------------------------------------

fn decode_unscaled_array(
    body: &[u8],
    bands: usize,
    w: usize,
    h: usize,
    masked: bool,
    uri: &str,
) -> (Vec<f32>, Option<Vec<bool>>) {
    let (data, mask) = if uri.contains(".npy?") {
        let npy = decode_typed_npy(body, bands, w, h, masked, uri);
        (npy.data, npy.mask)
    } else {
        let tif = decode_typed_geotiff(body, uri);
        assert_eq!(tif.nodata_str, None, "{uri}");
        assert_eq!(tif.has_mask_ifd, masked, "{uri}");
        assert!(!tif.has_alpha_band, "{uri}");
        (tif.data, masked.then_some(tif.valid))
    };
    let TypedArray::F32(values) = data else {
        panic!("expected float32 for {uri}")
    };
    assert_eq!(values.len(), bands * w * h, "{uri}");
    (values, mask)
}

#[test]
fn unscale_int16_and_nan_nodata() {
    run_with_stack(|| async {
        let tmp = TempDir::new("3256_nodata_types");
        let engine = test_engine();
        let metadata = r#"<GDALMetadata><Item name="SCALE" role="scale" sample="1">0.01</Item></GDALMetadata>"#;
        let base = || {
            GeoTiffBuilder::new(2, 1)
                .bands(2)
                .gdal_metadata(metadata)
                .geo_4326_bbox([0., 0., 2., 1.])
        };
        let int = tmp.join("int16.tif");
        base()
            .bps(16)
            .sample_format(2)
            .nodata("-9999")
            .pixels_bytes(
                [1i16, -9999, 2, 300]
                    .into_iter()
                    .flat_map(i16::to_le_bytes)
                    .collect(),
            )
            .write(&int);
        let override_path = tmp.join("override.tif");
        base()
            .nodata("-9999")
            .pixels_f32(&[1., -50., 2., -9999.])
            .write(&override_path);
        let nan = tmp.join("nan.tif");
        base()
            .nodata("nan")
            .pixels_f32(&[1., f32::NAN, 2., 300.])
            .write(&nan);
        for ext in ["npy", "tif"] {
            for (path, query, expected, other) in [
                (&int, "", -99.99, 3.),
                (&nan, "", f32::NAN, 3.),
                (&override_path, "&nodata=-50", -0.5, -99.99),
            ] {
                let url = encode_url_param(&path.to_string_lossy());
                let uri = format!(
                    "/cog/preview/2x1.{ext}?url={url}&unscale=true&return_mask=true{query}"
                );
                let body = get_ok(&engine, &uri).await;
                let (values, mask) = decode_unscaled_array(&body, 2, 2, 1, true, &uri);
                assert_eq!(mask.unwrap(), [true, true], "{uri}");
                assert_eq!(&values[..2], &[1., 2.], "{uri}");
                assert!(
                    values[2] == expected || (values[2].is_nan() && expected.is_nan()),
                    "{uri}: {values:?}"
                );
                assert_eq!(values[3], other, "{uri}");
            }
        }
    });
}

// #3256: a valid dataset mask can hide missing samples in individual bands.
#[test]
fn unscale_partial_band_nodata_across_cog_routes() {
    run_with_stack(|| async {
        let tmp = TempDir::new("3256_partial_nodata");
        let engine = test_engine();
        // Exactly one WorldCRS84Quad tile. Each source row expands to 64 tile rows.
        let path = tmp.join("partial.tif");
        let nd = -9999.0;
        let rows = [[4., 5., 6.], [4., nd, 6.], [nd, 5., nd], [nd; 3]];
        GeoTiffBuilder::new(4, 4)
            .bands(3)
            .nodata("-9999")
            .gdal_metadata(
                r#"<GDALMetadata>
                <Item name="SCALE" role="scale" sample="0">-2</Item>
                <Item name="OFFSET" role="offset" sample="0">8</Item>
                <Item name="SCALE" role="scale" sample="1">2</Item>
                <Item name="OFFSET" role="offset" sample="1">-3</Item>
                <Item name="SCALE" role="scale" sample="2">0.5</Item>
                <Item name="OFFSET" role="offset" sample="2">1</Item>
            </GDALMetadata>"#,
            )
            .geo_4326_bbox([0., 0., 45., 45.])
            .pixels_f32(
                &rows
                    .iter()
                    .flat_map(|row| row.repeat(4))
                    .collect::<Vec<_>>(),
            )
            .write(&path);
        let url = encode_url_param(&path.to_string_lossy());
        let polygon = json!({"type":"Polygon","coordinates":[[[0,0],[45,0],[45,45],[0,45],[0,0]]]});
        let scaled = [
            [0., 7., 4.],
            [0., -20001., 4.],
            [20006., 7., -4998.5],
            [f32::NAN; 3],
        ];
        for (route, side) in [
            ("preview/4x4", 4),
            ("bbox/0,0,45,45/4x4", 4),
            ("feature/4x4", 4),
            ("tiles/WorldCRS84Quad/2/4/1", 256),
        ] {
            for ext in ["npy", "tif"] {
                for (query, bands, masked) in [
                    ("unscale=true", &[0, 1, 2][..], true),
                    ("unscale=true&bidx=3&bidx=2", &[2, 1], true),
                    ("unscale=true&return_mask=false", &[0, 1, 2], false),
                    ("unscale=false", &[0, 1, 2], true),
                ] {
                    let uri = format!("/cog/{route}.{ext}?url={url}&resampling=nearest&{query}");
                    let body = if route.starts_with("feature") {
                        let resp = Box::pin(common::post_json_raw(&engine, &uri, &polygon)).await;
                        assert_eq!(
                            resp.status,
                            StatusCode::OK,
                            "{uri}: {}",
                            String::from_utf8_lossy(&resp.body)
                        );
                        resp.body
                    } else {
                        get_ok(&engine, &uri).await
                    };
                    let (values, mask) =
                        decode_unscaled_array(&body, bands.len(), side, side, masked, &uri);
                    let pixels = side * side;
                    for px in 0..pixels {
                        let row = px * 4 / pixels;
                        if let Some(valid) = &mask {
                            assert_eq!(valid[px], row != 3, "{uri} pixel {px}");
                        }
                        for (out, &band) in bands.iter().enumerate() {
                            let expected = if row == 3 || (!masked && rows[row][band] == nd) {
                                f32::NAN
                            } else if query == "unscale=false" {
                                rows[row][band]
                            } else {
                                scaled[row][band]
                            };
                            let actual = values[out * pixels + px];
                            assert!(
                                actual == expected || (actual.is_nan() && expected.is_nan()),
                                "{uri} pixel {px} band {} expected {expected}, got {actual}",
                                band + 1
                            );
                        }
                    }
                }
            }
        }
    });
}

#[test]
fn invariant_4_unscale_affine_law() {
    run_with_stack(|| async {
        let tmp = TempDir::new("1739_inv4_unscale");
        let engine = test_engine();
        let w = 4usize;
        let h = 1usize;
        let bbox = [0.0, 0.0, 4.0, 1.0];
        let bbox_q = "0,0,4,1";

        // Case A: raw [0, 4, 5, 10], nodata=0, scale=-2.0, offset=8.0
        // Expected unscaled: [invalid, valid 0.0, valid -2.0, valid -12.0]
        // Specifically tests that valid unscaled 0.0 is NOT confused with raw nodata 0!
        let p_neg = tmp.join("unscale_neg.tif");
        let gdal_meta_neg = r#"<GDALMetadata><Item name="SCALE" role="scale" sample="0">-2</Item><Item name="OFFSET" role="offset" sample="0">8</Item></GDALMetadata>"#;
        GeoTiffBuilder::new(w as u32, h as u32)
            .bps(16)
            .sample_format(1)
            .nodata("0")
            .gdal_metadata(gdal_meta_neg)
            .geo_4326_bbox(bbox)
            .pixels_u16(&[0, 4, 5, 10])
            .write(&p_neg);

        // Case B: signed Int16 with scale=0.01, offset=-500.0, nodata=-9999
        let p_i16 = tmp.join("unscale_i16.tif");
        let gdal_meta_i16 = r#"<GDALMetadata><Item name="SCALE" role="scale" sample="0">0.01</Item><Item name="OFFSET" role="offset" sample="0">-500</Item></GDALMetadata>"#;
        let i16_bytes: Vec<u8> = [-9999i16, 0, 30000, 12345]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        GeoTiffBuilder::new(w as u32, h as u32)
            .bps(16)
            .sample_format(2)
            .nodata("-9999")
            .gdal_metadata(gdal_meta_i16)
            .geo_4326_bbox(bbox)
            .pixels_bytes(i16_bytes)
            .write(&p_i16);

        for (tag, path, scale, offset, exp_valid, exp_unscaled) in [
            (
                "neg_scale_zero_result",
                &p_neg,
                -2.0f64,
                8.0f64,
                [false, true, true, true],
                [0.0, 0.0, -2.0, -12.0],
            ),
            (
                "i16_scale_offset",
                &p_i16,
                0.01f64,
                -500.0f64,
                [false, true, true, true],
                [0.0, -500.0, -200.0, -376.55],
            ),
        ] {
            let u = encode_url_param(&path.to_string_lossy());
            for return_mask in [true, false] {
                let rm = if return_mask { "true" } else { "false" };
                let raw_npy = decode_typed_npy(
                &get_ok(&engine, &format!("/cog/bbox/{bbox_q}/{w}x{h}.npy?url={u}&resampling=nearest&unscale=false&return_mask={rm}")).await,
                1, w, h, return_mask,
                &format!("{tag} unscale=false npy rm={rm}"),
            );
                let scaled_npy = decode_typed_npy(
                &get_ok(&engine, &format!("/cog/bbox/{bbox_q}/{w}x{h}.npy?url={u}&resampling=nearest&unscale=true&return_mask={rm}")).await,
                1, w, h, return_mask,
                &format!("{tag} unscale=true npy rm={rm}"),
            );
                let scaled_tif = decode_typed_geotiff(
                &get_ok(&engine, &format!("/cog/bbox/{bbox_q}/{w}x{h}.tif?url={u}&resampling=nearest&unscale=true&return_mask={rm}")).await,
                &format!("{tag} unscale=true tif rm={rm}"),
            );

                if return_mask {
                    assert_eq!(
                        raw_npy.mask.as_deref().unwrap(),
                        &exp_valid,
                        "{tag} raw mask"
                    );
                    assert_eq!(
                        scaled_npy.mask.as_deref().unwrap(),
                        &exp_valid,
                        "{tag} scaled npy mask"
                    );
                    assert_eq!(
                        scaled_tif.valid.as_slice(),
                        &exp_valid,
                        "{tag} scaled tif mask"
                    );
                }

                for i in 0..w {
                    if exp_valid[i] {
                        let from_law = raw_npy.data.get_f64(i) * scale + offset;
                        let got_npy = scaled_npy.data.get_f64(i);
                        let got_tif = scaled_tif.data.get_f64(i);
                        assert!(
                            (got_npy - from_law).abs() < 1e-4
                                && (got_npy - exp_unscaled[i]).abs() < 1e-4,
                            "fixture={tag} rm={rm} px={i} affine_law={from_law} exp={} npy={got_npy}",
                            exp_unscaled[i]
                        );
                        assert!(
                            (got_tif - from_law).abs() < 1e-4,
                            "fixture={tag} rm={rm} px={i} affine_law={from_law} tif={got_tif}"
                        );
                    } else {
                        assert!(
                            scaled_npy.data.get_f64(i).is_nan(),
                            "fixture={tag} rm={rm} px={i} invalid unscaled npy should be NaN, got {}",
                            scaled_npy.data.get_str(i)
                        );
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Invariant 5: Single-Scene `return_mask=false` RGBA Alpha Preservation (Chunky & Planar)
// ---------------------------------------------------------------------------

#[test]
fn invariant_5_single_scene_rgba_alpha_preservation() {
    run_with_stack(|| async {
        let tmp = TempDir::new("1739_inv5_rgba");
        let engine = test_engine();
        let tile = TileCoord::new(10, 164, 396);
        let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
        let bbox = [min_x, min_y, max_x, max_y];
        let hidden_rgb = [17u8, 200u8, 42u8];
        let w = 8u32;
        let h = 8u32;
        let npix = (w * h) as usize;

        // 1. Chunky RGBA with alpha=0 everywhere holding hidden_rgb
        let p_chunky = tmp.join("rgba_chunky_alpha0.tif");
        let mut chunky = Vec::with_capacity(npix * 4);
        for _ in 0..npix {
            chunky.extend_from_slice(&[hidden_rgb[0], hidden_rgb[1], hidden_rgb[2], 0]);
        }
        GeoTiffBuilder::new(w, h)
            .bands(4)
            .bps(8)
            .sample_format(1)
            .photometric(2)
            .extra_samples(2)
            .geo_bbox(3857, bbox)
            .pixels_bytes(chunky)
            .write(&p_chunky);

        // 2. Planar RGBA with alpha=0 everywhere holding hidden_rgb
        let p_planar = tmp.join("rgba_planar_alpha0.tif");
        GeoTiffBuilder::new(w, h)
            .bands(4)
            .bps(8)
            .sample_format(1)
            .photometric(2)
            .planar(2)
            .extra_samples(2)
            .geo_bbox(3857, bbox)
            .tiles_bytes(vec![
                vec![hidden_rgb[0]; npix],
                vec![hidden_rgb[1]; npix],
                vec![hidden_rgb[2]; npix],
                vec![0u8; npix],
            ])
            .write(&p_planar);

        let zxy = format!("WebMercatorQuad/{}/{}/{}", tile.z, tile.x, tile.y);
        for (layout_tag, path) in [("chunky_rgba", &p_chunky), ("planar_rgba", &p_planar)] {
            let mj_doc = json!({
                "mosaicjson": "0.0.3",
                "minzoom": 0,
                "maxzoom": 18,
                "quadkey_zoom": tile.z,
                "bounds": [-180.0, -85.0, 180.0, 85.0],
                "tiles": { quadkey(tile): [path.to_string_lossy().as_ref()] }
            });
            let mj_path = tmp.join(format!("mj_{layout_tag}.json"));
            fs::write(&mj_path, serde_json::to_vec(&mj_doc).unwrap()).unwrap();

            let named = format!("inv5_{layout_tag}");
            let (st, body) = post_json(
                &engine,
                "/mosaic/register",
                &json!({ "name": named, "catalog": mj_doc }),
            )
            .await;
            assert_eq!(st, StatusCode::OK, "register {named}: {body}");

            let q_cog = encode_url_param(&path.to_string_lossy());
            let q_mj = encode_url_param(&mj_path.to_string_lossy());

            let routes: [(&str, String); 4] = [
                (
                    "cog",
                    format!("/cog/tiles/{zxy}.png?url={q_cog}&tilesize=64&return_mask=false"),
                ),
                (
                    "mosaicjson",
                    format!("/mosaicjson/tiles/{zxy}.png?url={q_mj}&tilesize=64&return_mask=false"),
                ),
                (
                    "mosaic_dynamic",
                    format!("/mosaic/tiles/{zxy}.png?url={q_cog}&tilesize=64&return_mask=false"),
                ),
                (
                    "mosaic_named",
                    format!("/mosaic/{named}/tiles/{zxy}.png?tilesize=64&return_mask=false"),
                ),
            ];

            for (rname, uri) in routes {
                let png = get_ok(&engine, &uri).await;
                let (pw, ph, depth, color_type) = png_ihdr(&png);
                assert_eq!(
                    (pw, ph, depth, color_type),
                    (64, 64, 8, 2),
                    "{layout_tag} {rname}: expected 8-bit 3-channel RGB PNG (color_type=2)"
                );
                let (_, _, rgba) = decode_png_rgba(&png);
                for (px_i, px) in rgba.chunks_exact(4).enumerate() {
                    assert_eq!(
                        &px[..3],
                        &hidden_rgb,
                        "fixture={layout_tag} route={rname} px={px_i} hidden RGB lost under return_mask=false"
                    );
                }
            }
        }
    });
}
