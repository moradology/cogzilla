//! End-to-end HTTP integration tests for #1158:
//! GeoTIFF outputs with `return_mask=true` on signed integer (`int8`/`int16`/`int32`/`int64`),
//! wide unsigned (`uint32`/`uint64`), and floating-point (`float32`/`float64`) rasters must
//! emit a standard TIFF 6.0 §14 internal 1-bit transparency mask IFD (`NewSubfileType = 4`,
//! `Photometric = 4`) instead of a signed/float `ExtraSamples` alpha band that GDAL/Rasterio
//! read as all-valid.

use crate::common;
use bytes::BufMut;
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
};
use cogzilla_tiff::{IfdMeta, MaskIfdMeta, PlanarConfig, parse_cog};
use common::{TempDir, get, test_engine};
use hyper::StatusCode;

/// Decode every pixel of a 1-band IFD (stripped or tiled, uncompressed or compressed) as `f64`.
fn decode_single_band_f64(file: &[u8], ifd: &IfdMeta) -> Vec<f64> {
    let w = ifd.width as usize;
    let h = ifd.height as usize;
    let mut out = vec![0.0f64; w * h];
    for ty in 0..ifd.tiles_down {
        for tx in 0..ifd.tiles_across {
            let (off, cnt) = ifd.tile_byte_range(tx, ty, 0).expect("tile range");
            let slice = &file[off as usize..off as usize + cnt as usize];
            let tile_idx = ifd.tile_index(tx, ty, 0);
            let tile_h = ifd.block_height(tile_idx as u32);
            let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
                slice,
                &ifd.layout,
                None,
                tile_h,
            )
            .expect("decode data tile");
            let x0 = (tx as usize) * (ifd.tile_width as usize);
            let y0 = (ty as usize) * (ifd.tile_height as usize);
            let vw = w.saturating_sub(x0).min(ifd.tile_width as usize);
            let vh = h.saturating_sub(y0).min(tile_h as usize);
            for ry in 0..vh {
                for rx in 0..vw {
                    let src_i = ry * (ifd.tile_width as usize) + rx;
                    out[(y0 + ry) * w + (x0 + rx)] = decoded.bands[0].data.get_f64(src_i);
                }
            }
        }
    }
    out
}

/// Decode a full internal mask IFD (stripped or tiled) into row-major `0`/`255` bytes.
fn decode_mask_ifd(file: &[u8], mask: &MaskIfdMeta) -> Vec<u8> {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let mut out = vec![0u8; w * h];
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
            .expect("decode mask tile");
            for ry in 0..vh {
                for rx in 0..vw {
                    out[(y0 + ry) * w + (x0 + rx)] =
                        decoded[ry * (mask.tile_width as usize) + rx];
                }
            }
        }
    }
    out
}

#[tokio::test]
async fn cog_preview_signed_int16_and_float_geotiff_expose_internal_mask_ifd_1158() {
    let tmp = TempDir::new("1158_geotiff_signed_float_mask");
    let bbox = [0.0, 0.0, 2.0, 2.0];
    let engine = test_engine();

    // 1. Exact #1158 reproducer: 2x2 int16 with [[-9999, 0], [25, 99]] and nodata = -9999.
    let i16_path = tmp.join("i16_2x2.tif");
    let i16_spec = GeoTiffSpec {
        width: 2,
        height: 2,
        bands: 1,
        sample: GeoTiffSample::I16,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("-9999"),
        bbox,
        epsg: 4326,
    };
    std::fs::write(
        &i16_path,
        write_geotiff(&i16_spec, |buf| {
            for v in [-9999i16, 0, 25, 99] {
                buf.put_i16_le(v);
            }
        }),
    )
    .expect("write i16 fixture");

    let resp = get(
        &engine,
        &format!(
            "/cog/preview/2x2.tif?url={}&return_mask=true&resampling=nearest",
            i16_path.display()
        ),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK);
    let idx = parse_cog(&resp.body).expect("parse int16 preview");
    let ifd = idx.full_res();
    assert_eq!(ifd.sample_type, SampleType::Int16);
    assert_eq!(ifd.samples_per_pixel, 1, "no signed ExtraSamples alpha band");
    assert!(ifd.extra_samples.is_empty());
    assert!(idx.nodata.is_none());
    let mask_ifd = ifd
        .mask_ifd
        .as_ref()
        .expect("int16 return_mask=true must emit internal mask IFD");
    assert_eq!(mask_ifd.bits_per_sample, 1);
    assert_eq!(decode_mask_ifd(&resp.body, mask_ifd), vec![0, 255, 255, 255]);
    let data = decode_single_band_f64(&resp.body, ifd);
    assert_eq!((data[1], data[2], data[3]), (0.0, 25.0, 99.0));

    // 2. Float32 2x2 with [[-9999.0, 0.0], [25.5, 99.25]] and nodata = -9999.
    let f32_path = tmp.join("f32_2x2.tif");
    let f32_spec = GeoTiffSpec {
        width: 2,
        height: 2,
        bands: 1,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("-9999"),
        bbox,
        epsg: 4326,
    };
    std::fs::write(
        &f32_path,
        write_geotiff(&f32_spec, |buf| {
            for v in [-9999.0f32, 0.0, 25.5, 99.25] {
                buf.put_f32_le(v);
            }
        }),
    )
    .expect("write f32 fixture");

    let resp_f32 = get(
        &engine,
        &format!(
            "/cog/preview/2x2.tif?url={}&return_mask=true&resampling=nearest",
            f32_path.display()
        ),
    )
    .await;
    assert_eq!(resp_f32.status, StatusCode::OK);
    let idx_f32 = parse_cog(&resp_f32.body).expect("parse f32 preview");
    let ifd_f32 = idx_f32.full_res();
    assert_eq!(ifd_f32.sample_type, SampleType::Float32);
    assert_eq!(ifd_f32.samples_per_pixel, 1);
    assert!(ifd_f32.extra_samples.is_empty());
    let mask_f32 = ifd_f32.mask_ifd.as_ref().expect("f32 internal mask IFD");
    assert_eq!(mask_f32.bits_per_sample, 1);
    assert_eq!(decode_mask_ifd(&resp_f32.body, mask_f32), vec![0, 255, 255, 255]);
    let data_f32 = decode_single_band_f64(&resp_f32.body, ifd_f32);
    assert_eq!((data_f32[1], data_f32[2], data_f32[3]), (0.0, 25.5, 99.25));

    // 3. Float64 2x2 with [[-9999.0, 0.0], [25.125, 99.75]] and nodata = -9999.
    let f64_path = tmp.join("f64_2x2.tif");
    let f64_spec = GeoTiffSpec {
        width: 2,
        height: 2,
        bands: 1,
        sample: GeoTiffSample::F64,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("-9999"),
        bbox,
        epsg: 4326,
    };
    std::fs::write(
        &f64_path,
        write_geotiff(&f64_spec, |buf| {
            for v in [-9999.0f64, 0.0, 25.125, 99.75] {
                buf.put_f64_le(v);
            }
        }),
    )
    .expect("write f64 fixture");

    let resp_f64 = get(
        &engine,
        &format!(
            "/cog/preview/2x2.tif?url={}&return_mask=true&resampling=nearest",
            f64_path.display()
        ),
    )
    .await;
    assert_eq!(resp_f64.status, StatusCode::OK);
    let idx_f64 = parse_cog(&resp_f64.body).expect("parse f64 preview");
    let ifd_f64 = idx_f64.full_res();
    assert_eq!(ifd_f64.sample_type, SampleType::Float64);
    assert_eq!(ifd_f64.samples_per_pixel, 1);
    assert!(ifd_f64.extra_samples.is_empty());
    let mask_f64 = ifd_f64.mask_ifd.as_ref().expect("f64 internal mask IFD");
    assert_eq!(mask_f64.bits_per_sample, 1);
    assert_eq!(decode_mask_ifd(&resp_f64.body, mask_f64), vec![0, 255, 255, 255]);
    let data_f64 = decode_single_band_f64(&resp_f64.body, ifd_f64);
    assert_eq!((data_f64[1], data_f64[2], data_f64[3]), (0.0, 25.125, 99.75));

    // 4. Positive controls: uint8 and uint16 keep ExtraSamples = 2 alpha band.
    let u8_path = tmp.join("u8_2x2.tif");
    let u8_spec = GeoTiffSpec {
        width: 2,
        height: 2,
        bands: 1,
        sample: GeoTiffSample::U8,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("255"),
        bbox,
        epsg: 4326,
    };
    std::fs::write(
        &u8_path,
        write_geotiff(&u8_spec, |buf| buf.put_slice(&[255u8, 0, 25, 99])),
    )
    .expect("write u8 fixture");
    let resp_u8 = get(
        &engine,
        &format!(
            "/cog/preview/2x2.tif?url={}&return_mask=true&resampling=nearest",
            u8_path.display()
        ),
    )
    .await;
    assert_eq!(resp_u8.status, StatusCode::OK);
    let idx_u8 = parse_cog(&resp_u8.body).expect("parse u8 preview");
    let ifd_u8 = idx_u8.full_res();
    assert_eq!(ifd_u8.sample_type, SampleType::Uint8);
    assert_eq!(ifd_u8.samples_per_pixel, 2);
    assert_eq!(ifd_u8.extra_samples, vec![2]);
    assert!(ifd_u8.mask_ifd.is_none());
}

#[tokio::test]
async fn cog_bbox_int16_tiled_overviews_with_return_mask_emits_overview_mask_ifds_1158() {
    let tmp = TempDir::new("1158_geotiff_i16_overviews_mask");
    let bbox = [0.0, 0.0, 32.0, 32.0];
    let engine = test_engine();

    let src_path = tmp.join("i16_32x32.tif");
    let spec = GeoTiffSpec {
        width: 32,
        height: 32,
        bands: 1,
        sample: GeoTiffSample::I16,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("-9999"),
        bbox,
        epsg: 3857,
    };
    std::fs::write(
        &src_path,
        write_geotiff(&spec, |buf| {
            for _y in 0..32 {
                for x in 0..32 {
                    buf.put_i16_le(if x < 17 { 200 } else { -9999 });
                }
            }
        }),
    )
    .expect("write 32x32 i16 fixture");

    let uri = format!(
        "/cog/bbox/0,0,32,32/32x32.tif?url={}&coord_crs=EPSG:3857&dst_crs=EPSG:3857&resampling=nearest&tiff_tiled=true&tiff_overviews=true&tiff_tile_size=16&return_mask=true",
        src_path.display()
    );
    let resp = get(&engine, &uri).await;
    assert_eq!(resp.status, StatusCode::OK);

    let idx = parse_cog(&resp.body).expect("parse tiled i16 COG with overviews");
    assert_eq!(idx.ifds.len(), 2, "expected 32x32 full-res + 16x16 overview");
    for (level, dim) in [(0usize, 32u32), (1, 16)] {
        let ifd = &idx.ifds[level];
        assert_eq!((ifd.width, ifd.height), (dim, dim));
        assert_eq!(ifd.sample_type, SampleType::Int16);
        assert_eq!(ifd.samples_per_pixel, 1);
        assert!(ifd.extra_samples.is_empty());
        assert_eq!(ifd.planar_config, PlanarConfig::Chunky);
        let mask_ifd = ifd
            .mask_ifd
            .as_ref()
            .unwrap_or_else(|| panic!("level {level} missing internal mask IFD"));
        assert_eq!((mask_ifd.width, mask_ifd.height), (dim, dim));
        assert_eq!(mask_ifd.bits_per_sample, 1);
    }

    let ov_data = decode_single_band_f64(&resp.body, &idx.ifds[1]);
    let ov_mask = decode_mask_ifd(&resp.body, idx.ifds[1].mask_ifd.as_ref().unwrap());
    // Col 8 in 16x16 overview straddles valid col 16 (200) and masked col 17 (-9999).
    assert_eq!(ov_data[8], 200.0, "overview data must exclude masked pixels");
    assert_eq!(ov_mask[8], 255, "straddling overview pixel must be valid");
    assert_eq!(ov_mask[9], 0, "fully masked overview pixel must be invalid");
}

#[tokio::test]
#[allow(clippy::manual_is_multiple_of)]
async fn cog_mismatched_mask_grid_65x49_bbox_and_statistics_oracle() {
    use cogzilla_tiff::tags::*;

    let (w, h) = (65u32, 49u32);
    let (dtw, dth) = (32u32, 32u32);
    let (mtw, mth) = (16u32, 16u32);
    let (d_across, d_down) = (w.div_ceil(dtw), h.div_ceil(dth)); // 3 x 2 = 6
    let (m_across, m_down) = (w.div_ceil(mtw), h.div_ceil(mth)); // 5 x 4 = 20

    let expected_valid = |x: u32, y: u32| -> bool {
        if x >= w || y >= h {
            return false;
        }
        let mtx = x / mtw;
        let mty = y / mth;
        // Quadrant (1, 0) is a sparse 16x16 mask tile (byte_count == 0).
        if mtx == 1 && mty == 0 {
            return false;
        }
        match (mtx % 2, mty % 2) {
            (0, 0) => (x + y) % 3 != 0,
            (1, 0) => false,
            (0, 1) => x % 2 == 0,
            (1, 1) => y % 2 == 0,
            _ => unreachable!(),
        }
    };

    let mut data_tiles: Vec<Vec<u8>> = Vec::with_capacity((d_across * d_down) as usize);
    for dty in 0..d_down {
        for dtx in 0..d_across {
            let mut tile = Vec::with_capacity((dtw * dth * 2) as usize);
            for ly in 0..dth {
                let y = dty * dth + ly;
                for lx in 0..dtw {
                    let x = dtx * dtw + lx;
                    let val: u16 = if expected_valid(x, y) { 7 } else { 900 };
                    tile.extend_from_slice(&val.to_le_bytes());
                }
            }
            data_tiles.push(tile);
        }
    }

    let mut mask_tiles: Vec<Option<Vec<u8>>> = Vec::with_capacity((m_across * m_down) as usize);
    for mty in 0..m_down {
        for mtx in 0..m_across {
            if mtx == 1 && mty == 0 {
                mask_tiles.push(None);
                continue;
            }
            let row_bytes = mtw.div_ceil(8) as usize;
            let mut tile = vec![0u8; row_bytes * (mth as usize)];
            for ly in 0..mth {
                let y = mty * mth + ly;
                for lx in 0..mtw {
                    let x = mtx * mtw + lx;
                    if expected_valid(x, y) {
                        tile[(ly as usize) * row_bytes + (lx as usize) / 8] |=
                            1u8 << (7 - (lx % 8));
                    }
                }
            }
            mask_tiles.push(Some(tile));
        }
    }

    // Standard little-endian GeoTIFF (EPSG:4326, [0, 0, 65, 49] at 1 deg/px):
    // IFD0 = 65x49 UInt16 with 32x32 tiles; IFD1 = 65x49 1-bit internal mask with 16x16 tiles.
    let mut buf = Vec::new();
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&42u16.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());

    let pixel_scale: [f64; 3] = [1.0, 1.0, 0.0];
    let tiepoint: [f64; 6] = [0.0, 0.0, 0.0, 0.0, 49.0, 0.0];
    let geo_keys: [u16; 12] = [
        1, 1, 0, 2, // version 1.1.0, 2 keys
        1024, 0, 1, 2, // GTModelTypeGeoKey = ModelTypeGeographic
        2048, 0, 1, 4326, // GeographicTypeGeoKey = EPSG:4326
    ];

    let ifd0_entries = 14u16;
    let ifd0_end = 8 + 2 + (ifd0_entries as usize) * 12 + 4;
    let scale_pos = ifd0_end;
    let tie_pos = scale_pos + pixel_scale.len() * 8;
    let gkd_pos = tie_pos + tiepoint.len() * 8;
    let data_offs_pos = gkd_pos + geo_keys.len() * 2;
    let data_counts_pos = data_offs_pos + data_tiles.len() * 4;
    let mut cursor = data_counts_pos + data_tiles.len() * 4;
    let mut data_offsets = Vec::with_capacity(data_tiles.len());
    let mut data_counts = Vec::with_capacity(data_tiles.len());
    for t in &data_tiles {
        data_offsets.push(cursor as u32);
        data_counts.push(t.len() as u32);
        cursor += t.len();
    }
    let ifd1_off = cursor as u32;

    let mut e0: Vec<(u16, u16, u32, u32)> = vec![
        (TAG_IMAGE_WIDTH, TYPE_LONG, 1, w),
        (TAG_IMAGE_LENGTH, TYPE_LONG, 1, h),
        (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 16),
        (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
        (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
        (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
        (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
        (TAG_TILE_WIDTH, TYPE_LONG, 1, dtw),
        (TAG_TILE_LENGTH, TYPE_LONG, 1, dth),
        (TAG_TILE_OFFSETS, TYPE_LONG, data_tiles.len() as u32, data_offs_pos as u32),
        (TAG_TILE_BYTE_COUNTS, TYPE_LONG, data_tiles.len() as u32, data_counts_pos as u32),
        (TAG_MODEL_PIXEL_SCALE, TYPE_DOUBLE, 3, scale_pos as u32),
        (TAG_MODEL_TIEPOINT, TYPE_DOUBLE, 6, tie_pos as u32),
        (TAG_GEO_KEY_DIRECTORY, TYPE_SHORT, geo_keys.len() as u32, gkd_pos as u32),
    ];
    e0.sort_by_key(|e| e.0);
    buf.extend_from_slice(&(e0.len() as u16).to_le_bytes());
    for (tag, typ, cnt, val) in e0 {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&typ.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }
    buf.extend_from_slice(&ifd1_off.to_le_bytes());
    for v in pixel_scale {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in tiepoint {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for v in geo_keys {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for off in &data_offsets {
        buf.extend_from_slice(&off.to_le_bytes());
    }
    for cnt in &data_counts {
        buf.extend_from_slice(&cnt.to_le_bytes());
    }
    for t in &data_tiles {
        buf.extend_from_slice(t);
    }
    assert_eq!(buf.len(), ifd1_off as usize);

    let ifd1_entries = 12u16;
    let ifd1_end = buf.len() + 2 + (ifd1_entries as usize) * 12 + 4;
    let mask_offs_pos = ifd1_end;
    let mask_counts_pos = mask_offs_pos + mask_tiles.len() * 4;
    let mut mcursor = mask_counts_pos + mask_tiles.len() * 4;
    let mut mask_offsets = Vec::with_capacity(mask_tiles.len());
    let mut mask_counts = Vec::with_capacity(mask_tiles.len());
    for mt in &mask_tiles {
        if let Some(bytes) = mt {
            mask_offsets.push(mcursor as u32);
            mask_counts.push(bytes.len() as u32);
            mcursor += bytes.len();
        } else {
            mask_offsets.push(0);
            mask_counts.push(0);
        }
    }
    let mut e1: Vec<(u16, u16, u32, u32)> = vec![
        (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, 4),
        (TAG_IMAGE_WIDTH, TYPE_LONG, 1, w),
        (TAG_IMAGE_LENGTH, TYPE_LONG, 1, h),
        (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 1),
        (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
        (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 4),
        (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
        (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
        (TAG_TILE_WIDTH, TYPE_LONG, 1, mtw),
        (TAG_TILE_LENGTH, TYPE_LONG, 1, mth),
        (TAG_TILE_OFFSETS, TYPE_LONG, mask_tiles.len() as u32, mask_offs_pos as u32),
        (TAG_TILE_BYTE_COUNTS, TYPE_LONG, mask_tiles.len() as u32, mask_counts_pos as u32),
    ];
    e1.sort_by_key(|e| e.0);
    buf.extend_from_slice(&(e1.len() as u16).to_le_bytes());
    for (tag, typ, cnt, val) in e1 {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&typ.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }
    buf.extend_from_slice(&0u32.to_le_bytes());
    for off in &mask_offsets {
        buf.extend_from_slice(&off.to_le_bytes());
    }
    for cnt in &mask_counts {
        buf.extend_from_slice(&cnt.to_le_bytes());
    }
    for bytes in mask_tiles.iter().flatten() {
        buf.extend_from_slice(bytes);
    }

    let dir = TempDir::new("mismatched_mask_grid_65x49");
    let path = dir.path().join("mismatched_65x49.tif");
    std::fs::write(&path, &buf).expect("write mismatched mask fixture");

    let engine = test_engine();
    let uri = format!(
        "/cog/bbox/0,0,65,49/65x49.npy?url={}&resampling=nearest&return_mask=true",
        path.display()
    );
    let resp = get(&engine, &uri).await;
    assert_eq!(resp.status, StatusCode::OK, "{}", String::from_utf8_lossy(&resp.body));
    let hdr_len = u16::from_le_bytes([resp.body[8], resp.body[9]]) as usize;
    let payload = &resp.body[10 + hdr_len..];
    let npy: Vec<u16> = payload
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let n_px = (w * h) as usize;
    assert_eq!(npy.len(), 2 * n_px, "expected data + mask planes");
    let data_plane = &npy[..n_px];
    let mask_plane = &npy[n_px..];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if expected_valid(x, y) {
                assert_eq!(mask_plane[idx], u16::MAX, "expected valid mask at ({x},{y})");
                assert_eq!(data_plane[idx], 7, "expected value 7 at ({x},{y})");
            } else {
                assert_eq!(mask_plane[idx], 0, "expected masked 0 at ({x},{y})");
                assert_ne!(
                    data_plane[idx], 900,
                    "masked pixel at ({x},{y}) leaked raw value 900"
                );
            }
        }
    }

    // /cog/statistics must report max == 7 (never 900 from masked pixels).
    let stats_uri = format!("/cog/statistics?url={}&max_size=65", path.display());
    let stats = common::get_ok_json(&engine, &stats_uri).await;
    let b1 = &stats["b1"];
    assert_eq!(b1["min"].as_f64(), Some(7.0), "stats b1={b1}");
    assert_eq!(b1["max"].as_f64(), Some(7.0), "masked 900 leaked into stats: b1={b1}");
}
