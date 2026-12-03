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
