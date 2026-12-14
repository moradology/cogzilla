//! Regression tests for GitHub issue #1160:
//! COG `int64` and `uint64` previews and bbox exports must preserve exact 64-bit integer
//! samples beyond IEEE-754 `f64`'s `±2^53` boundary in both NumPy (`.npy`) and GeoTIFF (`.tif`)
//! outputs, including Predictor 2 horizontal differencing and exact native 64-bit nodata matching.

use crate::common;
use std::fs;
use std::path::Path;

use cogzilla_codec::decode_tile_rows_with_nodata;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample, GeoTiffWriteOptions};
use cogzilla_tiff::{Compression, Predictor, SampleType, parse_cog};
use common::{TempDir, get, parse_npy, test_engine};
use hyper::StatusCode;

fn write_int64_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    sample: GeoTiffSample,
    nodata: Option<&str>,
    options: GeoTiffWriteOptions,
    fill: impl FnOnce(&mut bytes::BytesMut),
) {
    let mut b = GeoTiffBuilder::new(width, height).options(options);
    if let Some(nd) = nodata {
        b = b.nodata_str(nd);
    }
    fs::write(path, b.build_raw(1, sample, GeoTiffLayout::Planar, fill))
        .expect("write 64-bit geotiff");
}

fn write_u64_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    values: &[u64],
    nodata: Option<&str>,
    options: GeoTiffWriteOptions,
) {
    write_int64_geotiff(
        path,
        width,
        height,
        GeoTiffSample::U64,
        nodata,
        options,
        |buf| {
            for &v in values {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        },
    );
}

fn write_i64_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    values: &[i64],
    nodata: Option<&str>,
    options: GeoTiffWriteOptions,
) {
    write_int64_geotiff(
        path,
        width,
        height,
        GeoTiffSample::I64,
        nodata,
        options,
        |buf| {
            for &v in values {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        },
    );
}

fn decode_geotiff_pixels<T>(
    tif: &[u8],
    expected_type: SampleType,
    read_val: impl Fn(&cogzilla_raster::BandData, usize) -> T,
) -> (Vec<T>, Option<Vec<u8>>) {
    let index = parse_cog(tif).expect("parse output geotiff");
    let ifd = index.full_res();
    assert_eq!(ifd.sample_type, expected_type);
    assert_eq!((ifd.width, ifd.height), (3, 2));
    let (off, len) = (
        ifd.tile_offsets[0] as usize,
        ifd.tile_byte_counts[0] as usize,
    );
    let decoded = decode_tile_rows_with_nodata(
        &tif[off..off + len],
        &ifd.layout,
        cogzilla_codec::TileNodata {
            f64: index.nodata_f64,
            i64: index.nodata_i64,
            u64: index.nodata_u64,
        },
        ifd.height,
    )
    .expect("decode output geotiff tile");
    let vals = (0..6)
        .map(|i| read_val(&decoded.bands[0].data, i))
        .collect();
    let mask = ifd.mask_ifd.as_deref().map(|m| {
        let (moff, mlen) = (m.tile_offsets[0] as usize, m.tile_byte_counts[0] as usize);
        cogzilla_codec::decode_mask_tile_rows(&tif[moff..moff + mlen], &m.layout, m.height)
            .expect("decode mask ifd")
    });
    (vals, mask)
}

fn decode_geotiff_u64_pixels(tif: &[u8]) -> (Vec<u64>, Option<Vec<u8>>) {
    decode_geotiff_pixels(tif, SampleType::Uint64, |d, i| {
        d.get_u64(i).expect("valid u64 pixel")
    })
}

fn decode_geotiff_i64_pixels(tif: &[u8]) -> (Vec<i64>, Option<Vec<u8>>) {
    decode_geotiff_pixels(tif, SampleType::Int64, |d, i| {
        d.get_i64(i).expect("valid i64 pixel")
    })
}

#[tokio::test]
async fn cog_uint64_preview_and_bbox_npy_and_tif_are_bit_exact_issue_1160() {
    let tmp = TempDir::new("cog_uint64_exact_1160");
    let expected: [u64; 6] = [
        9_007_199_254_740_993,
        9_007_199_254_740_995,
        9_007_199_254_740_997,
        u64::MAX - 1,
        u64::MAX,
        0,
    ];

    let configs = [
        ("uncompressed.tif", GeoTiffWriteOptions::default()),
        (
            "deflate_pred2.tif",
            GeoTiffWriteOptions {
                compression: Compression::Deflate,
                predictor: Some(Predictor::HorizontalInt),
                ..GeoTiffWriteOptions::default()
            },
        ),
    ];

    let engine = test_engine();
    for (name, opts) in configs {
        let path = tmp.path().join(name);
        write_u64_geotiff(&path, 3, 2, &expected, None, opts);
        let url = path.to_string_lossy();

        for route in [
            format!("/cog/preview/3x2.npy?url={url}&resampling=nearest"),
            format!("/cog/preview/3x2.npy?url={url}&resampling=nearest&return_mask=false"),
            format!("/cog/bbox/0,0,3,2/3x2.npy?url={url}&resampling=nearest"),
        ] {
            let resp = get(&engine, &route).await;
            assert_eq!(resp.status, StatusCode::OK, "route={route}");
            let npy = parse_npy(&resp.body);
            assert_eq!(npy.descr, "<u8", "route={route}");
            let with_mask = !route.contains("return_mask=false");
            assert_eq!(
                npy.shape,
                vec![if with_mask { 2 } else { 1 }, 2, 3],
                "route={route}"
            );
            let got: Vec<u64> = npy.body[..48]
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(
                got, expected,
                "npy uint64 values must be bit-exact ({route})"
            );
            if with_mask {
                let mask: Vec<u64> = npy.body[48..96]
                    .chunks_exact(8)
                    .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert_eq!(mask, vec![u64::MAX; 6], "mask plane ({route})");
            }
        }

        for route in [
            format!("/cog/preview/3x2.tif?url={url}&resampling=nearest"),
            format!("/cog/preview/3x2.tif?url={url}&resampling=nearest&return_mask=false"),
            format!("/cog/bbox/0,0,3,2/3x2.tif?url={url}&resampling=nearest"),
        ] {
            let resp = get(&engine, &route).await;
            assert_eq!(resp.status, StatusCode::OK, "route={route}");
            let (got, mask) = decode_geotiff_u64_pixels(&resp.body);
            assert_eq!(
                got, expected,
                "tif uint64 values must be bit-exact ({route})"
            );
            if !route.contains("return_mask=false") {
                assert_eq!(mask, Some(vec![255; 6]), "tif internal mask ({route})");
            } else {
                assert_eq!(
                    mask, None,
                    "tif return_mask=false has no mask IFD ({route})"
                );
            }
        }
    }
}

#[tokio::test]
async fn cog_int64_preview_and_bbox_npy_and_tif_are_bit_exact_issue_1160() {
    let tmp = TempDir::new("cog_int64_exact_1160");
    let expected: [i64; 6] = [
        -9_007_199_254_740_993,
        -9_007_199_254_740_995,
        9_007_199_254_740_993,
        i64::MIN + 1,
        i64::MAX - 1,
        0,
    ];

    let configs = [
        ("uncompressed.tif", GeoTiffWriteOptions::default()),
        (
            "deflate_pred2.tif",
            GeoTiffWriteOptions {
                compression: Compression::Deflate,
                predictor: Some(Predictor::HorizontalInt),
                ..GeoTiffWriteOptions::default()
            },
        ),
    ];

    let engine = test_engine();
    for (name, opts) in configs {
        let path = tmp.path().join(name);
        write_i64_geotiff(&path, 3, 2, &expected, None, opts);
        let url = path.to_string_lossy();

        for route in [
            format!("/cog/preview/3x2.npy?url={url}&resampling=nearest"),
            format!("/cog/preview/3x2.npy?url={url}&resampling=nearest&return_mask=false"),
            format!("/cog/bbox/0,0,3,2/3x2.npy?url={url}&resampling=nearest"),
        ] {
            let resp = get(&engine, &route).await;
            assert_eq!(resp.status, StatusCode::OK, "route={route}");
            let npy = parse_npy(&resp.body);
            assert_eq!(npy.descr, "<i8", "route={route}");
            let with_mask = !route.contains("return_mask=false");
            assert_eq!(
                npy.shape,
                vec![if with_mask { 2 } else { 1 }, 2, 3],
                "route={route}"
            );
            let got: Vec<i64> = npy.body[..48]
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(
                got, expected,
                "npy int64 values must be bit-exact ({route})"
            );
            if with_mask {
                let mask: Vec<i64> = npy.body[48..96]
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert_eq!(mask, vec![i64::MAX; 6], "mask plane ({route})");
            }
        }

        for route in [
            format!("/cog/preview/3x2.tif?url={url}&resampling=nearest"),
            format!("/cog/preview/3x2.tif?url={url}&resampling=nearest&return_mask=false"),
            format!("/cog/bbox/0,0,3,2/3x2.tif?url={url}&resampling=nearest"),
        ] {
            let resp = get(&engine, &route).await;
            assert_eq!(resp.status, StatusCode::OK, "route={route}");
            let (got, mask) = decode_geotiff_i64_pixels(&resp.body);
            assert_eq!(
                got, expected,
                "tif int64 values must be bit-exact ({route})"
            );
            if !route.contains("return_mask=false") {
                assert_eq!(mask, Some(vec![255; 6]), "tif internal mask ({route})");
            } else {
                assert_eq!(
                    mask, None,
                    "tif return_mask=false has no mask IFD ({route})"
                );
            }
        }
    }
}

#[tokio::test]
async fn cog_int64_and_uint64_exact_nodata_above_2_pow_53_issue_1160() {
    let tmp = TempDir::new("cog_int64_u64_nodata_1160");
    let engine = test_engine();

    // Uint64: GDAL_NODATA = 9007199254740993. Adjacent 9007199254740992 rounds to the same f64,
    // so native u64 nodata matching must mask ONLY pixel 1 and keep pixel 0 valid & exact!
    let u64_path = tmp.path().join("u64_nd.tif");
    let u64_src: [u64; 6] = [
        9_007_199_254_740_992,
        9_007_199_254_740_993, // nodata
        9_007_199_254_740_994,
        9_007_199_254_740_995,
        u64::MAX - 1,
        42,
    ];
    write_u64_geotiff(
        &u64_path,
        3,
        2,
        &u64_src,
        Some("9007199254740993"),
        GeoTiffWriteOptions::default(),
    );
    let u64_url = u64_path.to_string_lossy();

    let resp = get(
        &engine,
        &format!("/cog/preview/3x2.npy?url={u64_url}&resampling=nearest"),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK);
    let npy = parse_npy(&resp.body);
    assert_eq!(npy.descr, "<u8");
    assert_eq!(npy.shape, vec![2, 2, 3]);
    let vals: Vec<u64> = npy.body[..48]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mask: Vec<u64> = npy.body[48..96]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        vals,
        vec![
            9_007_199_254_740_992,
            0,
            9_007_199_254_740_994,
            9_007_199_254_740_995,
            u64::MAX - 1,
            42
        ]
    );
    assert_eq!(
        mask,
        vec![u64::MAX, u64::MIN, u64::MAX, u64::MAX, u64::MAX, u64::MAX]
    );

    let tif_resp = get(
        &engine,
        &format!("/cog/preview/3x2.tif?url={u64_url}&resampling=nearest"),
    )
    .await;
    assert_eq!(tif_resp.status, StatusCode::OK);
    let (tif_vals, tif_mask) = decode_geotiff_u64_pixels(&tif_resp.body);
    assert_eq!(tif_vals, vals);
    assert_eq!(tif_mask, Some(vec![255, 0, 255, 255, 255, 255]));

    // Int64: GDAL_NODATA = -9007199254740993. Adjacent -9007199254740992 shares f64 value!
    let i64_path = tmp.path().join("i64_nd.tif");
    let i64_src: [i64; 6] = [
        -9_007_199_254_740_992,
        -9_007_199_254_740_993, // nodata
        -9_007_199_254_740_994,
        i64::MIN + 1,
        9_007_199_254_740_993,
        -42,
    ];
    write_i64_geotiff(
        &i64_path,
        3,
        2,
        &i64_src,
        Some("-9007199254740993"),
        GeoTiffWriteOptions::default(),
    );
    let i64_url = i64_path.to_string_lossy();

    let resp = get(
        &engine,
        &format!("/cog/preview/3x2.npy?url={i64_url}&resampling=nearest"),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK);
    let npy = parse_npy(&resp.body);
    assert_eq!(npy.descr, "<i8");
    assert_eq!(npy.shape, vec![2, 2, 3]);
    let vals: Vec<i64> = npy.body[..48]
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mask: Vec<i64> = npy.body[48..96]
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        vals,
        vec![
            -9_007_199_254_740_992,
            0,
            -9_007_199_254_740_994,
            i64::MIN + 1,
            9_007_199_254_740_993,
            -42
        ]
    );
    assert_eq!(
        mask,
        vec![i64::MAX, i64::MIN, i64::MAX, i64::MAX, i64::MAX, i64::MAX]
    );

    let tif_resp = get(
        &engine,
        &format!("/cog/preview/3x2.tif?url={i64_url}&resampling=nearest"),
    )
    .await;
    assert_eq!(tif_resp.status, StatusCode::OK);
    let (tif_vals, tif_mask) = decode_geotiff_i64_pixels(&tif_resp.body);
    assert_eq!(tif_vals, vals);
    assert_eq!(tif_mask, Some(vec![255, 0, 255, 255, 255, 255]));
}
