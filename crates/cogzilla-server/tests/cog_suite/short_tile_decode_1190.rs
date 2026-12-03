//! End-to-end regression tests for #1190:
//! - LZW tiles with halved `TileByteCounts` (truncated stream) must return HTTP 502 on
//!   `/cog/tiles`, `/cog/point`, and `/cog/statistics` instead of zero-filling and returning 200.
//! - Valid Deflate and Zstd streams that decode to fewer bytes than a tile's declared size
//!   must likewise return HTTP 502 on `/cog/tiles`, `/cog/point`, and `/cog/statistics`.
//! - Valid full-size LZW, Deflate, and Zstd COGs plus valid stripped GeoTIFFs with a partial
//!   final strip must continue to serve HTTP 200 cleanly.

use crate::common;
use std::collections::HashMap;

use cogzilla_codec::CompressionCodec;
use common::{GeoTiffBuilder, TempDir, get, test_engine};
use hyper::StatusCode;

/// Minimal TIFF MSB-first early-change LZW encoder for test fixtures.
fn encode_tiff_lzw(data: &[u8]) -> Vec<u8> {
    const CLEAR: u16 = 256;
    const EOI: u16 = 257;
    let mut out = Vec::new();
    let mut bit_buf: u64 = 0;
    let mut bit_count: u32 = 0;
    let push_code = |code: u16, bits: u32, buf: &mut u64, cnt: &mut u32, dst: &mut Vec<u8>| {
        *buf = (*buf << bits) | u64::from(code);
        *cnt += bits;
        while *cnt >= 8 {
            *cnt -= 8;
            dst.push((*buf >> *cnt) as u8);
        }
    };

    let mut table: HashMap<(u16, u8), u16> = HashMap::new();
    let mut next_code: u16 = 258;
    let mut code_bits: u32 = 9;
    push_code(CLEAR, code_bits, &mut bit_buf, &mut bit_count, &mut out);

    if let Some((&first, rest)) = data.split_first() {
        let mut prefix = u16::from(first);
        for &b in rest {
            if let Some(&entry) = table.get(&(prefix, b)) {
                prefix = entry;
            } else {
                push_code(prefix, code_bits, &mut bit_buf, &mut bit_count, &mut out);
                if next_code < 4094 {
                    table.insert((prefix, b), next_code);
                    next_code += 1;
                    if next_code == (1u16 << code_bits) && code_bits < 12 {
                        code_bits += 1;
                    }
                } else {
                    push_code(CLEAR, code_bits, &mut bit_buf, &mut bit_count, &mut out);
                    table.clear();
                    next_code = 258;
                    code_bits = 9;
                }
                prefix = u16::from(b);
            }
        }
        push_code(prefix, code_bits, &mut bit_buf, &mut bit_count, &mut out);
    }
    push_code(EOI, code_bits, &mut bit_buf, &mut bit_count, &mut out);
    if bit_count > 0 {
        out.push((bit_buf << (8 - bit_count)) as u8);
    }
    out
}

/// Build a 512x512 uint8 tiled GeoTIFF (2x2 tiles of 256x256) covering `[0, 0, 10, 10]`
/// in EPSG:4326, with caller-supplied compressed payloads for the 4 tiles.
fn build_512_tiled_cog(compression: u16, tiles: Vec<Vec<u8>>) -> Vec<u8> {
    assert_eq!(tiles.len(), 4);
    GeoTiffBuilder::new(512, 512)
        .tiled(256, 256)
        .compression(compression)
        .geo_4326_bbox([0.0, 0.0, 10.0, 10.0])
        .tiles_bytes(tiles)
        .build()
}

/// Build a multi-strip EPSG:4326 uint8 GeoTIFF with explicit `rows_per_strip` (so the final
/// strip has `height % rows_per_strip` rows).
fn build_stripped_geotiff(
    width: u32,
    height: u32,
    rows_per_strip: u32,
    compression: u16,
    strips: Vec<Vec<u8>>,
) -> Vec<u8> {
    let mut tags: Vec<(u16, u16, u32, Vec<u8>)> = Vec::new();
    let u32_tag = |v: u32| v.to_le_bytes().to_vec();
    let u16_tag = |v: u16| v.to_le_bytes().to_vec();
    let f64_vec = |vs: &[f64]| vs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let u16_vec = |vs: &[u16]| vs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();

    let sx = 10.0 / f64::from(width);
    let sy = 10.0 / f64::from(height);
    let nstrips = strips.len() as u32;
    let counts_bytes: Vec<u8> = strips
        .iter()
        .flat_map(|s| (s.len() as u32).to_le_bytes())
        .collect();

    tags.push((256, 4, 1, u32_tag(width)));
    tags.push((257, 4, 1, u32_tag(height)));
    tags.push((258, 3, 1, u16_tag(8)));
    tags.push((259, 3, 1, u16_tag(compression)));
    tags.push((262, 3, 1, u16_tag(1)));
    tags.push((273, 4, nstrips, vec![0u8; (nstrips as usize) * 4]));
    tags.push((277, 3, 1, u16_tag(1)));
    tags.push((278, 4, 1, u32_tag(rows_per_strip)));
    tags.push((279, 4, nstrips, counts_bytes));
    tags.push((284, 3, 1, u16_tag(1)));
    tags.push((33550, 12, 3, f64_vec(&[sx, sy, 0.0])));
    tags.push((33922, 12, 6, f64_vec(&[0.0, 0.0, 0.0, 0.0, 10.0, 0.0])));
    tags.push((
        34735,
        3,
        12,
        u16_vec(&[1, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326]),
    ));
    tags.sort_by_key(|t| t.0);

    let ifd_size = 2 + tags.len() * 12 + 4;
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    let mut data_off = 8 + ifd_size;
    let mut extra = Vec::new();
    let mut offsets_extra_pos: Option<usize> = None;

    out.extend_from_slice(&(tags.len() as u16).to_le_bytes());
    for (tag, ty, cnt, val) in &tags {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&cnt.to_le_bytes());
        if val.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..val.len()].copy_from_slice(val);
            out.extend_from_slice(&inline);
        } else {
            if *tag == 273 {
                offsets_extra_pos = Some(extra.len());
            }
            out.extend_from_slice(&(data_off as u32).to_le_bytes());
            extra.extend_from_slice(val);
            data_off += val.len();
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    let extra_base = out.len();
    out.extend_from_slice(&extra);

    let mut strip_offsets = Vec::with_capacity(strips.len());
    for s in &strips {
        strip_offsets.push(out.len() as u32);
        out.extend_from_slice(s);
    }

    if let Some(rel) = offsets_extra_pos {
        let abs = extra_base + rel;
        for (i, off) in strip_offsets.iter().enumerate() {
            out[abs + i * 4..abs + (i + 1) * 4].copy_from_slice(&off.to_le_bytes());
        }
    }
    out
}

fn non_constant_tile_256() -> Vec<u8> {
    (0..256 * 256)
        .map(|i| (((i * 29) ^ (i >> 4)) % 240 + 10) as u8)
        .collect()
}

#[tokio::test]
async fn short_lzw_deflate_and_zstd_tiles_return_502_on_tiles_point_and_statistics() {
    let tmp = TempDir::new("1190_short_tile_decode");
    let engine = test_engine();

    let raw_full = non_constant_tile_256();
    let raw_half = &raw_full[..raw_full.len() / 2];

    let lzw_full = encode_tiff_lzw(&raw_full);
    let lzw_halved = lzw_full[..lzw_full.len() / 2].to_vec();

    let deflate_full = CompressionCodec::Deflate.compress(&raw_full, 6).unwrap();
    let deflate_half = CompressionCodec::Deflate.compress(raw_half, 6).unwrap();

    let zstd_full = CompressionCodec::Zstd.compress(&raw_full, 3).unwrap();
    let zstd_half = CompressionCodec::Zstd.compress(raw_half, 3).unwrap();

    // Tile 1 (top-right) covers lon [5..10], lat [5..10].
    // WebMercatorQuad/5/16/15 covers lon [0..11.25], lat [0..11.18], intersecting all 4 tiles.
    let damaged_cases = [
        (
            "lzw_halved.tif",
            5u16,
            vec![
                lzw_full.clone(),
                lzw_halved,
                lzw_full.clone(),
                lzw_full.clone(),
            ],
        ),
        (
            "deflate_half.tif",
            8u16,
            vec![
                deflate_full.clone(),
                deflate_half,
                deflate_full.clone(),
                deflate_full.clone(),
            ],
        ),
        (
            "zstd_half.tif",
            50000u16,
            vec![
                zstd_full.clone(),
                zstd_half,
                zstd_full.clone(),
                zstd_full.clone(),
            ],
        ),
    ];

    for (name, compression, tiles) in damaged_cases {
        let path = tmp.join(name);
        std::fs::write(&path, build_512_tiled_cog(compression, tiles)).unwrap();
        let url = path.to_string_lossy();

        let routes = [
            format!("/cog/tiles/WebMercatorQuad/5/16/15.png?url={url}"),
            format!("/cog/point/7.5,7.5?url={url}"),
            format!("/cog/statistics?url={url}"),
        ];
        for route in routes {
            let resp = get(&engine, &route).await;
            assert_eq!(
                resp.status,
                StatusCode::BAD_GATEWAY,
                "{name} on {route} must return 502 on short tile decode, got {} ({})",
                resp.status,
                String::from_utf8_lossy(&resp.body),
            );
        }
    }

    // Valid full-size LZW, Deflate, and Zstd COGs must continue to return 200.
    let valid_cases = [
        ("lzw_valid.tif", 5u16, vec![lzw_full; 4]),
        ("deflate_valid.tif", 8u16, vec![deflate_full; 4]),
        ("zstd_valid.tif", 50000u16, vec![zstd_full; 4]),
    ];
    for (name, compression, tiles) in valid_cases {
        let path = tmp.join(name);
        std::fs::write(&path, build_512_tiled_cog(compression, tiles)).unwrap();
        let url = path.to_string_lossy();

        for route in [
            format!("/cog/tiles/WebMercatorQuad/5/16/15.png?url={url}"),
            format!("/cog/point/7.5,7.5?url={url}"),
            format!("/cog/statistics?url={url}"),
        ] {
            let resp = get(&engine, &route).await;
            assert_eq!(
                resp.status,
                StatusCode::OK,
                "{name} on {route} should succeed with 200, got {} ({})",
                resp.status,
                String::from_utf8_lossy(&resp.body),
            );
        }
    }

    // Valid stripped GeoTIFFs with a partial final strip (height=37, RowsPerStrip=16 -> 16, 16, 5)
    // must continue to decode cleanly across LZW, Deflate, and Zstd.
    let strip_full = vec![42u8; 64 * 16];
    let strip_partial = vec![99u8; 64 * 5];
    let strip_cases: [(&str, u16, Vec<Vec<u8>>); 3] = [
        (
            "lzw_partial_strip.tif",
            5,
            vec![
                encode_tiff_lzw(&strip_full),
                encode_tiff_lzw(&strip_full),
                encode_tiff_lzw(&strip_partial),
            ],
        ),
        (
            "deflate_partial_strip.tif",
            8,
            vec![
                CompressionCodec::Deflate.compress(&strip_full, 6).unwrap(),
                CompressionCodec::Deflate.compress(&strip_full, 6).unwrap(),
                CompressionCodec::Deflate.compress(&strip_partial, 6).unwrap(),
            ],
        ),
        (
            "zstd_partial_strip.tif",
            50000,
            vec![
                CompressionCodec::Zstd.compress(&strip_full, 3).unwrap(),
                CompressionCodec::Zstd.compress(&strip_full, 3).unwrap(),
                CompressionCodec::Zstd.compress(&strip_partial, 3).unwrap(),
            ],
        ),
    ];

    for (name, compression, strips) in strip_cases {
        let path = tmp.join(name);
        std::fs::write(&path, build_stripped_geotiff(64, 37, 16, compression, strips)).unwrap();
        let url = path.to_string_lossy();

        // Point near the bottom (lat=0.5) hits the 5-row partial final strip.
        for route in [
            format!("/cog/tiles/WebMercatorQuad/5/16/15.png?url={url}"),
            format!("/cog/point/5.0,0.5?url={url}"),
            format!("/cog/statistics?url={url}"),
        ] {
            let resp = get(&engine, &route).await;
            assert_eq!(
                resp.status,
                StatusCode::OK,
                "{name} on {route} should succeed on valid partial final strip, got {} ({})",
                resp.status,
                String::from_utf8_lossy(&resp.body),
            );
        }
    }
}
