//! Fixtures and helpers shared by the server's load-test examples.
#![allow(dead_code)]

use cogzilla_proj::TileCoord;
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
    write_geotiff_tiled_with_options,
};

/// Build a `w`×`h` 3-band F32 tiled GeoTIFF (EPSG:4326, `[-10.0, 35.0, -8.0, 37.0]`, tiles of at
/// most 512×512, planar configuration = 2) from `value(band, x / w, y / h)`.
pub fn build_cog_bytes(w: u32, h: u32, value: impl Fn(u16, f32, f32) -> f32) -> Vec<u8> {
    let tw = 512.min(w);
    let spec = GeoTiffSpec {
        width: w,
        height: h,
        bands: 3,
        sample: GeoTiffSample::F32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric: GeoTiffPhotometric::Rgb,
        extra_samples: &[],
        nodata: None,
        bbox: [-10.0, 35.0, -8.0, 37.0],
        epsg: 4326,
    };
    let opts = GeoTiffWriteOptions {
        tile_size: Some(tw),
        ..GeoTiffWriteOptions::default()
    };
    write_geotiff_tiled_with_options(&spec, opts, |tx, ty, band, tile_buf| {
        for py in 0..tw {
            let fy = (ty * tw + py) as f32 / h as f32;
            for px in 0..tw {
                let fx = (tx * tw + px) as f32 / w as f32;
                let off = ((py * tw + px) * 4) as usize;
                tile_buf[off..off + 4].copy_from_slice(&value(band, fx, fy).to_le_bytes());
            }
        }
    })
    .to_vec()
}

/// The 2048×2048 raster of the end-to-end benchmarks.
pub fn workload_cog_bytes() -> Vec<u8> {
    build_cog_bytes(2048, 2048, |band, fx, fy| match band {
        0 => 1200.0 + 900.0 * (fx * 14.0).sin() + 400.0 * (fy * 11.0).cos(),
        1 => 650.0 + 450.0 * (fx * 9.0 + 1.0).cos() + 250.0 * (fy * 13.0).sin(),
        _ => 400.0 + 300.0 * ((fx + fy) * 8.0).sin(),
    })
}

fn tile_xy_for_lonlat(z: u8, lon: f64, lat: f64) -> TileCoord {
    let n = (1u64 << z) as f64;
    let x = ((lon + 180.0) / 360.0 * n).floor().clamp(0.0, n - 1.0) as u32;
    let lat_rad = lat.to_radians();
    let y = ((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0 * n)
        .floor()
        .clamp(0.0, n - 1.0) as u32;
    TileCoord::new(z, x, y)
}

/// Every tile of `zooms` over the fixture's footprint.
pub fn tile_pool(zooms: std::ops::RangeInclusive<u8>) -> Vec<TileCoord> {
    let mut pool = Vec::new();
    for z in zooms {
        let t0 = tile_xy_for_lonlat(z, -9.85, 36.85);
        let t1 = tile_xy_for_lonlat(z, -8.15, 35.15);
        for y in t0.y..=t1.y {
            for x in t0.x..=t1.x {
                pool.push(TileCoord::new(z, x, y));
            }
        }
    }
    pool
}

pub fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
