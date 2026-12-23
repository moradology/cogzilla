//! Shared GeoTIFF / COG fixture builders for `cogzilla-server` integration tests.
#![allow(dead_code)]

use std::path::Path;

pub use cogzilla_tiff::fixture::RawTiffBuilder as GeoTiffBuilder;

/// Parameters for [`write_stripped_geotiff`].
#[derive(Debug, Clone, Copy)]
pub struct StrippedGeoTiffSpec {
    pub width: u32,
    pub height: u32,
    pub bbox: [f64; 4],
    pub epsg: u16,
    pub bits_per_sample: u16,
    pub sample_format: u16,
}

/// Write an uncompressed single-strip Classic GeoTIFF (1 band, any EPSG, arbitrary dtype bytes).
pub fn write_stripped_geotiff(path: &Path, spec: &StrippedGeoTiffSpec, pixels: &[u8]) {
    let StrippedGeoTiffSpec {
        width,
        height,
        bbox,
        epsg,
        bits_per_sample,
        sample_format,
    } = *spec;
    GeoTiffBuilder::new(width, height)
        .bps(bits_per_sample)
        .sample_format(sample_format)
        .geo_bbox(epsg, bbox)
        .pixels_bytes(pixels.to_vec())
        .write(path);
}

/// Write an uncompressed single-strip Float32 Classic GeoTIFF covering `bbox` in `epsg`.
pub fn write_stripped_f32_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    bbox: [f64; 4],
    epsg: u16,
    pixels: &[f32],
) {
    assert_eq!(pixels.len(), (width as usize) * (height as usize));
    GeoTiffBuilder::new(width, height)
        .geo_bbox(epsg, bbox)
        .pixels_f32(pixels)
        .write(path);
}

/// Grid geometry for [`write_f32_projected_geotiff`].
#[derive(Debug, Clone, Copy)]
pub struct ProjectedGrid {
    pub width: u32,
    pub height: u32,
    pub epsg: u16,
    pub origin_x: f64,
    pub origin_y: f64,
    pub pixel_size: f64,
}

/// Write an uncompressed single-strip Float32 projected GeoTIFF with origin and square pixel size.
pub fn write_f32_projected_geotiff(path: &Path, grid: &ProjectedGrid, pixels: &[f32]) {
    let ProjectedGrid {
        width,
        height,
        epsg,
        origin_x,
        origin_y,
        pixel_size,
    } = *grid;
    GeoTiffBuilder::new(width, height)
        .geo_projected(epsg, origin_x, origin_y, pixel_size)
        .pixels_f32(pixels)
        .write(path);
}

/// Geographic EPSG:4326 raster grid geometry shared by COG and Zarr test writers.
#[derive(Debug, Clone, Copy)]
pub struct Grid4326 {
    pub width: u32,
    pub height: u32,
    pub origin_lon: f64,
    pub origin_lat: f64,
    pub px_w: f64,
    pub px_h: f64,
}

/// Write an uncompressed tiled Float32 EPSG:4326 GeoTIFF with optional constant-value overview IFD.
pub fn write_tiled_f32_cog(
    path: &Path,
    grid: Grid4326,
    tile_size: (u32, u32),
    val_at: impl Fn(u32, u32) -> f32,
    ovr: Option<(u32, u32, f32)>,
) {
    let build_tiles =
        |w: u32, h: u32, tw: u32, th: u32, fill: &dyn Fn(u32, u32) -> f32| -> Vec<Vec<u8>> {
            let (ntx, nty) = (w.div_ceil(tw), h.div_ceil(th));
            let mut tiles = Vec::with_capacity((ntx * nty) as usize);
            for ty in 0..nty {
                for tx in 0..ntx {
                    let mut tile = Vec::with_capacity((tw * th * 4) as usize);
                    for py in 0..th {
                        for px in 0..tw {
                            let (gx, gy) = (tx * tw + px, ty * th + py);
                            let v = if gx < w && gy < h {
                                fill(gx, gy)
                            } else {
                                f32::NAN
                            };
                            tile.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    tiles.push(tile);
                }
            }
            tiles
        };

    let (tile_w, tile_h) = tile_size;
    let mut b = GeoTiffBuilder::new(grid.width, grid.height)
        .bps(32)
        .sample_format(3)
        .tiled(tile_w, tile_h)
        .geo_4326_xy(grid.origin_lon, grid.origin_lat, grid.px_w, grid.px_h)
        .tiles_bytes(build_tiles(
            grid.width,
            grid.height,
            tile_w,
            tile_h,
            &val_at,
        ));
    if let Some((ow, oh, ovr_val)) = ovr {
        let (otw, oth) = ((ow / 2).clamp(16, tile_w), (oh / 2).clamp(16, tile_h));
        b = b.overview(
            GeoTiffBuilder::new(ow, oh)
                .bps(32)
                .sample_format(3)
                .tiled(otw, oth)
                .tiles_bytes(build_tiles(ow, oh, otw, oth, &|_, _| ovr_val)),
        );
    }
    b.write(path);
}

/// Write a tiled Float32 EPSG:4326 GeoTIFF sampled at pixel centers `(lon, lat)`.
pub fn write_f32_cog_4326(path: &Path, grid: Grid4326, val_at_center: impl Fn(f64, f64) -> f32) {
    write_tiled_f32_cog(
        path,
        grid,
        (64.min(grid.width), 64.min(grid.height)),
        |gx, gy| {
            val_at_center(
                grid.origin_lon + (gx as f64 + 0.5) * grid.px_w,
                grid.origin_lat - (gy as f64 + 0.5) * grid.px_h,
            )
        },
        None,
    );
}

/// Decode a full internal mask IFD (stripped or tiled) into row-major `0`/`255` bytes.
pub fn decode_mask_ifd(file: &[u8], mask: &cogzilla_tiff::MaskIfdMeta) -> Vec<u8> {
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
                    out[(y0 + ry) * w + (x0 + rx)] = decoded[ry * (mask.tile_width as usize) + rx];
                }
            }
        }
    }
    out
}

/// Decode every band of `ifd` (stripped or tiled, any compression) into row-major `f64` pixels.
pub fn decode_ifd_bands_f64(file: &[u8], ifd: &cogzilla_tiff::IfdMeta) -> Vec<Vec<f64>> {
    let w = ifd.width as usize;
    let h = ifd.height as usize;
    let bands = ifd.samples_per_pixel as usize;
    let planar = matches!(ifd.planar_config, cogzilla_tiff::PlanarConfig::Planar);
    let planes = if planar { bands } else { 1 };
    let mut out = vec![vec![0.0f64; w * h]; bands];
    for plane in 0..planes {
        for ty in 0..ifd.tiles_down {
            for tx in 0..ifd.tiles_across {
                let (off, cnt) = ifd
                    .tile_byte_range(tx, ty, plane as u16)
                    .expect("tile byte range");
                let slice = &file[off as usize..off as usize + cnt as usize];
                let tile_idx = ifd.tile_index(tx, ty, plane as u16);
                let tile_h = ifd.block_height(tile_idx as u32);
                let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
                    slice,
                    &ifd.layout,
                    None,
                    tile_h,
                )
                .expect("decode tile");
                let x0 = (tx as usize) * (ifd.tile_width as usize);
                let y0 = (ty as usize) * (ifd.tile_height as usize);
                let vw = w.saturating_sub(x0).min(ifd.tile_width as usize);
                let vh = h.saturating_sub(y0).min(tile_h as usize);
                for (b_local, db) in decoded.bands.iter().enumerate() {
                    let band = &mut out[if planar { plane } else { b_local }];
                    for ry in 0..vh {
                        for rx in 0..vw {
                            let src_i = ry * (ifd.tile_width as usize) + rx;
                            band[(y0 + ry) * w + (x0 + rx)] = db.data.get_f64(src_i);
                        }
                    }
                }
            }
        }
    }
    out
}
