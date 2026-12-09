use super::*;
use cogzilla_tiff::{fixture::GeoTiffBuilder, geotiff::GeoTiffWriteOptions};

pub const TILE: TileCoord = TileCoord { z: 2, x: 2, y: 1 };
pub const BOUNDS: [f64; 4] = [0., 0., 90., 66.51326044311186];

pub fn tile(coord: TileCoord, size: u32, mode: ResampleMode) -> BenchTile {
    BenchTile::new(
        coord,
        size,
        RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0., 255.),
            colormap: ColormapName::Viridis,
        },
        mode,
        OutputFormat::Png,
    )
}

pub fn tiff(bounds: [f64; 4], epsg: u16, seed: u32, size: u32) -> Vec<u8> {
    GeoTiffBuilder::new(size, size)
        .epsg(epsg)
        .bounds(bounds)
        .options(GeoTiffWriteOptions {
            tile_size: Some(64),
            ..Default::default()
        })
        .build_f32_fn(1, |_, x, y| ((3 * x + 5 * y + seed) % 251) as f32)
}

pub fn elapsed_us(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e6
}
