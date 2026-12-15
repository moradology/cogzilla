#![cfg(feature = "jpeg")]

use cogzilla_codec::{
    BlockLayout, ByteOrder, Compression, PlanarConfig, Predictor, decode_jpeg_image, decode_tile,
};
use cogzilla_raster::SampleType;

fn compare(rgb: &[u8], oracle: &[u8], width: usize) {
    assert_eq!(rgb.len(), oracle.len());
    let mut maxima = [0; 16];
    for (i, (&a, &b)) in rgb.iter().zip(oracle).enumerate() {
        let col = (i / 3 % width) % 16;
        maxima[col] = maxima[col].max(a.abs_diff(b));
    }
    assert!(maxima[14] <= 1, "column 14 spike: {maxima:?}");
    assert!(maxima.iter().all(|&d| d <= 1), "{maxima:?}");
}

fn check_tiff(tiff: &[u8], oracle: &[u8], width: usize, height: usize) {
    // Fixed little-endian IFD from generate.py. Tag 347 immediately precedes
    // the contiguous row-major abbreviated JPEG tiles.
    let tables = u32::from_le_bytes(tiff[162..166].try_into().unwrap()) as usize;
    let mut offset = tables + 142;
    let layout = BlockLayout {
        tile_width: 16,
        tile_height: 16,
        samples_per_pixel: 3,
        sample_type: SampleType::Uint8,
        compression: Compression::Jpeg,
        predictor: Predictor::None,
        planar_config: PlanarConfig::Chunky,
        byte_order: ByteOrder::Little,
        photometric: 6,
        extra_samples: Vec::new(),
        is_stripped: false,
        ycbcr: None,
        jpeg_tables: Some(tiff[tables..offset].into()),
    };
    let mut rgb = vec![0; width * height * 3];
    for top in (0..height).step_by(16) {
        for left in (0..width).step_by(16) {
            let end = offset
                + tiff[offset..]
                    .windows(2)
                    .position(|w| w == [0xff, 0xd9])
                    .unwrap()
                + 2;
            let tile = decode_tile(&tiff[offset..end], &layout, None).unwrap();
            offset = end;
            for y in 0..16.min(height - top) {
                for x in 0..16.min(width - left) {
                    for c in 0..3 {
                        rgb[((top + y) * width + left + x) * 3 + c] =
                            tile.bands[c].data.get_f32(y * 16 + x) as u8;
                    }
                }
            }
        }
    }
    assert_eq!(offset, tiff.len());
    compare(&rgb, oracle, width);
}

#[test]
fn single_tile_matches_gdal() {
    check_tiff(
        include_bytes!("data/2995/16x16.tif"),
        include_bytes!("data/2995/16x16.rgb"),
        16,
        16,
    );
}

#[test]
fn partial_edge_tiles_match_gdal() {
    check_tiff(
        include_bytes!("data/2995/53x37.tif"),
        include_bytes!("data/2995/53x37.rgb"),
        53,
        37,
    );
}

#[test]
fn odd_size_with_restart_markers_matches_djpeg() {
    let image = decode_jpeg_image(include_bytes!("data/2995/53x37.jpg")).unwrap();
    compare(
        &image.pixels,
        include_bytes!("data/2995/standalone.rgb"),
        53,
    );
}
