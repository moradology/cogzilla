#![cfg(feature = "jpeg")]
//! Sequential 4:2:0 streams written by libjpeg-turbo (see data/3342/generate.sh),
//! checked against its decoder through the public tile and image entrypoints.

use cogzilla_codec::{
    BlockLayout, ByteOrder, Compression, PlanarConfig, Predictor, decode_jpeg_image, decode_tile,
};
use cogzilla_raster::SampleType;
use zune_jpeg::{
    JpegDecoder,
    zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions},
};

fn tile(jpeg: &[u8], width: u32, height: u32) -> Vec<u8> {
    tile_as(jpeg, width, height, 6, 3)
}

fn tile_as(jpeg: &[u8], width: u32, height: u32, photometric: u16, bands: u16) -> Vec<u8> {
    let layout = BlockLayout {
        tile_width: width,
        tile_height: height,
        samples_per_pixel: bands,
        sample_type: SampleType::Uint8,
        compression: Compression::Jpeg,
        predictor: Predictor::None,
        planar_config: PlanarConfig::Chunky,
        byte_order: ByteOrder::Little,
        photometric,
        extra_samples: Vec::new(),
        is_stripped: false,
        ycbcr: None,
        jpeg_tables: None,
    };
    let bands = usize::from(bands);
    let tile = decode_tile(jpeg, &layout, None).unwrap();
    (0..(width * height) as usize * bands)
        .map(|i| tile.bands[i % bands].data.get_f32(i / bands) as u8)
        .collect()
}

#[test]
fn white_multi_scan_tile_stays_white() {
    let jpeg = include_bytes!("data/3342/1x9-scans.jpg");
    assert_eq!(tile(jpeg, 1, 9), [255; 27]);
    assert_eq!(decode_jpeg_image(jpeg).unwrap().pixels, [255; 27]);
}

fn renumber(jpeg: &[u8], ids: [u8; 3]) -> Vec<u8> {
    let sof = jpeg.windows(2).position(|w| w == [0xff, 0xc0]).unwrap();
    let sos = jpeg.windows(2).position(|w| w == [0xff, 0xda]).unwrap();
    let mut jpeg = jpeg.to_vec();
    for (i, id) in ids.into_iter().enumerate() {
        jpeg[sof + 10 + i * 3] = id;
        jpeg[sos + 5 + i * 2] = id;
    }
    jpeg
}

/// zune-jpeg alone. YCbCr and Luma output skip its color conversion.
fn zune(jpeg: &[u8], out: ColorSpace) -> Vec<u8> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(out);
    JpegDecoder::new_with_options(ZCursor::new(jpeg), options)
        .decode()
        .unwrap()
}

#[test]
fn rgb_and_gray_tiles_bypass_ycbcr_conversion() {
    let jpeg = include_bytes!("data/2995/53x37.jpg");
    let raw = zune(jpeg, ColorSpace::YCbCr);
    let luma = zune(jpeg, ColorSpace::Luma);
    assert_ne!(raw, include_bytes!("data/2995/standalone.rgb"));
    // Photometric=2 returns the stored components whatever the IDs say.
    assert!(tile_as(jpeg, 53, 37, 2, 3) == raw);
    let rgb_ids = renumber(jpeg, *b"RGB");
    assert!(tile_as(&rgb_ids, 53, 37, 2, 3) == raw);
    // Photometric=1 has one band, so only luma is returned.
    assert!(tile_as(jpeg, 53, 37, 1, 1) == luma);
    // With three bands it defers to the stream's color space, unlike 6.
    assert!(tile_as(&rgb_ids, 53, 37, 1, 3) == raw);
    assert!(tile_as(&rgb_ids, 53, 37, 6, 3) == include_bytes!("data/2995/standalone.rgb"));
}

#[test]
fn standalone_rgb_component_ids_stay_rgb() {
    let jpeg = include_bytes!("data/2995/53x37.jpg");
    let image = decode_jpeg_image(&renumber(jpeg, *b"RGB")).unwrap();
    assert!(image.pixels == zune(jpeg, ColorSpace::YCbCr));
}

#[test]
fn component_ids_do_not_change_narrow_chroma() {
    let jpeg = include_bytes!("data/3342/1x3.jpg");
    // R/G/B IDs too: PhotometricInterpretation, not the IDs, sets the colors.
    for ids in [[1, 2, 3], [0, 1, 2], [10, 20, 30], [82, 71, 66], [3, 1, 2]] {
        assert_eq!(
            tile(&renumber(jpeg, ids), 1, 3),
            [252, 1, 0, 254, 3, 0, 0, 0, 253],
            "component IDs {ids:?}"
        );
    }
}

#[test]
fn photometric_overrides_adobe_transform() {
    let mut jpeg = include_bytes!("data/3342/1x3.jpg").to_vec();
    // Replace JFIF with Adobe transform 0. GDAL 3.12.2 still reads YCbCr.
    jpeg.splice(2..20, *b"\xff\xee\x00\x0eAdobe\x00\x64\0\0\0\0\0");
    assert_eq!(tile(&jpeg, 1, 3), [252, 1, 0, 254, 3, 0, 0, 0, 253]);
}

#[test]
fn jpegtran_scan_layouts_match_djpeg() {
    let oracle = include_bytes!("data/2995/standalone.rgb");
    for (name, jpeg) in [
        (
            "Y; Cb; Cr",
            &include_bytes!("data/3342/53x37-y-cb-cr.jpg")[..],
        ),
        ("Y Cb; Cr", include_bytes!("data/3342/53x37-ycb-cr.jpg")),
        ("Cb Cr; Y", include_bytes!("data/3342/53x37-cbcr-y.jpg")),
    ] {
        assert!(tile(jpeg, 53, 37) == oracle, "tile {name}");
        assert!(
            decode_jpeg_image(jpeg).unwrap().pixels == oracle,
            "image {name}"
        );
    }
}

#[test]
fn non_uint8_jpeg_tile_is_unsupported_3274() {
    let layout = BlockLayout {
        tile_width: 8,
        tile_height: 8,
        samples_per_pixel: 1,
        sample_type: SampleType::Uint12,
        compression: Compression::Jpeg,
        predictor: Predictor::None,
        planar_config: PlanarConfig::Chunky,
        byte_order: ByteOrder::Little,
        photometric: 1,
        extra_samples: Vec::new(),
        is_stripped: false,
        ycbcr: None,
        jpeg_tables: None,
    };
    assert!(matches!(
        decode_tile(&[0xFF, 0xD8, 0xFF, 0xD9], &layout, None),
        Err(cogzilla_codec::CodecError::Unsupported(_))
    ));
}
