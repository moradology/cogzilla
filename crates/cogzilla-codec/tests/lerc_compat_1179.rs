//! Regression tests for GitHub issue #1179:
//! Validate LERC1 and LERC2 decoding, mask and nodata handling, and the
//! `LERC_DEFLATE` and `LERC_ZSTD` wrapper paths under compatible `0.5.2`
//! `lerc-core` / `lerc-reader` dependency requirements.

#![cfg(all(feature = "lerc", feature = "deflate", feature = "zstd"))]

use cogzilla_codec::{BlockLayout, ByteOrder, Compression, PlanarConfig, Predictor, decode_tile};
use cogzilla_raster::SampleType;

const EXPECTED_4X4: [Option<f32>; 16] = [
    Some(10.0),
    Some(20.0),
    Some(30.0),
    None,
    Some(40.0),
    Some(50.0),
    None,
    Some(70.0),
    Some(80.0),
    Some(90.0),
    Some(100.0),
    Some(110.0),
    Some(120.0),
    Some(130.0),
    Some(140.0),
    Some(150.0),
];

/// GDAL 3.12-encoded 4x4 float32 LERC2 strip with nodata = -9999.0 at (3, 0) and (2, 1).
const LERC2_4X4_F32: &[u8] = &[
    76, 101, 114, 99, 50, 32, 4, 0, 0, 0, 124, 56, 135, 45, 4, 0, 0, 0, 4, 0, 0, 0, 1, 0, 0, 0, 16,
    0, 0, 0, 8, 0, 0, 0, 143, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 135,
    195, 192, 0, 0, 0, 0, 0, 192, 98, 64, 0, 0, 0, 0, 0, 60, 28, 198, 0, 0, 22, 67, 1, 0, 0, 32,
    65, 0, 0, 160, 65, 0, 0, 240, 65, 0, 60, 28, 198, 0, 0, 32, 66, 0, 0, 72, 66, 0, 60, 28, 198,
    0, 0, 140, 66, 0, 0, 160, 66, 0, 0, 180, 66, 0, 0, 200, 66, 0, 0, 220, 66, 0, 0, 240, 66, 0, 0,
    2, 67, 0, 0, 12, 67, 0, 0, 22, 67,
];

/// Same 4x4 float32 tile encoded with GDAL `COMPRESS=LERC_DEFLATE`.
const LERC_DEFLATE_4X4_F32: &[u8] = &[
    120, 156, 243, 73, 45, 74, 54, 82, 96, 97, 96, 96, 168, 177, 104, 215, 5, 209, 32, 204, 8, 196,
    2, 64, 204, 1, 196, 253, 64, 204, 198, 128, 10, 26, 218, 15, 31, 0, 51, 14, 36, 57, 128, 105,
    27, 153, 99, 12, 12, 98, 206, 64, 125, 10, 142, 12, 12, 11, 128, 248, 131, 35, 68, 80, 193,
    137, 129, 193, 195, 9, 194, 238, 1, 178, 23, 0, 241, 22, 32, 62, 1, 196, 119, 128, 248, 3, 16,
    51, 57, 51, 48, 240, 56, 131, 12, 0, 0, 96, 153, 21, 231,
];

/// Same 4x4 float32 tile encoded with GDAL `COMPRESS=LERC_ZSTD`.
const LERC_ZSTD_4X4_F32: &[u8] = &[
    40, 181, 47, 253, 32, 143, 69, 3, 0, 50, 134, 20, 33, 160, 41, 173, 1, 127, 86, 126, 52, 202,
    43, 171, 202, 110, 123, 150, 195, 42, 85, 136, 95, 82, 166, 124, 250, 86, 101, 209, 148, 245,
    141, 17, 146, 2, 247, 124, 131, 207, 217, 166, 45, 179, 97, 182, 202, 22, 109, 19, 91, 108,
    106, 77, 175, 232, 165, 110, 238, 249, 82, 72, 40, 26, 146, 100, 129, 36, 3, 167, 92, 112, 194,
    27, 3, 132, 136, 28, 160, 14, 14, 200, 131, 17, 7, 32, 16, 90, 250, 119, 20, 104, 216, 222, 32,
    45, 65, 137, 177, 181, 213, 42, 1,
];

/// Minimal valid LERC1 (`CntZImage ` v11) 2x2 float32 block: `[10.0, 20.0, 30.0, 40.0]`.
const LERC1_2X2_F32: &[u8] = &[
    67, 110, 116, 90, 73, 109, 97, 103, 101, 32, 11, 0, 0, 0, 8, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 63, 1, 0, 0, 0, 1, 0, 0,
    0, 17, 0, 0, 0, 0, 0, 32, 66, 0, 0, 0, 32, 65, 0, 0, 160, 65, 0, 0, 240, 65, 0, 0, 32, 66,
];

fn layout(width: u32, height: u32, compression: Compression) -> BlockLayout {
    BlockLayout {
        tile_width: width,
        tile_height: height,
        sample_type: SampleType::Float32,
        samples_per_pixel: 1,
        planar_config: PlanarConfig::Chunky,
        compression,
        predictor: Predictor::None,
        byte_order: ByteOrder::Little,
        photometric: 1,
        extra_samples: Vec::new(),
        jpeg_tables: None,
        is_stripped: true,
        ycbcr: None,
    }
}

#[test]
fn lerc2_deflate_and_zstd_decode_values_and_nodata_1179() {
    for (name, compression, blob) in [
        ("LERC", Compression::Lerc, LERC2_4X4_F32),
        (
            "LERC_DEFLATE",
            Compression::LercDeflate,
            LERC_DEFLATE_4X4_F32,
        ),
        ("LERC_ZSTD", Compression::LercZstd, LERC_ZSTD_4X4_F32),
    ] {
        let tile = decode_tile(blob, &layout(4, 4, compression), Some(-9999.0))
            .unwrap_or_else(|e| panic!("{name} decode failed: {e}"));

        assert_eq!(tile.bands.len(), 1, "{name}: expected 1 band");
        let band = &tile.bands[0];
        assert!(!band.stats.all_nodata, "{name}: should have valid pixels");
        assert!(!band.stats.no_nodata, "{name}: should have nodata pixels");
        assert_eq!(band.stats.min, 10.0, "{name}: min mismatch");
        assert_eq!(band.stats.max, 150.0, "{name}: max mismatch");
        for (i, expected) in EXPECTED_4X4.iter().enumerate() {
            let v = band.data.get_f32(i);
            match expected {
                Some(exp) => assert_eq!(v, *exp, "{name}: pixel {i} mismatch"),
                None => assert!(v.is_nan(), "{name}: pixel {i} should be NaN, got {v}"),
            }
        }
    }
}

#[test]
fn lerc1_decodes_values_and_nodata_1179() {
    let tile = decode_tile(LERC1_2X2_F32, &layout(2, 2, Compression::Lerc), Some(30.0))
        .expect("LERC1 decode failed");

    let band = &tile.bands[0];
    assert!(!band.stats.all_nodata);
    assert!(!band.stats.no_nodata);
    assert_eq!(band.stats.min, 10.0);
    assert_eq!(band.stats.max, 40.0);
    assert_eq!(band.data.get_f32(0), 10.0);
    assert_eq!(band.data.get_f32(1), 20.0);
    assert!(band.data.get_f32(2).is_nan());
    assert_eq!(band.data.get_f32(3), 40.0);
}
