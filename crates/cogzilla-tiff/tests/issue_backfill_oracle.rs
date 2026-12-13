//! Ignored differential oracle cases surfacing #2835 (`cogzilla-tiff`).

use cogzilla_tiff::geotiff::{encode_geotiff_f32, encode_geotiff_from_f32_npy};
use cogzilla_tiff::parse_cog;

fn build_f32_npy(shape: [usize; 3], val: f32) -> Vec<u8> {
    let header_dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}, {}), }}",
        shape[0], shape[1], shape[2]
    );
    let mut header = header_dict.into_bytes();
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(b' ');
    }
    header.push(b'\n');
    let mut out = Vec::with_capacity(10 + header.len() + shape[0] * shape[1] * shape[2] * 4);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(&header);
    for _ in 0..(shape[0] * shape[1] * shape[2]) {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

#[test]
#[ignore = "tracks #2835: encode_geotiff_from_f32_npy silently clamps uncompressed strip width/height to 4096"]
fn encode_geotiff_from_f32_npy_does_not_clamp_dims_to_4096_2835() {
    let npy = build_f32_npy([1, 2, 5000], 1.5);
    let tiff = encode_geotiff_from_f32_npy(&npy, [0.0, 0.0, 5000.0, 2.0], 4326, false)
        .expect("f32 NPY encoding must succeed");
    let index = parse_cog(&tiff).expect("encoded GeoTIFF must parse");
    assert_eq!(
        index.ifds[0].width, 5000,
        "width 5000 must not be silently clamped to 4096"
    );
}

#[test]
#[ignore = "tracks #2835: encode_geotiff_f32 silently caps band count at 15"]
fn encode_geotiff_f32_preserves_more_than_15_bands_2835() {
    let bands = 20usize;
    let raw = vec![0u8; bands * 2 * 2 * 4];
    let tiff = encode_geotiff_f32(2, 2, &raw, [0.0, 0.0, 2.0, 2.0], 4326, false);
    let index = parse_cog(&tiff).expect("encoded GeoTIFF must parse");
    assert_eq!(
        index.ifds[0].samples_per_pixel, 20,
        "20-band Float32 GeoTIFF must not silently drop bands past 15"
    );
}
