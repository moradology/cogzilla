//! Reads `write_geotiff` output back, both with a minimal IFD walker (tag order, counts,
//! offsets inside the file) and with `cogzilla_tiff::parse_cog`.

use crate::{PlanarConfig, parse_cog};
use bytes::BufMut;
use cogzilla_raster::SampleType;

#[test]
fn f32_overview_negative_zeros_average_to_positive_zero() {
    use super::{
        AlphaReduction, Downsample2xParams, GeoTiffSample, SampleValidity, TiffValidityPlan,
        downsample_2x_raw,
    };

    let source = (-0.0f32).to_le_bytes().repeat(4);
    let (raw, _) = downsample_2x_raw(
        &source,
        SampleValidity::ALL_VALID,
        Downsample2xParams {
            src_w: 2,
            src_h: 2,
            plan: &TiffValidityPlan::declared(&planar(
                GeoTiffSample::F32,
                1,
                GeoTiffPhotometric::MinIsBlack,
                &[],
            )),
            alpha: AlphaReduction::Mask,
        },
    );
    assert_eq!(raw, 0.0f32.to_le_bytes());
}

pub(super) fn test_encode_npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let mut s = String::from("(");
    for (i, d) in shape.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&d.to_string());
    }
    if shape.len() == 1 {
        s.push(',');
    }
    s.push(')');
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {s}, }}");
    let total_unpadded = 10 + dict.len() + 1;
    let pad = (64 - (total_unpadded % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');
    let mut out = Vec::with_capacity(10 + dict.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out
}

pub(super) fn test_encode_npy_f32_header(bands: usize, height: u32, width: u32) -> Vec<u8> {
    test_encode_npy_header("<f4", &[bands, height as usize, width as usize])
}

use super::retype_tests::retype_f32_geotiff;
use super::*;

const GEO: [f64; 4] = [8.0, 45.0, 9.0, 46.0];
const MERC: [f64; 4] = [-1000.0, 2000.0, 3000.0, 5000.0];

struct Entry {
    tag: u16,
    ty: u16,
    count: u32,
    value: [u8; 4],
}

struct Ifd<'a> {
    file: &'a [u8],
    entries: Vec<Entry>,
    /// End of the IFD itself (after the next-IFD pointer).
    end: usize,
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// Walk the single IFD, checking the header and that tags strictly ascend.
fn read_ifd(file: &[u8]) -> Ifd<'_> {
    assert_eq!(
        &file[..4],
        b"II\x2a\x00",
        "little-endian Classic TIFF magic"
    );
    let at = u32_at(file, 4) as usize;
    assert_eq!(at, 8);
    let n = u16_at(file, at) as usize;
    let entries: Vec<Entry> = (0..n)
        .map(|i| {
            let e = at + 2 + 12 * i;
            Entry {
                tag: u16_at(file, e),
                ty: u16_at(file, e + 2),
                count: u32_at(file, e + 4),
                value: [file[e + 8], file[e + 9], file[e + 10], file[e + 11]],
            }
        })
        .collect();
    assert!(
        entries.windows(2).all(|w| w[0].tag < w[1].tag),
        "tags strictly ascending"
    );
    let end = at + 2 + 12 * n + 4;
    assert_eq!(u32_at(file, end - 4), 0, "no second IFD");
    Ifd { file, entries, end }
}

impl Ifd<'_> {
    fn tags(&self) -> Vec<u16> {
        self.entries.iter().map(|e| e.tag).collect()
    }

    fn entry(&self, tag: u16) -> &Entry {
        self.entries
            .iter()
            .find(|e| e.tag == tag)
            .unwrap_or_else(|| panic!("tag {tag} missing"))
    }

    fn has(&self, tag: u16) -> bool {
        self.entries.iter().any(|e| e.tag == tag)
    }

    /// File range of an out-of-line value, `None` when it sits in the entry.
    fn out_of_line(&self, e: &Entry) -> Option<std::ops::Range<usize>> {
        let size = match e.ty {
            2 => 1,
            3 => 2,
            4 => 4,
            12 => 8,
            other => panic!("unexpected field type {other} on tag {}", e.tag),
        } * e.count as usize;
        (size > 4).then(|| {
            let at = u32::from_le_bytes(e.value) as usize;
            assert_eq!(at % 2, 0, "tag {} value on a word boundary", e.tag);
            assert!(
                at >= self.end && at + size <= self.file.len(),
                "tag {} value in file",
                e.tag
            );
            at..at + size
        })
    }

    fn payload(&self, tag: u16, ty: u16) -> Vec<u8> {
        let e = self.entry(tag);
        assert_eq!(e.ty, ty, "field type of tag {tag}");
        match self.out_of_line(e) {
            Some(range) => self.file[range].to_vec(),
            None => {
                let size = e.count as usize * if ty == 4 { 4 } else { ty as usize - 1 };
                e.value[..size].to_vec()
            }
        }
    }

    fn shorts(&self, tag: u16) -> Vec<u16> {
        self.payload(tag, 3)
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    fn longs(&self, tag: u16) -> Vec<u32> {
        self.payload(tag, 4)
            .chunks_exact(4)
            .map(|c| u32_at(c, 0))
            .collect()
    }

    fn doubles(&self, tag: u16) -> Vec<f64> {
        self.payload(tag, 12)
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

fn sample_type(sample: GeoTiffSample) -> SampleType {
    match sample {
        GeoTiffSample::U8 => SampleType::Uint8,
        GeoTiffSample::I8 => SampleType::Int8,
        GeoTiffSample::U16 => SampleType::Uint16,
        GeoTiffSample::I16 => SampleType::Int16,
        GeoTiffSample::U32 => SampleType::Uint32,
        GeoTiffSample::I32 => SampleType::Int32,
        GeoTiffSample::U64 => SampleType::Uint64,
        GeoTiffSample::I64 => SampleType::Int64,
        GeoTiffSample::F32 => SampleType::Float32,
        GeoTiffSample::F64 => SampleType::Float64,
    }
}

/// Distinct bytes per position so a misplaced strip cannot go unnoticed.
fn pixels(spec: &GeoTiffSpec<'_>) -> Vec<u8> {
    (0..spec.pixel_bytes())
        .map(|i| (i * 31 + 7) as u8)
        .collect()
}

/// Write `spec` + `data` and check everything that must hold for any spec. Returns the file.
fn write_and_check(spec: &GeoTiffSpec<'_>, data: &[u8]) -> Bytes {
    assert_eq!(data.len(), spec.pixel_bytes());
    let file = write_geotiff(spec, |buf| buf.put_slice(data));
    let ifd = read_ifd(&file);
    let bands = spec.bands as usize;
    let planar = spec.layout == GeoTiffLayout::Planar && bands > 1;

    let mut want_tags = vec![256, 257, 258, 259, 262, 273, 277, 278, 279, 284];
    if !spec.extra_samples.is_empty() {
        want_tags.push(338);
    }
    if spec.sample_format_tag {
        want_tags.push(339);
    }
    want_tags.extend([33550, 33922, 34735]);
    if spec.nodata.is_some() {
        want_tags.push(42113);
    }
    assert_eq!(ifd.tags(), want_tags);

    assert_eq!(ifd.longs(256), [spec.width]);
    assert_eq!(ifd.longs(257), [spec.height]);
    assert_eq!(ifd.shorts(258), vec![spec.sample.bits(); bands]);
    assert_eq!(ifd.shorts(259), [1]);
    assert_eq!(ifd.shorts(262), [spec.photometric as u16]);
    assert_eq!(ifd.shorts(277), [spec.bands]);
    assert_eq!(ifd.longs(278), [spec.height]);
    assert_eq!(ifd.shorts(284), [if planar { 2 } else { 1 }]);
    if !spec.extra_samples.is_empty() {
        assert_eq!(ifd.shorts(338), spec.extra_samples);
    }
    if spec.sample_format_tag {
        assert_eq!(ifd.shorts(339), vec![spec.sample.format(); bands]);
    }

    // Strips: after every tag value, back to back, ending exactly at end of file, and
    // holding the input bytes in order.
    let offsets = ifd.longs(273);
    let counts = ifd.longs(279);
    let n_strips = if planar { bands } else { 1 };
    assert_eq!(offsets.len(), n_strips);
    assert_eq!(counts.len(), n_strips);
    let meta_end = ifd
        .entries
        .iter()
        .filter_map(|e| ifd.out_of_line(e))
        .map(|r| r.end)
        .max()
        .unwrap();
    // (rounded up to a word boundary after odd-length GDAL_NODATA text)
    assert_eq!(
        offsets[0] as usize,
        meta_end.next_multiple_of(2),
        "pixels follow the last tag value"
    );
    let mut at = offsets[0] as usize;
    for (&off, &count) in offsets.iter().zip(&counts) {
        assert_eq!(off as usize, at);
        assert_eq!(count as usize, data.len() / n_strips);
        at += count as usize;
    }
    assert_eq!(at, file.len());
    assert_eq!(&file[offsets[0] as usize..], data);

    // Georeferencing tail.
    let dx = (spec.bbox[2] - spec.bbox[0]) / f64::from(spec.width);
    let dy = (spec.bbox[3] - spec.bbox[1]) / f64::from(spec.height);
    assert_eq!(ifd.doubles(33550), [dx, dy, 0.0]);
    assert_eq!(
        ifd.doubles(33922),
        [0.0, 0.0, 0.0, spec.bbox[0], spec.bbox[3], 0.0]
    );
    let (model, key) = if spec.epsg == 4326 {
        (2, 2048)
    } else {
        (1, 3072)
    };
    assert_eq!(
        ifd.shorts(34735),
        [
            1, 1, 0, 3, 1024, 0, 1, model, 1025, 0, 1, 1, key, 0, 1, spec.epsg
        ]
    );
    if let Some(nodata) = spec.nodata {
        let mut want = nodata.as_bytes().to_vec();
        want.push(0);
        assert_eq!(ifd.payload(42113, 2), want);
    }

    // The repo's own reader agrees.
    let index = parse_cog(&file).expect("cogzilla-tiff opens the file");
    assert_eq!(index.ifds.len(), 1);
    assert!(index.is_georeferenced());
    let full = index.full_res();
    assert_eq!((full.width, full.height), (spec.width, spec.height));
    assert_eq!(full.samples_per_pixel, spec.bands);
    assert_eq!(full.sample_type, sample_type(spec.sample));
    assert_eq!(
        full.planar_config,
        if planar {
            PlanarConfig::Planar
        } else {
            PlanarConfig::Chunky
        }
    );
    assert!(full.is_stripped);
    assert_eq!(
        (full.tile_width, full.tile_height),
        (spec.width, spec.height)
    );
    assert_eq!(full.photometric, spec.photometric as u16);
    assert_eq!(full.extra_samples, spec.extra_samples);
    for band in 0..n_strips {
        assert_eq!(
            full.tile_byte_range(0, 0, band as u16),
            Some((u64::from(offsets[band]), counts[band]))
        );
    }
    assert_eq!(full.pixel_to_crs_pt(0.0, 0.0), (spec.bbox[0], spec.bbox[3]));
    let (x1, y1) = full.pixel_to_crs_pt(f64::from(spec.width), f64::from(spec.height));
    assert!((x1 - spec.bbox[2]).abs() < 1e-9 && (y1 - spec.bbox[1]).abs() < 1e-9);
    if spec.epsg == 4326 {
        assert_eq!(index.geo_keys.model_type, Some(2));
        assert_eq!(index.geo_keys.geographic_type, Some(4326));
    } else {
        assert_eq!(index.geo_keys.model_type, Some(1));
        assert_eq!(index.geo_keys.projected_cs_type, Some(spec.epsg));
    }
    match spec.nodata {
        None => assert_eq!(index.nodata, None),
        Some("nan") => assert!(index.nodata.is_some_and(f32::is_nan)),
        Some(text) => assert_eq!(index.nodata, text.parse::<f32>().ok()),
    }
    file
}

fn planar(
    sample: GeoTiffSample,
    bands: u16,
    photometric: GeoTiffPhotometric,
    extra_samples: &[u16],
) -> GeoTiffSpec<'_> {
    GeoTiffSpec {
        width: 5,
        height: 3,
        bands,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Planar,
        photometric,
        extra_samples,
        nodata: None,
        bbox: GEO,
        epsg: 4326,
    }
}

#[test]
fn affine_dataset_mask_replaces_nodata_at_every_resolution() {
    let spec = GeoTiffSpec {
        width: 32,
        height: 2,
        nodata: Some("0"),
        ..planar(GeoTiffSample::U8, 1, GeoTiffPhotometric::MinIsBlack, &[])
    };
    let options = GeoTiffWriteOptions {
        tile_size: Some(16),
        overviews: true,
        ..Default::default()
    };
    let write = |mask| {
        try_write_geotiff_affine_with_options_and_mask(
            &spec,
            [1., 0., 0., 0., -1., 2.],
            options,
            Some(mask),
            |out| out.extend_from_slice(&[0, 100, 100, 100].repeat(16)),
        )
    };
    assert!(matches!(
        write(vec![255; 63]),
        Err(cogzilla_codec::CodecError::SizeMismatch {
            expected: 64,
            got: 63
        })
    ));
    let mask = [255, 0, 0, 0].repeat(16);
    let bytes = write(mask.clone()).unwrap();
    let index = parse_cog(&bytes).unwrap();
    assert_eq!(index.nodata_f64, None);
    assert_eq!(index.ifds.len(), 2);
    for (ifd, expected) in index.ifds.iter().zip([mask, [255, 0].repeat(8)]) {
        let mask_ifd = ifd.mask_ifd.as_ref().unwrap();
        assert_eq!(decode_mask_ifd_pixels(&bytes, mask_ifd).unwrap(), expected);
    }
}

#[test]
fn planar_single_band_uint16_is_one_inline_strip() {
    let spec = planar(GeoTiffSample::U16, 1, GeoTiffPhotometric::MinIsBlack, &[]);
    let file = write_and_check(&spec, &pixels(&spec));
    let ifd = read_ifd(&file);
    // One band is written as chunky with StripOffsets / StripByteCounts in their entries.
    assert_eq!(ifd.shorts(284), [1]);
    assert_eq!(ifd.entry(273).count, 1);
    assert_eq!(ifd.longs(279), [5 * 3 * 2]);
    assert_eq!(ifd.shorts(258), [16]);
    assert_eq!(ifd.shorts(339), [1]);
    assert!(!ifd.has(338));
    // 14 entries, nothing out of line but the 104-byte geo tail.
    assert_eq!(file.len(), 8 + 2 + 12 * 14 + 4 + 104 + 30);
}

#[test]
fn planar_rgb_uint8_with_mask_band() {
    let spec = planar(GeoTiffSample::U8, 4, GeoTiffPhotometric::Rgb, &[2]);
    let data = pixels(&spec);
    let file = write_and_check(&spec, &data);
    let ifd = read_ifd(&file);
    assert_eq!(ifd.shorts(262), [2]);
    assert_eq!(ifd.shorts(284), [2]);
    assert_eq!(ifd.shorts(338), [2]);
    assert_eq!(ifd.shorts(258), [8, 8, 8, 8]);
    let offsets = ifd.longs(273);
    assert_eq!(ifd.longs(279), [15, 15, 15, 15]);
    // Each strip is one whole band of the band-major input.
    for (band, &off) in offsets.iter().enumerate() {
        assert_eq!(
            &file[off as usize..off as usize + 15],
            &data[band * 15..(band + 1) * 15]
        );
    }
}

#[test]
fn planar_two_band_int16() {
    let spec = planar(GeoTiffSample::I16, 2, GeoTiffPhotometric::MinIsBlack, &[0]);
    let file = write_and_check(&spec, &pixels(&spec));
    let ifd = read_ifd(&file);
    // Two SHORTs fit in the entry; two LONG strip offsets do not.
    assert!(ifd.out_of_line(ifd.entry(258)).is_none());
    assert!(ifd.out_of_line(ifd.entry(339)).is_none());
    assert!(ifd.out_of_line(ifd.entry(273)).is_some());
    assert!(ifd.out_of_line(ifd.entry(279)).is_some());
    assert_eq!(ifd.shorts(258), [16, 16]);
    assert_eq!(ifd.shorts(339), [2, 2]);
    assert_eq!(ifd.shorts(338), [0]);
    assert_eq!(ifd.longs(279), [30, 30]);
}

#[test]
fn planar_float64() {
    let one = planar(GeoTiffSample::F64, 1, GeoTiffPhotometric::MinIsBlack, &[]);
    let file = write_and_check(&one, &pixels(&one));
    let ifd = read_ifd(&file);
    assert_eq!((ifd.shorts(258), ifd.shorts(339)), (vec![64], vec![3]));
    assert_eq!(ifd.longs(279), [5 * 3 * 8]);

    // Five data bands and a mask: every SHORT array is out of line.
    let six = planar(
        GeoTiffSample::F64,
        6,
        GeoTiffPhotometric::MinIsBlack,
        &[0, 0, 0, 0, 2],
    );
    let file = write_and_check(&six, &pixels(&six));
    let ifd = read_ifd(&file);
    for tag in [258, 338, 339, 273, 279] {
        assert!(ifd.out_of_line(ifd.entry(tag)).is_some(), "tag {tag}");
    }
    assert_eq!(ifd.longs(279), [120; 6]);
}

#[test]
fn three_band_photometric_matches_mask_placement() {
    use cogzilla_raster::SampleType as T;
    let bbox = [0.0, 0.0, 2.0, 1.0];
    let f32s: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    // Three float data bands plus an independent dataset mask.
    let f32_tif = encode_geotiff_f32(2, 1, &f32s, bbox, 4326, true);
    let index = parse_cog(&f32_tif).unwrap();
    let ifd = index.full_res();
    assert_eq!(ifd.photometric, 1);
    assert_eq!(ifd.extra_samples, [0, 0]);
    assert!(ifd.mask_ifd.is_some());
    // 3-band Float64 with mask -> MinIsBlack (1), ExtraSamples=[0, 0] + internal 1-bit mask IFD (#1158)
    let f64_tif = write_geotiff_typed_f64(
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        3,
        T::Float64,
        GeoTiffGridSpec::uncompressed(2, 1, bbox, 4326, true),
    );
    let idx_f64 = crate::parse_cog(&f64_tif).unwrap();
    let ifd_f64 = idx_f64.full_res();
    assert_eq!(ifd_f64.photometric, 1);
    assert_eq!(ifd_f64.samples_per_pixel, 3);
    assert_eq!(ifd_f64.extra_samples, vec![0, 0]);
    assert!(
        ifd_f64.mask_ifd.is_some(),
        "Float64 with mask must emit internal mask IFD"
    );
    // Both unsigned types must be RGB for GDAL to recognize the fourth band as alpha.
    let u16_tif = retype_f32_geotiff(&f32_tif, T::Uint16, true).unwrap();
    let ifd = read_ifd(&u16_tif);
    assert_eq!(ifd.shorts(262), [2]);
    assert_eq!(ifd.shorts(338), [2]);
    // 3-band Uint8 retyped from f32 with mask -> Rgb (2), ExtraSamples=[2]
    let u8_tif = retype_f32_geotiff(&f32_tif, T::Uint8, true).unwrap();
    let ifd = read_ifd(&u8_tif);
    assert_eq!(ifd.shorts(262), [2]);
    assert_eq!(ifd.shorts(338), [2]);
}

#[test]
fn every_sample_type_in_both_layouts() {
    use GeoTiffSample::*;
    for sample in [U8, I8, U16, I16, U32, I32, F32, F64] {
        for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
            for (bands, extra) in [(1u16, &[][..]), (2, &[2]), (3, &[0, 0]), (4, &[0, 0, 2])] {
                let spec = GeoTiffSpec {
                    layout,
                    width: 3,
                    height: 7,
                    bbox: MERC,
                    epsg: 3857,
                    ..planar(sample, bands, GeoTiffPhotometric::MinIsBlack, extra)
                };
                write_and_check(&spec, &pixels(&spec));
            }
        }
    }
}

#[test]
fn unsigned_samples_may_omit_sample_format() {
    for sample in [GeoTiffSample::U8, GeoTiffSample::U16, GeoTiffSample::U32] {
        let spec = GeoTiffSpec {
            sample_format_tag: false,
            ..planar(sample, 3, GeoTiffPhotometric::MinIsBlack, &[0, 0])
        };
        let file = write_and_check(&spec, &pixels(&spec));
        assert!(!read_ifd(&file).has(339));
    }
}

#[test]
fn nodata_text_inline_and_out_of_line() {
    // Up to three characters and the NUL fit in the entry; longer text goes after the
    // GeoKey directory, padded so the pixels start on a word boundary.
    for (nodata, out_of_line) in [
        ("0", false),
        ("nan", false),
        ("-999", true),
        ("-32768", true),
        ("-9999.5", true),
    ] {
        for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
            let spec = GeoTiffSpec {
                nodata: Some(nodata),
                layout,
                ..planar(
                    GeoTiffSample::F32,
                    3,
                    GeoTiffPhotometric::MinIsBlack,
                    &[0, 0],
                )
            };
            let file = write_and_check(&spec, &pixels(&spec));
            let ifd = read_ifd(&file);
            let entry = ifd.entry(42113);
            assert_eq!(entry.count as usize, nodata.len() + 1);
            assert_eq!(ifd.out_of_line(entry).is_some(), out_of_line, "{nodata}");
            assert_eq!(ifd.longs(273)[0] % 2, 0);
        }
    }
}

#[test]
fn pixel_writer_shortfall_is_zero_filled() {
    let spec = planar(GeoTiffSample::U16, 2, GeoTiffPhotometric::MinIsBlack, &[0]);
    let full = write_and_check(&spec, &pixels(&spec));
    let short = write_geotiff(&spec, |buf| buf.put_slice(&[9; 7]));
    assert_eq!(short.len(), full.len());
    let pixel_off = full.len() - spec.pixel_bytes();
    assert_eq!(short[..pixel_off], full[..pixel_off]);
    assert_eq!(short[pixel_off..pixel_off + 7], [9; 7]);
    assert!(short[pixel_off + 7..].iter().all(|&b| b == 0));
}

#[test]
fn geographic_antimeridian_bbox_is_unwrapped() {
    let crossing = [170.0, -10.0, -170.0, 10.0];
    let spec = GeoTiffSpec {
        bbox: crossing,
        ..planar(GeoTiffSample::U8, 1, GeoTiffPhotometric::MinIsBlack, &[])
    };
    let file = write_geotiff(&spec, |buf| buf.put_slice(&pixels(&spec)));
    let ifd = read_ifd(&file);
    assert_eq!(ifd.doubles(33550), [20.0 / 5.0, 20.0 / 3.0, 0.0]);
    assert_eq!(ifd.doubles(33922), [0.0, 0.0, 0.0, 170.0, 10.0, 0.0]);
    // The same numbers in a projected CRS are not a wrap: |max_x - min_x|.
    let projected = GeoTiffSpec { epsg: 3857, ..spec };
    let file = write_geotiff(&projected, |buf| buf.put_slice(&pixels(&projected)));
    assert_eq!(
        read_ifd(&file).doubles(33550),
        [340.0 / 5.0, 20.0 / 3.0, 0.0]
    );
}

#[test]
fn wgs84_3d_antimeridian_scale_and_geokeys() {
    let spec = GeoTiffSpec {
        width: 20,
        height: 10,
        epsg: 4979,
        bbox: [170.0, -5.0, -170.0, 5.0],
        ..planar(GeoTiffSample::F32, 1, GeoTiffPhotometric::MinIsBlack, &[])
    };
    let file = write_geotiff(&spec, |buf| buf.put_slice(&pixels(&spec)));
    let ifd = read_ifd(&file);
    assert_eq!(ifd.doubles(33550), [1.0, 1.0, 0.0]);
    assert_eq!(ifd.doubles(33922), [0.0, 0.0, 0.0, 170.0, 5.0, 0.0]);
    assert_eq!(
        ifd.shorts(34735),
        [
            1, 1, 1, 4, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326, 4096, 0, 1, 4979,
        ]
    );
    assert_eq!(parse_cog(&file).unwrap().epsg(), Some(4979));
    let retyped = retype_f32_geotiff(&file, SampleType::Uint16, false).unwrap();
    assert_eq!(read_ifd(&retyped).shorts(34735), ifd.shorts(34735));
}

#[test]
fn nzgd49_antimeridian_extent_and_geokeys() {
    let spec = GeoTiffSpec {
        width: 3,
        height: 1,
        bbox: [170.0, -45.0, -175.0, -40.0],
        epsg: 4272,
        ..planar(GeoTiffSample::U8, 1, GeoTiffPhotometric::MinIsBlack, &[])
    };
    let file = write_geotiff(&spec, |buf| buf.put_slice(&[1, 2, 3]));
    let ifd = read_ifd(&file);
    assert_eq!(
        ifd.shorts(34735),
        [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4272]
    );
    let scale = ifd.doubles(33550);
    let tie = ifd.doubles(33922);
    assert_eq!(tie, [0.0, 0.0, 0.0, 170.0, -40.0, 0.0]);
    assert_eq!(tie[3] + scale[0] * f64::from(spec.width), 185.0);
    assert_eq!(tie[4] - scale[1] * f64::from(spec.height), -45.0);
}

#[test]
fn paris_meridian_geographic_extent_uses_grads() {
    let spec = GeoTiffSpec {
        width: 2,
        height: 1,
        bbox: [199.0, 0.0, -199.0, 1.0],
        epsg: 4807,
        ..planar(GeoTiffSample::U8, 1, GeoTiffPhotometric::MinIsBlack, &[])
    };
    assert_eq!(spec.pixel_size_and_corner().0, [1.0, 1.0]);
}

#[test]
fn wide_integer_nodata_tag_matches_stored_pixel() {
    for (kind, value) in [
        (SampleType::Uint64, 1_i64 << 60),
        (SampleType::Int64, -(1_i64 << 62)),
    ] {
        let file = write_geotiff_typed_f64_with_nodata_and_options(
            &[f64::NAN, 1.0],
            1,
            kind,
            Some(value as f64),
            GeoTiffGridSpec::uncompressed(2, 1, GEO, 4326, false),
        );
        let ifd = read_ifd(&file);
        assert_eq!(
            ifd.payload(TAG_GDAL_NODATA, TYPE_ASCII),
            format!("{value}\0").as_bytes()
        );
        let start = ifd.longs(TAG_STRIP_OFFSETS)[0] as usize;
        assert_eq!(&file[start..start + 8], &value.to_le_bytes());
        assert_eq!(&file[start + 8..start + 16], &1_i64.to_le_bytes());
    }
}

#[test]
fn extended_shifted_geographic_fiji_antimeridian_geokeys_and_scale() {
    // Fiji 1986 (EPSG:4720) is a Helmert-shifted geographic CRS in SHIFTED_GCS that
    // naturally straddles the antimeridian. Verify GeoKeys (1024=2, 2048=4720) and
    // unwrapped 1.0 deg/px scale on a 2x1 [179°E..-179°W] raster.
    let spec = GeoTiffSpec {
        width: 2,
        height: 1,
        bbox: [179.0, -18.0, -179.0, -17.0],
        epsg: 4720,
        ..planar(GeoTiffSample::U8, 1, GeoTiffPhotometric::MinIsBlack, &[])
    };
    let file = write_geotiff(&spec, |buf| buf.put_slice(&[10, 20]));
    let ifd = read_ifd(&file);
    assert_eq!(ifd.doubles(33550), [1.0, 1.0, 0.0]);
    assert_eq!(ifd.doubles(33922), [0.0, 0.0, 0.0, 179.0, -17.0, 0.0]);
    let gkd = ifd.shorts(34735);
    // Header [1, 1, 0, num_keys], followed by 4-u16 key records.
    let pairs: Vec<(u16, u16)> = gkd[4..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|k| (k[0], k[3]))
        .collect();
    assert!(
        pairs.contains(&(1024, 2)),
        "expected GTModelTypeGeoKey=2 (Geographic), got {pairs:?}"
    );
    assert!(
        pairs.contains(&(2048, 4720)),
        "expected GeographicTypeGeoKey=4720, got {pairs:?}"
    );
}

#[test]
fn large_dimensions_preserve_pixel_layout_without_4096_clamping_2835() {
    use cogzilla_raster::{BandIndex, SampleValue};

    // 1. encode_geotiff_from_f32_npy with width = 5000, height = 2 and distinct per-pixel values
    let (w, h) = (5000usize, 2usize);
    let mut f32_body = Vec::with_capacity(w * h * 4);
    for row in 0..h {
        for col in 0..w {
            let v = (row as f32) * 10_000.0 + (col as f32);
            f32_body.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut npy = test_encode_npy_header("<f4", &[1, h, w]);
    npy.extend_from_slice(&f32_body);
    let tiff = super::encode_geotiff_from_f32_npy(&npy, [0.0, 0.0, 5000.0, 2.0], 4326, false)
        .expect("5000x2 f32 NPY must encode");

    let ifd = read_ifd(&tiff);
    assert_eq!(ifd.longs(256), vec![5000]);
    assert_eq!(ifd.longs(257), vec![2]);
    assert_eq!(ifd.shorts(258), vec![32]);
    assert_eq!(ifd.shorts(277), vec![1]);
    assert_eq!(ifd.shorts(339), vec![3]);
    assert_eq!(ifd.longs(279), vec![(w * h * 4) as u32]);
    assert_eq!(ifd.longs(273)[0] as usize + w * h * 4, tiff.len());

    let idx = parse_cog(&tiff).unwrap();
    let decoded = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff)
        .unwrap();
    for (row, col) in [
        (0, 0),
        (0, 4095),
        (0, 4096),
        (0, 4999),
        (1, 0),
        (1, 4096),
        (1, 4999),
    ] {
        let expected = (row as f32) * 10_000.0 + (col as f32);
        let sample = decoded.sample(row * w + col).unwrap();
        assert!(sample.valid);
        assert_eq!(sample.value, SampleValue::F32(expected));
    }

    // 2. encode_geotiff_rgba with width = 5000, height = 2 preserves pixels past column 4096
    let mut rgba = vec![0u8; w * h * 4];
    for row in 0..h {
        for col in 0..w {
            let off = (row * w + col) * 4;
            rgba[off] = (col % 251) as u8;
            rgba[off + 1] = ((col / 251) % 251) as u8;
            rgba[off + 2] = (row * 100 + 7) as u8;
            rgba[off + 3] = 255;
        }
    }
    let rgba_tif = super::encode_geotiff_rgba(
        w as u32,
        h as u32,
        &rgba,
        [0.0, 0.0, 5000.0, 2.0],
        4326,
        false,
    );
    let rgba_idx = parse_cog(&rgba_tif).unwrap();
    assert_eq!(rgba_idx.full_res().width, 5000);
    assert_eq!(rgba_idx.full_res().height, 2);
    let r_band = rgba_idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&rgba_tif)
        .unwrap();
    let b_band = rgba_idx
        .block(0, (0, 0), BandIndex::new(3).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&rgba_tif)
        .unwrap();
    assert_eq!(
        r_band.sample(w + 4999).unwrap().value,
        SampleValue::U8((4999 % 251) as u8)
    );
    assert_eq!(b_band.sample(w + 4999).unwrap().value, SampleValue::U8(107));
}

#[test]
fn wide_band_counts_preserve_all_tags_and_decoded_pixels_2835() {
    use cogzilla_raster::{BandIndex, SampleValue};

    // 1. encode_geotiff_f32 with 20 bands (both without and with mask)
    let (w, h, bands) = (3usize, 2usize, 20usize);
    let mut raw = Vec::with_capacity(bands * w * h * 4);
    for b in 0..bands {
        for px in 0..(w * h) {
            let v = (b as f32) * 100.0 + (px as f32) + 0.5;
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let tif =
        super::encode_geotiff_f32(w as u32, h as u32, &raw, [0.0, 0.0, 3.0, 2.0], 4326, false);
    let ifd = read_ifd(&tif);
    assert_eq!(ifd.shorts(277), vec![20]);
    assert_eq!(ifd.shorts(258), vec![32; 20]);
    assert_eq!(ifd.shorts(339), vec![3; 20]);
    assert_eq!(ifd.shorts(338), vec![0; 19]);
    assert_eq!(ifd.longs(279), vec![(w * h * bands * 4) as u32]);
    assert_eq!(ifd.longs(273)[0] as usize + w * h * bands * 4, tif.len());

    let idx = parse_cog(&tif).unwrap();
    assert_eq!(idx.full_res().samples_per_pixel, 20);
    for b in 0..bands {
        let dec = idx
            .block(0, (0, 0), BandIndex::new((b + 1) as u16).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&tif)
            .unwrap();
        for px in 0..(w * h) {
            let expected = (b as f32) * 100.0 + (px as f32) + 0.5;
            assert_eq!(dec.sample(px).unwrap().value, SampleValue::F32(expected));
        }
    }

    let tif_mask =
        super::encode_geotiff_f32(w as u32, h as u32, &raw, [0.0, 0.0, 3.0, 2.0], 4326, true);
    let index = parse_cog(&tif_mask).unwrap();
    let ifd_m = index.full_res();
    assert_eq!(ifd_m.samples_per_pixel, 20);
    assert_eq!(ifd_m.sample_type, SampleType::Float32);
    assert_eq!(ifd_m.extra_samples, vec![0; 19]);
    assert!(ifd_m.mask_ifd.is_some());

    // 2. try_write_geotiff_typed_f32_chw_affine_with_options with 20 bands
    let typed = super::try_write_geotiff_typed_f32_chw_affine_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        super::GeoTiffGridSpec {
            width: w as u32,
            height: h as u32,
            bbox: [0.0, 0.0, 3.0, 2.0],
            epsg: 4326,
            return_mask: false,
            options: super::GeoTiffWriteOptions::default(),
        },
        [1.0, 0.0, 0.0, 0.0, -1.0, 2.0],
    )
    .unwrap();
    let typed_idx = parse_cog(&typed).unwrap();
    assert_eq!(typed_idx.full_res().samples_per_pixel, 20);
    let band20 = typed_idx
        .block(0, (0, 0), BandIndex::new(20).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&typed)
        .unwrap();
    assert_eq!(band20.sample(5).unwrap().value, SampleValue::F32(1905.5));

    // 3. encode_geotiff_from_npy_with_options with > 64 bands (70-band Uint16 planar)
    let npy_bands = 70usize;
    let mut u16_body = Vec::with_capacity(npy_bands * 2 * 2 * 2);
    for b in 0..npy_bands {
        for px in 0..4usize {
            let v = (b as u16) * 10 + (px as u16) + 1;
            u16_body.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut u16_npy = test_encode_npy_header("<u2", &[npy_bands, 2, 2]);
    u16_npy.extend_from_slice(&u16_body);
    let u16_tif = super::encode_geotiff_from_npy_with_options(
        &u16_npy,
        [0.0, 0.0, 2.0, 2.0],
        4326,
        false,
        super::GeoTiffWriteOptions::default(),
    )
    .expect("70-band u16 NPY must encode");
    let u16_ifd = read_ifd(&u16_tif);
    assert_eq!(u16_ifd.shorts(277), vec![70]);
    assert_eq!(u16_ifd.shorts(258), vec![16; 70]);
    assert_eq!(u16_ifd.shorts(339), vec![1; 70]);
    assert_eq!(u16_ifd.shorts(338), vec![0; 69]);
    assert_eq!(u16_ifd.longs(273).len(), 70);
    assert_eq!(u16_ifd.longs(279), vec![8; 70]);
    let u16_idx = parse_cog(&u16_tif).unwrap();
    let band70 = u16_idx
        .block(0, (0, 0), BandIndex::new(70).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&u16_tif)
        .unwrap();
    assert_eq!(band70.sample(3).unwrap().value, SampleValue::U16(694));
}

#[test]
fn checked_geotiff_writer_rejects_invalid_dimensions_and_extra_samples_2835() {
    // Zero-dimension NPY must return None rather than clamping 0 -> 1.
    let zero_npy = test_encode_npy_header("<f4", &[1, 0, 5000]);
    assert!(
        super::encode_geotiff_from_f32_npy(&zero_npy, [0.0, 0.0, 1.0, 1.0], 4326, false).is_none()
    );

    // Zero width/height/bands and mismatched ExtraSamples return explicit errors.
    let bad_zero_width = GeoTiffSpec {
        width: 0,
        ..planar(GeoTiffSample::U8, 1, GeoTiffPhotometric::MinIsBlack, &[])
    };
    assert!(matches!(
        super::try_write_geotiff(&bad_zero_width, |_| {}),
        Err(cogzilla_codec::CodecError::Unsupported(_))
    ));

    let bad_extra = planar(GeoTiffSample::F32, 3, GeoTiffPhotometric::MinIsBlack, &[0]);
    assert!(matches!(
        super::try_write_geotiff(&bad_extra, |_| {}),
        Err(cogzilla_codec::CodecError::Unsupported(_))
    ));
}

#[test]
#[cfg(feature = "deflate")]
fn staged_rewrite_preserves_point_and_band_metadata() {
    let xml = r#"<GDALMetadata><Item name="SCALE" sample="0" role="scale">2.0</Item><Item name="OFFSET" sample="0" role="offset">10.0</Item><Item name="DESCRIPTION" sample="0" role="description">elevation</Item></GDALMetadata>"#;
    let keys = [
        1u16, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 2, 3072, 0, 1, 32614,
    ];
    let source = crate::fixture::RawTiffBuilder::new(1, 1)
        .scale_tiepoint([2., 4., 0.], vec![0., 0., 0., 500001., 3999998., 0.])
        .extra_tag(
            TAG_GEO_KEY_DIRECTORY,
            TYPE_SHORT,
            16,
            keys.into_iter().flat_map(u16::to_le_bytes).collect(),
        )
        .gdal_metadata(xml);
    let staged = source.clone().pixels_u8(&[7]).build();
    let float = source
        .bps(32)
        .sample_format(3)
        .pixels_bytes(7f32.to_le_bytes().to_vec())
        .build();
    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        ..Default::default()
    };
    let compressed = try_reencode_staged_geotiff_if_needed(staged.into(), options).unwrap();
    assert_eq!(
        parse_cog(&compressed).unwrap().full_res().compression,
        Compression::Deflate
    );
    let retyped = retype_f32_geotiff(&float, SampleType::Uint8, false).unwrap();
    for file in [&compressed, &retyped] {
        let idx = parse_cog(file).unwrap();
        assert_eq!(idx.epsg(), Some(32614));
        assert_eq!(idx.geo_keys.raster_type, Some(2));
        let t = idx.full_res().pixel_to_crs;
        assert_eq!((t.c, t.f), (500000., 4000000.));
        let ifd = idx.full_res();
        let (off, len) = ifd.tile_byte_range(0, 0, 0).unwrap();
        let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
            &file[off as usize..off as usize + len as usize],
            &ifd.layout,
            None,
            1,
        )
        .unwrap();
        assert_eq!(decoded.bands[0].data.get_f64(0), 7.);
    }
    let idx = parse_cog(&compressed).unwrap();
    assert_eq!(idx.scales_f64, [2.]);
    assert_eq!(idx.offsets_f64, [10.]);
    assert_eq!(idx.band_descriptions, ["elevation"]);
    assert_eq!(
        read_ifd(&compressed).payload(TAG_GDAL_METADATA, TYPE_ASCII),
        format!("{xml}\0").as_bytes()
    );
    let idx = parse_cog(&retyped).unwrap();
    assert_eq!(idx.scales_f64, [1.]);
    assert_eq!(idx.offsets_f64, [0.]);
    assert!(!read_ifd(&retyped).has(TAG_GDAL_METADATA));
}

#[test]
fn staging_keeps_exact_colormap_and_photometric() {
    let colors: Vec<u16> = (0..768).map(|v| v * 79).collect();
    for photo in [1, 3] {
        let staged = crate::fixture::RawTiffBuilder::new(1, 1)
            .geo_projected(32614, 500000., 4000000., 1.)
            .colormap(colors.clone())
            .photometric(photo)
            .pixels_u8(&[7])
            .build();
        let file = try_reencode_staged_geotiff_if_needed(
            staged.into(),
            GeoTiffWriteOptions {
                tile_size: Some(16),
                ..Default::default()
            },
        )
        .unwrap();
        let ifd = read_ifd(&file);
        assert_eq!(ifd.shorts(TAG_PHOTOMETRIC), [photo]);
        assert_eq!(ifd.shorts(TAG_COLOR_MAP), colors);
        assert_eq!(parse_cog(&file).unwrap().full_res().photometric, photo);
    }
}
