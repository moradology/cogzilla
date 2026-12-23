use super::*;
use crate::{
    BlockLayout, ByteOrder, CodecError, Compression, PlanarConfig, Predictor, decode_jpeg_image,
    decode_tile,
};
use cogzilla_raster::SampleType;

const SIZES: [(usize, usize); 10] = [
    (1, 1),
    (1, 3),
    (1, 9),
    (9, 1),
    (8, 24),
    (16, 16),
    (17, 19),
    (32, 32),
    (33, 7),
    (53, 37),
];

/// Every partition of the components into scans, in various orders.
const LAYOUTS: [&[&[usize]]; 12] = [
    &[&[0, 1, 2]],
    &[&[0, 2, 1]],
    &[&[2, 1, 0]],
    &[&[1, 2, 0]],
    &[&[0], &[1], &[2]],
    &[&[2], &[0], &[1]],
    &[&[0, 1], &[2]],
    &[&[2, 0], &[1]],
    &[&[1, 2], &[0]],
    &[&[2, 1], &[0]],
    &[&[0], &[1, 2]],
    &[&[1], &[0, 2]],
];

/// Coefficient-level JPEG writer, so every layout carries identical samples.
struct Spec<'a> {
    width: usize,
    height: usize,
    ids: [u8; 3],
    scans: &'a [&'a [usize]],
    /// DRI value written before each scan. `None` keeps the previous one.
    restarts: &'a [Option<u16>],
    /// Redefine Huffman table 0 between scans, along with APPn, COM and fill.
    retable: bool,
}

impl<'a> Spec<'a> {
    fn new((width, height): (usize, usize), scans: &'a [&'a [usize]]) -> Self {
        Self {
            width,
            height,
            ids: [1, 2, 3],
            scans,
            restarts: &[],
            retable: false,
        }
    }
}

fn coefficients(component: usize, x: usize, y: usize) -> [i32; 64] {
    let mut seed = (component * 7919 + x * 104_729 + y * 1_299_709 + 1) as u32;
    let mut next = |n: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 16) % n) as i32
    };
    let mut out = [0; 64];
    out[0] = next(401) - 200;
    // Sparse terms give zero runs past 16, and some blocks end at index 63.
    for _ in 0..next(6) {
        out[next(63) as usize + 1] = next(61) - 30;
    }
    if next(3) == 0 {
        out[63] = 5;
    }
    out
}

#[derive(Default)]
struct Writer {
    out: Vec<u8>,
    word: u32,
    left: u32,
}

impl Writer {
    fn put(&mut self, value: u32, n: u32) {
        self.word = self.word << n | value;
        self.left += n;
        while self.left >= 8 {
            self.left -= 8;
            let byte = (self.word >> self.left) as u8;
            self.out.push(byte);
            if byte == 0xff {
                self.out.push(0);
            }
            self.word &= (1 << self.left) - 1;
        }
    }

    fn pad(&mut self) {
        let n = (8 - self.left) % 8;
        self.put((1 << n) - 1, n);
    }

    fn symbol(&mut self, symbols: &[u8], bits: u32, run: usize, value: i32) {
        let size = 32 - value.unsigned_abs().leading_zeros();
        let symbol = (run << 4) as u8 | size as u8;
        let code = symbols.iter().position(|&s| s == symbol).unwrap();
        self.put(code as u32, bits);
        let amplitude = if value < 0 {
            value + (1 << size) - 1
        } else {
            value
        };
        self.put(amplitude as u32, size);
    }
}

fn segment(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.extend([0xff, marker]);
    out.extend((body.len() as u16 + 2).to_be_bytes());
    out.extend(body);
}

fn encode(spec: &Spec<'_>) -> Vec<u8> {
    let mut w = Writer::default();
    w.out.extend([0xff, 0xd8]);
    for id in 0..3 {
        // Distinct per component and frequency.
        let table: Vec<u8> = (0..64).map(|k| 2 + id + k / 16).collect();
        segment(&mut w.out, 0xdb, &[&[id], &table[..]].concat());
    }
    let [a, b, c] = spec.ids;
    let [h1, h0] = (spec.height as u16).to_be_bytes();
    let [w1, w0] = (spec.width as u16).to_be_bytes();
    segment(
        &mut w.out,
        0xc0,
        &[8, h1, h0, w1, w0, 3, a, 0x22, 0, b, 0x11, 1, c, 0x11, 2],
    );
    let mut dc: Vec<u8> = (0..12).collect();
    let mut ac = vec![0, 0xf0];
    ac.extend((0..16).flat_map(|run| (1..=10).map(move |size| run << 4 | size)));
    let mut restart = 0;
    for (i, scan) in spec.scans.iter().enumerate() {
        if let Some(&Some(n)) = spec.restarts.get(i) {
            segment(&mut w.out, 0xdd, &n.to_be_bytes());
            restart = usize::from(n);
        }
        if i == 0 || spec.retable {
            dc.rotate_left(i);
            ac.rotate_left(i * 5);
            // 12 four-bit DC codes and 162 eight-bit AC codes.
            let mut counts = [0; 16];
            counts[3] = 12;
            segment(&mut w.out, 0xc4, &[&[0], &counts[..], &dc].concat());
            counts[3] = 0;
            counts[7] = 162;
            segment(&mut w.out, 0xc4, &[&[0x10], &counts[..], &ac].concat());
        }
        if spec.retable {
            segment(&mut w.out, 0xe5, &[0xff, 0xd9]);
            segment(&mut w.out, 0xfe, b"scan");
            w.out.extend([0xff; 3]);
        }
        let mut header = vec![scan.len() as u8];
        for &c in *scan {
            header.extend([spec.ids[c], 0]);
        }
        header.extend([0, 63, 0]);
        segment(&mut w.out, 0xda, &header);

        // One data unit per MCU over the component's own blocks when alone,
        // otherwise the frame's MCU grid (T.81 A.2.2 and A.2.3).
        let (cols, rows) = match **scan {
            [0] => (spec.width.div_ceil(8), spec.height.div_ceil(8)),
            _ => (spec.width.div_ceil(16), spec.height.div_ceil(16)),
        };
        let mut predictors = [0; 3];
        for mcu in 0..cols * rows {
            if restart != 0 && mcu != 0 && mcu % restart == 0 {
                w.pad();
                w.out.extend([0xff, 0xd0 + ((mcu / restart - 1) % 8) as u8]);
                predictors = [0; 3];
            }
            for &c in *scan {
                let side = if c == 0 && scan.len() > 1 { 2 } else { 1 };
                for k in 0..side * side {
                    let x = mcu % cols * side + k % side;
                    let y = mcu / cols * side + k / side;
                    let block = coefficients(c, x, y);
                    w.symbol(&dc, 4, 0, block[0] - predictors[c]);
                    predictors[c] = block[0];
                    let mut run = 0;
                    for &value in &block[1..] {
                        if value == 0 {
                            run += 1;
                            continue;
                        }
                        while run > 15 {
                            w.symbol(&ac, 8, 15, 0);
                            run -= 16;
                        }
                        w.symbol(&ac, 8, run, value);
                        run = 0;
                    }
                    if run > 0 {
                        w.symbol(&ac, 8, 0, 0);
                    }
                }
            }
        }
        w.pad();
    }
    w.out.extend([0xff, 0xd9]);
    w.out
}

fn rgb(src: &[u8], (width, height): (usize, usize)) -> Option<Vec<u8>> {
    let mut dst = vec![0xaa; width * height * 3];
    decode(src, width, height, &mut dst, width)?;
    Some(dst)
}

/// The TIFF path. A tile larger than the JPEG is zero padded.
fn tile(src: &[u8], width: usize, height: usize) -> Vec<u8> {
    try_tile(src, width, height).unwrap()
}

fn try_tile(src: &[u8], width: usize, height: usize) -> Result<Vec<u8>, CodecError> {
    let layout = BlockLayout {
        tile_width: width as u32,
        tile_height: height as u32,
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
        jpeg_tables: None,
    };
    let tile = decode_tile(src, &layout, None)?;
    Ok((0..width * height * 3)
        .map(|i| tile.bands[i % 3].data.get_f32(i / 3) as u8)
        .collect())
}

#[test]
fn scan_layouts_match_single_scan() {
    let restarts: [&[Option<u16>]; 4] = [
        &[],
        &[Some(1)],
        // Changed and disabled between scans.
        &[Some(2), Some(3), Some(0)],
        &[None, Some(1)],
    ];
    for size in SIZES {
        let expected = rgb(&encode(&Spec::new(size, LAYOUTS[0])), size).unwrap();
        for scans in LAYOUTS {
            for restarts in restarts {
                for retable in [false, true] {
                    let src = encode(&Spec {
                        restarts,
                        retable,
                        ..Spec::new(size, scans)
                    });
                    let context = format!("{size:?} {scans:?} {restarts:?} {retable}");
                    assert!(tile(&src, size.0, size.1) == expected, "tile {context}");
                    assert!(
                        rgb(&src, size).as_ref() == Some(&expected),
                        "direct {context}"
                    );
                    assert!(
                        decode_jpeg_image(&src).unwrap().pixels == expected,
                        "image {context}"
                    );
                }
            }
        }
    }
}

#[test]
fn component_ids_are_arbitrary() {
    for size in [(1, 3), (17, 19)] {
        let expected = rgb(&encode(&Spec::new(size, LAYOUTS[0])), size).unwrap();
        for ids in [
            [0, 1, 2],
            [10, 20, 30],
            [82, 71, 66],
            [3, 1, 2],
            [255, 0, 7],
        ] {
            for scans in LAYOUTS {
                let src = encode(&Spec {
                    ids,
                    ..Spec::new(size, scans)
                });
                assert!(
                    tile(&src, size.0, size.1) == expected,
                    "tile {size:?} {ids:?} {scans:?}"
                );
                assert!(
                    rgb(&src, size).as_ref() == Some(&expected),
                    "direct {size:?} {ids:?} {scans:?}"
                );
            }
        }
    }
}

#[test]
fn quantization_table_is_latched_per_scan() {
    // All components name slot 0, which is redefined ahead of each scan.
    let size = (17, 19);
    let mut src = encode(&Spec::new(size, LAYOUTS[4]));
    let expected = rgb(&src, size).unwrap();
    let sof = find(&src, 0xc0)[0];
    src[sof + 15] = 0;
    src[sof + 18] = 0;
    for (scan, id) in [(2, 2), (1, 1)] {
        let mut table = src[2 + 69 * id..][..69].to_vec();
        table[4] = 0;
        let at = find(&src, 0xda)[scan];
        src.splice(at..at, table);
    }
    // Tables 1 and 2 at the front are now unused.
    src.drain(2 + 69..2 + 69 * 3);
    assert!(rgb(&src, size).unwrap() == expected);
}

#[test]
fn padded_and_cropped_destinations() {
    let (w, h) = (17, 19);
    for scans in LAYOUTS {
        let src = encode(&Spec::new((w, h), scans));
        let full = rgb(&src, (w, h)).unwrap();
        for stride in [1, 7, 8, 16, 17, 18, 40] {
            for rows in [0, 1, 8, 15, 19, 20, 33] {
                for extra in [0, 1] {
                    let mut dst = vec![0xaa; stride * rows * 3 + extra];
                    decode(&src, w, h, &mut dst, stride).unwrap();
                    for (i, &v) in dst[..stride * rows * 3].iter().enumerate() {
                        let (x, y) = (i / 3 % stride, i / 3 / stride);
                        let expected = if x < w && y < h {
                            full[(y * w + x) * 3 + i % 3]
                        } else {
                            0
                        };
                        assert_eq!(v, expected, "{scans:?} {stride}x{rows} at {x},{y}");
                    }
                }
            }
        }
        assert!(decode(&src, w, h, &mut [0; 3], 0).is_none());

        let padded = tile(&src, 24, 20);
        for (y, row) in padded.chunks(24 * 3).enumerate() {
            let expected = full.chunks(w * 3).nth(y).unwrap_or(&[0; 17 * 3]);
            assert_eq!(&row[..w * 3], expected);
            assert_eq!(row[w * 3..], [0; 7 * 3]);
        }
    }
}

/// Offsets of a marker. The writer's tables never contain 0xff.
fn find(src: &[u8], marker: u8) -> Vec<usize> {
    src.windows(2)
        .enumerate()
        .filter_map(|(i, w)| (w == [0xff, marker]).then_some(i))
        .collect()
}

#[test]
fn component_sets_must_be_complete_and_unique() {
    let size = (17, 19);
    let bad: [&[&[usize]]; 10] = [
        &[],
        &[&[0]],
        &[&[0], &[1]],
        &[&[1, 2]],
        &[&[0], &[1], &[1]],
        &[&[0], &[1], &[2], &[2]],
        &[&[0, 1], &[1, 2]],
        &[&[0, 1, 2], &[0, 1, 2]],
        &[&[0, 1, 1]],
        &[&[1, 1], &[0], &[2]],
    ];
    for scans in bad {
        assert!(rgb(&encode(&Spec::new(size, scans)), size).is_none());
    }
    for ids in [[1, 1, 2], [1, 2, 1], [2, 1, 1], [0, 0, 0]] {
        for scans in LAYOUTS {
            let src = encode(&Spec {
                ids,
                ..Spec::new(size, scans)
            });
            assert!(rgb(&src, size).is_none(), "{ids:?} {scans:?}");
        }
    }
}

#[test]
fn malformed_scans_are_rejected() {
    let size = (17, 19);
    for scans in LAYOUTS {
        let src = encode(&Spec {
            restarts: &[Some(1)],
            ..Spec::new(size, scans)
        });
        assert!(rgb(&src, size).is_some());
        let patched = |at: usize, value: u8| {
            let mut src = src.clone();
            src[at] = value;
            rgb(&src, size)
        };
        let inserted = |at: usize, bytes: &[u8]| {
            let mut src = src.clone();
            src.splice(at..at, bytes.iter().copied());
            rgb(&src, size)
        };
        for (scan, at) in scans.iter().zip(find(&src, 0xda)) {
            let end = at + 5 + scan.len() * 2;
            assert!(patched(at + 4, 0).is_none(), "component count");
            assert!(patched(at + 5, 99).is_none(), "unknown component");
            assert!(patched(at + 6, 0x01).is_none(), "missing AC table");
            assert!(patched(at + 6, 0x10).is_none(), "missing DC table");
            assert!(patched(end, 1).is_none(), "Ss");
            assert!(patched(end + 1, 62).is_none(), "Se");
            assert!(patched(end + 2, 0x10).is_none(), "Ah");
            assert!(patched(end + 2, 0x01).is_none(), "Al");
        }
        // Surplus entropy bytes ahead of the next marker or EOI.
        for at in find(&src, 0xda)[1..].iter().chain(&find(&src, 0xd9)) {
            for bytes in [&[0][..], &[0; 9], &[0xff, 0]] {
                assert!(inserted(*at, bytes).is_none());
            }
            assert!(inserted(*at, &[0xff; 5]).is_some(), "fill bytes");
            assert!(inserted(*at, &[0xff, 0xd0]).is_none(), "stray RST");
        }
        for at in find(&src, 0xd0) {
            assert!(patched(at + 1, 0xd1).is_none(), "RST index");
            assert!(inserted(at, &[0xff; 3]).is_some(), "fill before RST");
            assert!(inserted(at, &[0]).is_none(), "surplus before RST");
        }
        let sof = find(&src, 0xc0)[0];
        assert!(patched(sof + 1, 0xc2).is_none(), "progressive");
        assert!(patched(sof + 4, 12).is_none(), "precision");
        assert!(patched(sof + 11, 0x21).is_none(), "4:2:2");
        assert!(patched(sof + 14, 0x21).is_none(), "chroma sampling");
        let frame = src[sof..sof + 19].to_vec();
        assert!(inserted(sof, &frame).is_none(), "duplicate frame");
        // Bytes after EOI stay harmless: TIFF tiles may be padded.
        assert!(inserted(src.len(), &[0, 1, 2]).is_some());
    }
}

#[test]
fn truncated_and_corrupt_streams_do_not_panic() {
    let size = (9, 17);
    for scans in LAYOUTS {
        let src = encode(&Spec {
            restarts: &[Some(2)],
            retable: true,
            ..Spec::new(size, scans)
        });
        for n in 0..src.len() {
            assert!(rgb(&src[..n], size).is_none(), "{scans:?} cut at {n}");
        }
        for i in 0..src.len() {
            for value in [0, 0x7f, 0xff, src[i] ^ 1] {
                let mut src = src.clone();
                src[i] = value;
                let _ = rgb(&src, size);
            }
        }
    }
}

/// Streams that fail after luma may have been stored, by cause.
fn broken_after_frame(size: (usize, usize), scans: &[&[usize]]) -> Vec<(String, Vec<u8>)> {
    let src = encode(&Spec::new(size, scans));
    let sof = find(&src, 0xc0)[0];
    let mut out = Vec::new();
    // Mid-scan, between scans, and just short of EOI.
    for n in (sof + 19..src.len() - 2).step_by(97).chain([src.len() - 2]) {
        out.push((format!("{scans:?} cut at {n}"), src[..n].to_vec()));
        let mut ended = src[..n].to_vec();
        ended.extend([0xff, 0xd9]);
        out.push((format!("{scans:?} EOI at {n}"), ended));
        // zune-jpeg stops at a surplus SOS and leaves the rest unwritten.
        let mut restarted = src[..n].to_vec();
        restarted.extend(&src[find(&src, 0xda)[0]..]);
        out.push((format!("{scans:?} SOS at {n}"), restarted));
    }
    // Every later scan names a missing Huffman table.
    for &sos in &find(&src, 0xda)[1..] {
        let mut bad = src.clone();
        bad[sos + 6] = 0x33;
        out.push((format!("{scans:?} tables at {sos}"), bad));
    }
    out.retain(|(_, bad)| *bad != src);
    out
}

#[test]
fn failure_leaves_no_partial_samples() {
    let size = (40, 35);
    for scans in LAYOUTS {
        for (context, src) in broken_after_frame(size, scans) {
            for stride in [33, 40, 48] {
                let mut dst = vec![0xaa; stride * size.1 * 3 + 1];
                assert!(decode(&src, size.0, size.1, &mut dst, stride).is_none());
                assert!(dst.iter().all(|&v| v == 0), "{context} stride {stride}");
            }
        }
    }
    // Streams rejected before the frame is accepted cost no clearing.
    let mut src = encode(&Spec::new(size, LAYOUTS[0]));
    let sof = find(&src, 0xc0)[0];
    src[sof + 1] = 0xc2;
    let mut dst = vec![0xaa; size.0 * size.1 * 3];
    assert!(decode(&src, size.0, size.1, &mut dst, size.0).is_none());
    assert!(dst.iter().all(|&v| v == 0xaa));
}

#[test]
fn fallback_matches_fresh_zune_decode() {
    use zune_jpeg::zune_core::{
        bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions,
    };
    let size = (40, 35);
    let mut incomplete = 0;
    for scans in LAYOUTS {
        for (context, src) in broken_after_frame(size, scans) {
            let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
            let mut zune =
                zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(&src[..]), options);
            let mut fresh = vec![0; size.0 * size.1 * 3];
            let ok = zune.decode_into(&mut fresh).is_ok();
            if ok && fresh.ends_with(&[0; 120]) {
                incomplete += 1;
            }
            let expected = ok.then_some(fresh);
            assert!(
                try_tile(&src, size.0, size.1).ok() == expected,
                "tile {context}"
            );
            assert!(
                decode_jpeg_image(&src).ok().map(|image| image.pixels) == expected,
                "image {context}"
            );
        }
    }
    // Some fallbacks must succeed without writing the last row.
    assert!(incomplete > 0);
}

#[test]
fn frame_dimensions_must_match() {
    let src = include_bytes!("../../tests/data/2995/53x37.jpg");
    assert!(rgb(src, (53, 37)).is_some());
    assert!(rgb(src, (52, 37)).is_none());
    assert!(rgb(src, (53, 38)).is_none());
}

#[test]
fn ac_run_at_last_coefficient() {
    // DC zero (0), three ZRLs (00 each), then 01/+1 and 10/+1.
    // After the ZRLs k=49. A run of 12 leaves k=62 for 0x11,
    // which writes index 63. A run of 13 pushes that write to 64.
    for (first, valid) in [(0xc1, true), (0xd1, false)] {
        let symbols = [0xf0, first, 0x11];
        let mut component = Component {
            quant: &[1; 64],
            dc: Rc::new(Huffman::new(&[1], &[0]).unwrap()),
            ac: Rc::new(Huffman::new(&[0, 3], &symbols).unwrap()),
            predictor: 0,
        };
        let mut bits = Bits {
            data: &[0, 0xe8],
            word: 0,
            left: 0,
        };
        assert_eq!(component.block(&mut bits).is_some(), valid);
    }
}
