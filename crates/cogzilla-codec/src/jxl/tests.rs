use super::*;
use crate::{
    ByteOrder, Compression, PlanarConfig, Predictor, decode_tile, decode_tile_rows_exact_unmasked,
};

struct BitWriter {
    bytes: Vec<u8>,
    cur: u64,
    bits: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, n: usize, val: u64) {
        let masked = if n == 64 {
            val
        } else {
            val & ((1u64 << n) - 1)
        };
        self.cur |= masked << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.bytes.push((self.cur & 0xFF) as u8);
            self.cur >>= 8;
            self.bits -= 8;
        }
    }

    fn write_bool(&mut self, b: bool) {
        self.write_bits(1, u64::from(b));
    }

    fn write_u32_dist(
        &mut self,
        val: u32,
        c0: Option<u32>,
        c1: Option<u32>,
        base2: Option<(u32, usize)>,
        base3: (u32, usize),
    ) {
        if c0 == Some(val) {
            self.write_bits(2, 0);
        } else if c1 == Some(val) {
            self.write_bits(2, 1);
        } else if let Some((off, n)) = base2
            && val >= off
            && ((val - off) as u64) < (1u64 << n)
        {
            self.write_bits(2, 2);
            self.write_bits(n, u64::from(val - off));
        } else {
            self.write_bits(2, 3);
            self.write_bits(base3.1, u64::from(val - base3.0));
        }
    }

    fn write_enum(&mut self, val: u32) {
        self.write_u32_dist(val, Some(0), Some(1), Some((2, 4)), (18, 6));
    }

    fn zero_pad_to_byte(&mut self) {
        if self.bits > 0 {
            self.bytes.push((self.cur & 0xFF) as u8);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.zero_pad_to_byte();
        self.bytes
    }
}

fn write_simple_single_symbol_decoder(bw: &mut BitWriter, num_dist: usize) {
    bw.write_bool(false); // lz77 disabled
    if num_dist > 1 {
        bw.write_bool(true); // simple cluster
        bw.write_bits(2, 0); // nbits = 0
    }
    bw.write_bool(true); // use_prefix_code = true
    // IntegerConfig for log_alphabet_size=15: split_exponent=0 (4 bits); msb/lsb take 0 bits.
    bw.write_bits(4, 0);
    // count = 1 (`0`), histogram for alphabet_size=1 reads 0 bits.
    bw.write_bool(false);
}

fn write_flat64_prefix_decoder(bw: &mut BitWriter) {
    // Decoder::parse(num_dist = 1)
    bw.write_bool(false); // lz77 disabled
    // num_dist == 1 -> no clusters bits read
    bw.write_bool(true); // use_prefix_code = true
    // IntegerConfig(log_alphabet_size = 15): split_exponent = 0 (4 bits); msb/lsb take 0 bits.
    bw.write_bits(4, 0);
    // count = 64: bool(true), n = 5 (4 bits), rem = 31 (5 bits) -> 1 + 32 + 31 = 64
    bw.write_bool(true);
    bw.write_bits(4, 5);
    bw.write_bits(5, 31);
    // Prefix histogram parse_complex for 64 symbols, all length 6:
    // hskip = 0 (`00` -> order starts at [1,2,3,4,0,5,17, 6, 16,7,8,9,10,11,12,13,14,15])
    bw.write_bits(2, 0);
    // 7 zeros for [1,2,3,4,0,5,17]
    for _ in 0..7 {
        bw.write_bits(2, 0);
    }
    // symbol 6 gets code_length = 1: `base=8` (`11`), then `1` (`read_bool`), then `0` (`read_bool`) -> 1
    bw.write_bits(2, 3);
    bw.write_bool(true);
    bw.write_bool(false);
    // remaining 10 symbols in CODE_LENGTH_ORDER get 0 (`00`) -> nonzero_count == 1 -> single_symbol(6)!
    for _ in 0..10 {
        bw.write_bits(2, 0);
    }
    // all 64 code lengths decode symbol 6 with 0 bits each -> flat 6-bit codes for 0..=63!
}

fn write_modular_uint(bw: &mut BitWriter, u: u32) {
    // Canonical 6-bit flat code: token k is written MSB-first (`(k as u8).reverse_bits() >> 2` LSB-first).
    if u == 0 {
        bw.write_bits(6, 0);
    } else {
        let n = 31 - u.leading_zeros(); // 0..=31
        let token = (n + 1) as u8; // 1..=32
        let rev = token.reverse_bits() >> 2;
        bw.write_bits(6, u64::from(rev));
        if n > 0 {
            bw.write_bits(n as usize, u64::from(u & ((1u32 << n) - 1)));
        }
    }
}

#[derive(Clone, Copy)]
enum JxlTestBitDepth {
    Uint(u32),
    Float16(u64),
    Float32,
}

#[derive(Clone, Copy)]
enum JxlExtraKind {
    Alpha,
    Optional,
}

fn write_bit_depth(bw: &mut BitWriter, bd: JxlTestBitDepth) {
    match bd {
        JxlTestBitDepth::Uint(bits) => {
            bw.write_bool(false);
            bw.write_u32_dist(bits, Some(8), Some(10), Some((12, 0)), (1, 6));
        }
        JxlTestBitDepth::Float16(exp_bits) => {
            bw.write_bool(true);
            bw.write_bits(2, 1); // 16 bits
            bw.write_bits(4, exp_bits - 1);
        }
        JxlTestBitDepth::Float32 => {
            bw.write_bool(true);
            bw.write_bits(2, 0); // 32 bits
            bw.write_bits(4, 7); // exp_bits - 1 = 7 -> 8
        }
    }
}

/// Build a valid uncompressed lossless JXL Modular codestream (all_default=false, xyb=false).
fn encode_modular_jxl(
    width: u32,
    height: u32,
    color_channels: usize, // 1 or 3
    bd: JxlTestBitDepth,
    extras: &[JxlExtraKind],
    channel_planes: &[&[i32]],
) -> Vec<u8> {
    assert_eq!(channel_planes.len(), color_channels + extras.len());
    assert!(width <= 256 && height <= 256);

    let mut hdr = BitWriter::new();
    hdr.write_bits(16, 0x0AFF);
    hdr.write_bool(false); // div8 = false
    hdr.write_bits(2, 0);
    hdr.write_bits(9, u64::from(height - 1));
    hdr.write_bits(3, 0); // ratio = 0
    hdr.write_bits(2, 0);
    hdr.write_bits(9, u64::from(width - 1));

    // ImageMetadata
    hdr.write_bool(false); // all_default = false
    hdr.write_bool(false); // extra_fields = false
    write_bit_depth(&mut hdr, bd);
    hdr.write_bool(false); // modular_16bit_buffers = false (use i32 always)
    hdr.write_u32_dist(extras.len() as u32, Some(0), Some(1), Some((2, 4)), (1, 12));
    for &kind in extras {
        hdr.write_bool(false); // default_alpha_channel = false
        match kind {
            JxlExtraKind::Alpha => hdr.write_enum(0),
            JxlExtraKind::Optional => hdr.write_enum(16),
        }
        write_bit_depth(&mut hdr, bd);
        hdr.write_u32_dist(0, Some(0), Some(3), Some((4, 0)), (1, 3)); // dim_shift = 0
        hdr.write_bits(2, 0); // empty name
        if matches!(kind, JxlExtraKind::Alpha) {
            hdr.write_bool(false); // alpha_associated = false
        }
    }
    hdr.write_bool(false); // xyb_encoded = false
    // ColourEncoding
    if color_channels == 3 {
        hdr.write_bool(true); // all_default sRGB
    } else {
        hdr.write_bool(false); // all_default = false
        hdr.write_bool(false); // want_icc = false
        hdr.write_enum(1); // ColourSpace::Grey
        hdr.write_enum(1); // WhitePoint::D65
        hdr.write_bool(false); // tf not gamma
        hdr.write_enum(13); // TransferFunction::Srgb
        hdr.write_enum(1); // RenderingIntent::Relative
    }
    hdr.write_bits(2, 0); // Extensions = 0
    hdr.write_bool(true); // default_m = true
    hdr.zero_pad_to_byte();

    // FrameHeader
    hdr.write_bool(false); // all_default = false
    hdr.write_enum(0); // FrameType::RegularFrame
    hdr.write_bits(1, 1); // Encoding::Modular (Bool true)
    hdr.write_bits(2, 0); // flags = 0
    hdr.write_bool(false); // do_ycbcr = false
    hdr.write_bits(2, 0); // upsampling = 1
    for _ in extras {
        hdr.write_bits(2, 0); // ec_upsampling = 1
    }
    hdr.write_bits(2, 1); // group_size_shift = 1 (256x256)
    hdr.write_bits(2, 0); // num_passes = 1
    hdr.write_bool(false); // have_crop = false
    // blending_info (mode = 0)
    hdr.write_bits(2, 0);
    for _ in extras {
        hdr.write_bits(2, 0);
    }
    hdr.write_bool(true); // is_last = true
    hdr.write_bits(2, 0); // empty name
    hdr.write_bool(false); // restoration_filter all_default = false
    hdr.write_bool(false); // gab = Disabled
    hdr.write_bits(2, 0); // epf iters = 0 (Disabled)
    hdr.write_bits(2, 0); // restoration_filter extensions = 0
    hdr.write_bits(2, 0); // frame extensions = 0

    // Build frame body (LfGlobal + gmodular for 1 group)
    let mut body = BitWriter::new();
    body.write_bool(true); // LfChannelDequantization all_default = true
    body.write_bool(false); // GlobalModular has_ma_config = false
    body.write_bool(false); // ModularHeader use_global_tree = false
    body.write_bool(true); // WpHeader all_default = true
    body.write_bits(2, 0); // nb_transforms = 0

    // MaConfig: single leaf (predictor = Zero, offset = 0, mul = 1)
    write_simple_single_symbol_decoder(&mut body, 6);
    write_flat64_prefix_decoder(&mut body);

    for plane in channel_planes {
        assert_eq!(plane.len(), (width * height) as usize);
        for &s in *plane {
            let u = if s >= 0 {
                (s as u32) << 1
            } else {
                ((!s as u32) << 1) | 1
            };
            write_modular_uint(&mut body, u);
        }
    }
    let body_bytes = body.finish();

    // TOC
    hdr.write_bool(false); // permutated_toc = false
    hdr.zero_pad_to_byte();
    let sz = body_bytes.len() as u32;
    if sz < 1024 {
        hdr.write_bits(2, 0);
        hdr.write_bits(10, u64::from(sz));
    } else {
        hdr.write_bits(2, 1);
        hdr.write_bits(14, u64::from(sz - 1024));
    }
    let mut out = hdr.finish();
    out.extend_from_slice(&body_bytes);
    out
}

fn wrap_isobmff_jxl(codestream: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let push_box = |dst: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
        let total = (8 + payload.len()) as u32;
        dst.extend_from_slice(&total.to_be_bytes());
        dst.extend_from_slice(tag);
        dst.extend_from_slice(payload);
    };
    push_box(&mut out, b"JXL ", b"\r\n\x87\n");
    push_box(&mut out, b"ftyp", b"jxl \0\0\0\0jxl ");
    push_box(&mut out, b"jxlc", codestream);
    out
}

fn test_ifd(
    w: u32,
    h: u32,
    spp: u16,
    st: SampleType,
    planar: PlanarConfig,
    extra_samples: Vec<u16>,
) -> BlockLayout {
    BlockLayout {
        tile_width: w,
        tile_height: h,
        samples_per_pixel: spp,
        sample_type: st,
        compression: Compression::Jxl,
        predictor: Predictor::HorizontalInt, // intentionally non-None to prove JXL bypasses it
        planar_config: planar,
        byte_order: ByteOrder::Little,
        photometric: if spp >= 3 { 2 } else { 1 },
        extra_samples,
        jpeg_tables: None,
        is_stripped: false,
        ycbcr: None,
    }
}

#[test]
fn jxl_decodes_uint8_uint12_uint16_bit_exact() {
    // uint8 3-band RGB
    let r8 = [0, 17, 128, 255];
    let g8 = [10, 40, 200, 250];
    let b8 = [5, 99, 150, 200];
    let cs8 = encode_modular_jxl(2, 2, 3, JxlTestBitDepth::Uint(8), &[], &[&r8, &g8, &b8]);
    let ifd8 = test_ifd(2, 2, 3, SampleType::Uint8, PlanarConfig::Chunky, vec![]);
    let t8 = decode_tile(&cs8, &ifd8, None).unwrap();
    assert_eq!(t8.bands.len(), 3);
    match &t8.bands[0].data {
        BandData::U8 { data, .. } => assert_eq!(data.as_ref(), &[0, 17, 128, 255]),
        _ => panic!("expected BandData::U8"),
    }

    // uint12 (NBITS=12) grayscale: values must NOT be rescaled to 0..65535
    let p12 = [0, 123, 2048, 4095];
    let cs12 = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Uint(12), &[], &[&p12]);
    let ifd12 = test_ifd(2, 2, 1, SampleType::Uint12, PlanarConfig::Chunky, vec![]);
    let t12 = decode_tile(&cs12, &ifd12, Some(0.0)).unwrap();
    match &t12.bands[0].data {
        BandData::U16 { data, nodata } => {
            assert_eq!(data.as_ref(), &[0, 123, 2048, 4095]);
            assert_eq!(*nodata, Some(0));
        }
        _ => panic!("expected BandData::U16 for Uint12"),
    }

    // uint16 full 0..=65535 range inside ISOBMFF container
    let p16 = [0, 1, 32768, 65535];
    let cs16 = wrap_isobmff_jxl(&encode_modular_jxl(
        2,
        2,
        1,
        JxlTestBitDepth::Uint(16),
        &[],
        &[&p16],
    ));
    let ifd16 = test_ifd(2, 2, 1, SampleType::Uint16, PlanarConfig::Chunky, vec![]);
    let t16 = decode_tile(&cs16, &ifd16, None).unwrap();
    match &t16.bands[0].data {
        BandData::U16 { data, .. } => assert_eq!(data.as_ref(), &[0, 1, 32768, 65535]),
        _ => panic!("expected BandData::U16"),
    }
}

#[test]
fn jxl_decodes_float16_and_unbounded_float32_bit_exact() {
    // float16 including +0.0, -2.5, 42.0, subnormal 0x0001
    let f16_raw_bits = [0x0000i32, 0xC100, 0x5140, 0x0001]; // 0.0, -2.5, 42.0, 2^-24
    let cs16 = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Float16(5), &[], &[&f16_raw_bits]);
    let ifd16 = test_ifd(2, 2, 1, SampleType::Float16, PlanarConfig::Chunky, vec![]);
    let t16 = decode_tile(&cs16, &ifd16, None).unwrap();
    let s16 = t16.bands[0].data.as_f32_slice().unwrap();
    assert_eq!(s16[0].to_bits(), 0.0f32.to_bits());
    assert_eq!(s16[1], -2.5);
    assert_eq!(s16[2], 42.0);
    assert!((s16[3] - 5.9604645e-8).abs() < 1e-12);

    let cs = encode_modular_jxl(2, 1, 1, JxlTestBitDepth::Float16(8), &[], &[&[1, 0x8001]]);
    let layout = test_ifd(2, 1, 1, SampleType::Float32, PlanarConfig::Chunky, vec![]);
    let tile = decode_tile(&cs, &layout, Some(0.0)).unwrap();
    assert_eq!(tile.bands[0].data.get_f32(0).to_bits(), 0x0001_0000);
    assert_eq!(tile.bands[0].data.get_f32(1).to_bits(), 0x8001_0000);
    assert!(tile.bands[0].stats.no_nodata);

    // unbounded DEM float32: -500.25, 0.0, 8848.75, -9999.0 (nodata)
    let f32_vals = [-500.25f32, 0.0, 8848.75, -9999.0];
    let f32_bits: [i32; 4] = f32_vals.map(|v| v.to_bits() as i32);
    let cs32 = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Float32, &[], &[&f32_bits]);
    let ifd32 = test_ifd(2, 2, 1, SampleType::Float32, PlanarConfig::Chunky, vec![]);
    let t32 = decode_tile(&cs32, &ifd32, Some(-9999.0)).unwrap();
    let s32 = t32.bands[0].data.as_f32_slice().unwrap();
    assert_eq!(s32[0].to_bits(), (-500.25f32).to_bits());
    assert_eq!(s32[1].to_bits(), 0.0f32.to_bits());
    assert_eq!(s32[2].to_bits(), 8848.75f32.to_bits());
    assert!(s32[3].is_nan());
}

#[test]
fn jxl_handles_rgbn_vs_rgba_and_planar_and_error_classification() {
    let r = [10, 20, 30, 40];
    let g = [50, 60, 70, 80];
    let b = [90, 100, 110, 120];
    let extra = [255, 0, 128, 255];

    // 4-band RGBN (ExtraSamples = [] -> band 3 NOT treated as alpha, zero pixel masking)
    let cs_rgbn = encode_modular_jxl(
        2,
        2,
        3,
        JxlTestBitDepth::Uint(8),
        &[JxlExtraKind::Optional],
        &[&r, &g, &b, &extra],
    );
    let ifd_rgbn = test_ifd(2, 2, 4, SampleType::Uint8, PlanarConfig::Chunky, vec![]);
    let rgbn = decode_tile(&cs_rgbn, &ifd_rgbn, None).unwrap();
    assert_eq!(rgbn.bands.len(), 4);
    assert_eq!(rgbn.bands[0].data.get_f32(1), 20.0);
    assert_eq!(rgbn.bands[3].data.get_f32(1), 0.0);

    // 4-band RGBA (ExtraSamples = [2] -> alpha=0 pixel becomes NaN on return_mask=true, preserved on false)
    let cs_rgba = encode_modular_jxl(
        2,
        2,
        3,
        JxlTestBitDepth::Uint(8),
        &[JxlExtraKind::Alpha],
        &[&r, &g, &b, &extra],
    );
    let ifd_rgba = test_ifd(2, 2, 4, SampleType::Uint8, PlanarConfig::Chunky, vec![2]);
    let rgba_masked = decode_tile(&cs_rgba, &ifd_rgba, None).unwrap();
    assert!(rgba_masked.bands[0].data.get_f32(1).is_nan());
    assert_eq!(rgba_masked.bands[0].data.get_f32(0), 10.0);
    let rgba_unmasked = decode_tile_rows_exact_unmasked(&cs_rgba, &ifd_rgba, None, 2).unwrap();
    assert_eq!(rgba_unmasked.bands[0].data.get_f32(1), 20.0);

    // Truncated/corrupt JXL -> CodecError::Jxl (maps to 502)
    let err_bad = match decode_tile(&cs_rgba[..8], &ifd_rgba, None) {
        Err(e) => e,
        Ok(_) => panic!("expected error on truncated JXL"),
    };
    assert!(matches!(err_bad, CodecError::Jxl(_)), "got {err_bad:?}");

    // Unsupported sample type -> CodecError::Unsupported (maps to 501)
    let ifd_f64 = test_ifd(2, 2, 1, SampleType::Float64, PlanarConfig::Chunky, vec![]);
    let err_unsup = match decode_tile(&cs_rgba, &ifd_f64, None) {
        Err(e) => e,
        Ok(_) => panic!("expected error on Float64 JXL"),
    };
    assert!(
        matches!(err_unsup, CodecError::Unsupported(_)),
        "got {err_unsup:?}"
    );

    // PlanarConfiguration = 2 (each band is a 1-channel JXL tile)
    let p_b0 = [100i32, 200, 300, 400];
    let p_b1 = [1000i32, 2000, 3000, 4000];
    let cs_p0 = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Uint(16), &[], &[&p_b0]);
    let cs_p1 = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Uint(16), &[], &[&p_b1]);
    let ifd_planar = test_ifd(2, 2, 2, SampleType::Uint16, PlanarConfig::Planar, vec![]);
    let tp0 = decode_tile(&cs_p0, &ifd_planar, None).unwrap();
    let tp1 = decode_tile(&cs_p1, &ifd_planar, None).unwrap();
    assert_eq!(tp0.bands.len(), 1);
    assert_eq!(tp1.bands.len(), 1);
    assert_eq!(tp0.bands[0].data.get_f32(3), 400.0);
    assert_eq!(tp1.bands[0].data.get_f32(3), 4000.0);

    // Partial strip row count (JXL frame 2x1 decoded into 2x2 padded IFD)
    let p_row = [12i32, 34];
    let cs_edge = encode_modular_jxl(2, 1, 1, JxlTestBitDepth::Uint(8), &[], &[&p_row]);
    let t_edge = decode_tile(
        &cs_edge,
        &test_ifd(2, 2, 1, SampleType::Uint8, PlanarConfig::Chunky, vec![]),
        None,
    )
    .unwrap();
    assert_eq!(t_edge.bands[0].data.get_f32(0), 12.0);
    assert_eq!(t_edge.bands[0].data.get_f32(1), 34.0);
    assert_eq!(t_edge.bands[0].data.get_f32(2), 0.0);
}

#[test]
fn jxl_stalling_and_malformed_codestreams_fail_fast() {
    use std::time::{Duration, Instant};

    let ifd = test_ifd(16, 16, 1, SampleType::Uint8, PlanarConfig::Chunky, vec![]);
    let valid = encode_modular_jxl(2, 2, 1, JxlTestBitDepth::Uint(8), &[], &[&[1, 2, 3, 4]]);

    // 1. 1-byte bare codestream signature prefix (0xFF): WaitingSignature consumes 0 bytes.
    let bare_sig_prefix = vec![0xFF];

    // 2. Partial ISOBMFF container signature prefix: WaitingSignature consumes 0 bytes.
    let isobmff_sig_prefix = vec![0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L'];

    // 3. ~60-byte ISOBMFF container with JXL signature + ftyp + truncated jxlc + 3-byte
    //    trailing box header fragment: WaitingBoxHeader returns NeedMoreData with 0 consumed.
    let mut isobmff_trailing_hdr = wrap_isobmff_jxl(&valid[..4]);
    isobmff_trailing_hdr.extend_from_slice(&[0x00, 0x00, 0x00]);
    assert!(
        isobmff_trailing_hdr.len() <= 64,
        "expected ~60-byte payload, got {}",
        isobmff_trailing_hdr.len()
    );

    // 4. ISOBMFF container with jxlp box header followed by < 4 index bytes:
    //    WaitingJxlpIndex consumes 0 bytes.
    let mut isobmff_short_jxlp = Vec::new();
    isobmff_short_jxlp.extend_from_slice(&12u32.to_be_bytes());
    isobmff_short_jxlp.extend_from_slice(b"JXL \r\n\x87\n");
    isobmff_short_jxlp.extend_from_slice(&20u32.to_be_bytes());
    isobmff_short_jxlp.extend_from_slice(b"jxlp");
    isobmff_short_jxlp.extend_from_slice(&[0x00, 0x00]);

    // 5. ISOBMFF container with brob box header followed by < 4 inner type bytes:
    //    InAuxBox(brob) consumes 0 bytes.
    let mut isobmff_short_brob = Vec::new();
    isobmff_short_brob.extend_from_slice(&12u32.to_be_bytes());
    isobmff_short_brob.extend_from_slice(b"JXL \r\n\x87\n");
    isobmff_short_brob.extend_from_slice(&20u32.to_be_bytes());
    isobmff_short_brob.extend_from_slice(b"brob");
    isobmff_short_brob.extend_from_slice(b"Ex");

    // 6. ISOBMFF container with extended-size box header (size == 1) truncated before 16 bytes.
    let mut isobmff_ext_size_trunc = Vec::new();
    isobmff_ext_size_trunc.extend_from_slice(&12u32.to_be_bytes());
    isobmff_ext_size_trunc.extend_from_slice(b"JXL \r\n\x87\n");
    isobmff_ext_size_trunc.extend_from_slice(&1u32.to_be_bytes());
    isobmff_ext_size_trunc.extend_from_slice(b"jxlc");
    isobmff_ext_size_trunc.extend_from_slice(&[0x00, 0x00, 0x00, 0x40]);

    // 7. ISOBMFF container with valid header + truncated frame + trailing partial box header
    //    (exercises the post-init feed_bytes loop).
    let mut isobmff_post_init_stall = wrap_isobmff_jxl(&valid[..valid.len() - 2]);
    isobmff_post_init_stall.extend_from_slice(&[0x00, 0x00, 0x10]);

    // 8. Crafted ~60-byte bare codestream (0xFF 0x0A followed by corrupt/zero-padded bytes).
    let mut bare_corrupt_60 = vec![0xFF, 0x0A];
    bare_corrupt_60.resize(60, 0x00);

    let cases: &[(&str, &[u8])] = &[
        ("bare_sig_prefix", &bare_sig_prefix),
        ("isobmff_sig_prefix", &isobmff_sig_prefix),
        ("isobmff_trailing_hdr", &isobmff_trailing_hdr),
        ("isobmff_short_jxlp", &isobmff_short_jxlp),
        ("isobmff_short_brob", &isobmff_short_brob),
        ("isobmff_ext_size_trunc", &isobmff_ext_size_trunc),
        ("isobmff_post_init_stall", &isobmff_post_init_stall),
        ("bare_corrupt_60", &bare_corrupt_60),
    ];

    for (name, payload) in cases {
        let start = Instant::now();
        let res = decode_tile(payload, &ifd, None);
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_millis(100),
            "case {name} took {elapsed:?} (expected < 100ms)"
        );
        let err = match res {
            Err(e) => e,
            Ok(_) => panic!("case {name} unexpectedly decoded"),
        };
        assert!(
            matches!(err, CodecError::Jxl(_) | CodecError::Unsupported(_)),
            "case {name} returned unexpected error: {err:?}"
        );
    }
}
