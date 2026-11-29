use std::collections::BTreeMap;

use cogzilla_proj::CrsModel;

use crate::grib2::parser::{
    parse_ecmwf_index, parse_noaa_idx, read_i16_sm, read_signed_mag_be,
};
use crate::hierarchy::MemoryStore;
use crate::reader::read_chunk_window_with_slices_and_caps;
use crate::{
    Grib2Store, ZarrCaps, ZarrError, ZarrStore, decode_chunk_bytes, is_grib2_path, resolve_crs,
    resolve_geo, select_variable,
};

/// Minimal test BitWriter (MSB-first) for building spec-accurate GRIB2 test vectors.
struct BitWriter {
    buf: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur: 0,
            bits_in_cur: 0,
        }
    }

    fn push_bit(&mut self, b: u8) {
        self.cur = (self.cur << 1) | (b & 1);
        self.bits_in_cur += 1;
        if self.bits_in_cur == 8 {
            self.buf.push(self.cur);
            self.cur = 0;
            self.bits_in_cur = 0;
        }
    }

    fn push_bits(&mut self, val: u64, n: u8) {
        for i in (0..n).rev() {
            self.push_bit(((val >> i) & 1) as u8);
        }
    }

    fn push_fs(&mut self, z: u32) {
        for _ in 0..z {
            self.push_bit(0);
        }
        self.push_bit(1);
    }

    fn align_byte(&mut self) {
        if self.bits_in_cur > 0 {
            self.cur <<= 8 - self.bits_in_cur;
            self.buf.push(self.cur);
            self.cur = 0;
            self.bits_in_cur = 0;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.buf
    }
}

fn encode_i16_sm(v: i32) -> [u8; 2] {
    let raw = if v < 0 {
        0x8000 | ((-v) as u16 & 0x7FFF)
    } else {
        (v as u16) & 0x7FFF
    };
    raw.to_be_bytes()
}

fn encode_i32_sm(v: i64) -> [u8; 4] {
    let raw = if v < 0 {
        0x8000_0000 | ((-v) as u32 & 0x7FFF_FFFF)
    } else {
        (v as u32) & 0x7FFF_FFFF
    };
    raw.to_be_bytes()
}

fn wrap_section(sec_num: u8, body_after_num: &[u8]) -> Vec<u8> {
    let len = (5 + body_after_num.len()) as u32;
    let mut out = Vec::with_capacity(len as usize);
    out.extend_from_slice(&len.to_be_bytes());
    out.push(sec_num);
    out.extend_from_slice(body_after_num);
    out
}

fn build_sec1(year: u16, month: u8, day: u8, hour: u8) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&7u16.to_be_bytes()); // centre
    b.extend_from_slice(&0u16.to_be_bytes()); // subcentre
    b.push(2); // master tables
    b.push(1); // local tables
    b.push(1); // start of forecast
    b.extend_from_slice(&year.to_be_bytes());
    b.push(month);
    b.push(day);
    b.push(hour);
    b.push(0);
    b.push(0);
    b.push(0); // prod status
    b.push(1); // processed data
    wrap_section(1, &b)
}

fn build_sec3_latlon(ni: u32, nj: u32, la1: i64, lo1: i64, di: u32, dj: u32, scan: u8) -> Vec<u8> {
    let mut b = Vec::new();
    b.push(0); // source
    b.extend_from_slice(&(ni * nj).to_be_bytes());
    b.push(0); // optional list octets
    b.push(0); // interpretation
    b.extend_from_slice(&0u16.to_be_bytes()); // template 3.0
    // Earth shape 6 (sphere R = 6,371,229 m)
    b.push(6);
    b.extend_from_slice(&[0; 15]);
    b.extend_from_slice(&ni.to_be_bytes());
    b.extend_from_slice(&nj.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes()); // basic angle
    b.extend_from_slice(&0u32.to_be_bytes()); // subdiv
    b.extend_from_slice(&encode_i32_sm(la1));
    b.extend_from_slice(&encode_i32_sm(lo1));
    b.push(0x30); // flags
    let la2 = if (scan & 0x40) != 0 {
        la1 + (nj as i64 - 1) * (dj as i64)
    } else {
        la1 - (nj as i64 - 1) * (dj as i64)
    };
    let lo2 = lo1 + (ni as i64 - 1) * (di as i64);
    b.extend_from_slice(&encode_i32_sm(la2));
    b.extend_from_slice(&encode_i32_sm(lo2));
    b.extend_from_slice(&di.to_be_bytes());
    b.extend_from_slice(&dj.to_be_bytes());
    b.push(scan);
    wrap_section(3, &b)
}

fn build_sec3_lcc(
    ni: u32,
    nj: u32,
    la1: i64,
    lo1: i64,
    lad: i64,
    lov: i64,
    dx_mm: u32,
    dy_mm: u32,
    latin1: i64,
    latin2: i64,
    scan: u8,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.push(0);
    b.extend_from_slice(&(ni * nj).to_be_bytes());
    b.push(0);
    b.push(0);
    b.extend_from_slice(&30u16.to_be_bytes()); // template 3.30
    b.push(6); // sphere 6,371,229 m
    b.extend_from_slice(&[0; 15]);
    b.extend_from_slice(&ni.to_be_bytes());
    b.extend_from_slice(&nj.to_be_bytes());
    b.extend_from_slice(&encode_i32_sm(la1));
    b.extend_from_slice(&encode_i32_sm(lo1));
    b.push(0x08);
    b.extend_from_slice(&encode_i32_sm(lad));
    b.extend_from_slice(&encode_i32_sm(lov));
    b.extend_from_slice(&dx_mm.to_be_bytes());
    b.extend_from_slice(&dy_mm.to_be_bytes());
    b.push(0); // north pole proj centre
    b.push(scan);
    b.extend_from_slice(&encode_i32_sm(latin1));
    b.extend_from_slice(&encode_i32_sm(latin2));
    b.extend_from_slice(&encode_i32_sm(-90_000_000));
    b.extend_from_slice(&encode_i32_sm(0));
    wrap_section(3, &b)
}

fn build_sec3_mercator(
    ni: u32,
    nj: u32,
    la1: i64,
    lo1: i64,
    lad: i64,
    dx_mm: u32,
    dy_mm: u32,
    scan: u8,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.push(0);
    b.extend_from_slice(&(ni * nj).to_be_bytes());
    b.push(0);
    b.push(0);
    b.extend_from_slice(&10u16.to_be_bytes()); // template 3.10
    b.push(6); // sphere 6,371,229 m
    b.extend_from_slice(&[0; 15]);
    b.extend_from_slice(&ni.to_be_bytes());
    b.extend_from_slice(&nj.to_be_bytes());
    b.extend_from_slice(&encode_i32_sm(la1));
    b.extend_from_slice(&encode_i32_sm(lo1));
    b.push(0x30);
    b.extend_from_slice(&encode_i32_sm(lad));
    b.extend_from_slice(&encode_i32_sm(la1 + 1_000_000));
    b.extend_from_slice(&encode_i32_sm(lo1 + 1_000_000));
    b.push(scan);
    b.extend_from_slice(&0u32.to_be_bytes()); // orientation
    b.extend_from_slice(&dx_mm.to_be_bytes());
    b.extend_from_slice(&dy_mm.to_be_bytes());
    wrap_section(3, &b)
}

fn build_sec3_polar_stereo(
    ni: u32,
    nj: u32,
    la1: i64,
    lo1: i64,
    lad: i64,
    lov: i64,
    dx_mm: u32,
    dy_mm: u32,
    south: bool,
    scan: u8,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.push(0);
    b.extend_from_slice(&(ni * nj).to_be_bytes());
    b.push(0);
    b.push(0);
    b.extend_from_slice(&20u16.to_be_bytes()); // template 3.20
    b.push(6); // sphere 6,371,229 m
    b.extend_from_slice(&[0; 15]);
    b.extend_from_slice(&ni.to_be_bytes());
    b.extend_from_slice(&nj.to_be_bytes());
    b.extend_from_slice(&encode_i32_sm(la1));
    b.extend_from_slice(&encode_i32_sm(lo1));
    b.push(0x08);
    b.extend_from_slice(&encode_i32_sm(lad));
    b.extend_from_slice(&encode_i32_sm(lov));
    b.extend_from_slice(&dx_mm.to_be_bytes());
    b.extend_from_slice(&dy_mm.to_be_bytes());
    b.push(if south { 0x80 } else { 0x00 });
    b.push(scan);
    wrap_section(3, &b)
}

fn build_sec4_pdt0(cat: u8, num: u8, step_hours: i64, surf_type: u8, surf_val: i64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&0u16.to_be_bytes()); // coord values
    b.extend_from_slice(&0u16.to_be_bytes()); // PDT 4.0
    b.push(cat);
    b.push(num);
    b.push(2); // forecast
    b.push(0);
    b.push(0);
    b.extend_from_slice(&0u16.to_be_bytes()); // cutoff
    b.push(0);
    b.push(1); // hours
    b.extend_from_slice(&encode_i32_sm(step_hours));
    b.push(surf_type);
    b.push(0); // scale
    b.extend_from_slice(&encode_i32_sm(surf_val));
    b.push(255); // second surface missing
    b.push(0);
    b.extend_from_slice(&[0xFF; 4]);
    wrap_section(4, &b)
}

fn build_sec5_simple(n_packed: u32, r: f32, e: i32, d: i32, bits: u8) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&n_packed.to_be_bytes());
    b.extend_from_slice(&0u16.to_be_bytes()); // 5.0
    b.extend_from_slice(&r.to_be_bytes());
    b.extend_from_slice(&encode_i16_sm(e));
    b.extend_from_slice(&encode_i16_sm(d));
    b.push(bits);
    b.push(0);
    wrap_section(5, &b)
}

fn build_sec6(indicator: u8, bitmap: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(1 + bitmap.len());
    b.push(indicator);
    b.extend_from_slice(bitmap);
    wrap_section(6, &b)
}

fn build_sec7(payload: &[u8]) -> Vec<u8> {
    wrap_section(7, payload)
}

fn assemble_grib2_message(discipline: u8, sections: &[&[u8]]) -> Vec<u8> {
    let body_len: usize = sections.iter().map(|s| s.len()).sum();
    let total_len = (16 + body_len + 4) as u64;
    let mut msg = Vec::with_capacity(total_len as usize);
    msg.extend_from_slice(b"GRIB");
    msg.extend_from_slice(&[0, 0]);
    msg.push(discipline);
    msg.push(2); // edition 2
    msg.extend_from_slice(&total_len.to_be_bytes());
    for s in sections {
        msg.extend_from_slice(s);
    }
    msg.extend_from_slice(b"7777");
    msg
}

fn crc32_ieee(slices: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for s in slices {
        for &b in *s {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    !crc
}

fn make_png(width: u32, height: u32, bit_depth: u8, color_type: u8, raw_rows: &[u8]) -> Vec<u8> {
    let bpp_bits = match color_type {
        0 => bit_depth as usize,
        2 => 3 * bit_depth as usize,
        6 => 4 * bit_depth as usize,
        _ => unreachable!(),
    };
    let row_bytes = (width as usize * bpp_bits).div_ceil(8);
    let mut filtered = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        filtered.push(0); // filter None
        filtered.extend_from_slice(&raw_rows[y * row_bytes..(y + 1) * row_bytes]);
    }
    let mut out = vec![137u8, 80, 78, 71, 13, 10, 26, 10];
    let push_chunk = |dst: &mut Vec<u8>, ctype: &[u8; 4], payload: &[u8]| {
        dst.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        dst.extend_from_slice(ctype);
        dst.extend_from_slice(payload);
        dst.extend_from_slice(&crc32_ieee(&[ctype, payload]).to_be_bytes());
    };
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(bit_depth);
    ihdr.push(color_type);
    ihdr.extend_from_slice(&[0, 0, 0]);
    push_chunk(&mut out, b"IHDR", &ihdr);
    let idat = cogzilla_codec::compress_zlib(&filtered).unwrap();
    push_chunk(&mut out, b"IDAT", &idat);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

fn run_async<F: std::future::Future>(fut: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(fut)
}

#[test]
fn signed_magnitude_decoding_matches_wmo_spec() {
    assert_eq!(read_i16_sm(&[0x00, 0x05]), 5);
    assert_eq!(read_i16_sm(&[0x80, 0x05]), -5);
    assert_eq!(read_i16_sm(&[0x80, 0x00]), 0);
    assert_eq!(read_signed_mag_be(&[0x83]), -3);
    assert_eq!(read_signed_mag_be(&[0x80, 0x00, 0x64]), -100);
    assert_eq!(read_signed_mag_be(&[0x80, 0x00, 0x00, 0x0A]), -10);
}

#[test]
fn template_5_0_simple_negative_r_e_d_and_zero_bits() {
    let s1 = build_sec1(2026, 4, 15, 0);
    let s3 = build_sec3_latlon(2, 2, 10_000_000, 20_000_000, 1_000_000, 1_000_000, 0);
    let s4 = build_sec4_pdt0(0, 0, 0, 103, 2);
    // R = -273.15, E = -1 (2^-1 = 0.5), D = 1 (10^-1 = 0.1)
    // Y = (-273.15 + X * 0.5) * 0.1
    // X = [0, 10, 25, 100] -> [-27.315, -26.815, -26.065, -22.315]
    let s5 = build_sec5_simple(4, -273.15_f32, -1, 1, 8);
    let s6 = build_sec6(255, &[]);
    let s7 = build_sec7(&[0, 10, 25, 100]);
    let msg = assemble_grib2_message(0, &[&s1, &s3, &s4, &s5, &s6, &s7]);
    let out = crate::grib2::unpack_grib2_submessage(&msg, 0, Some((2, 2)), "5.0").unwrap();
    let expected = [-27.315_f32, -26.815, -26.065, -22.315];
    for (a, b) in out.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}");
    }

    // 0-bit constant field: Y = R * 10^-D
    let s5_const = build_sec5_simple(4, 123.5_f32, 0, 1, 0);
    let s7_empty = build_sec7(&[]);
    let msg_const = assemble_grib2_message(0, &[&s1, &s3, &s4, &s5_const, &s6, &s7_empty]);
    let out_c = crate::grib2::unpack_grib2_submessage(&msg_const, 0, Some((2, 2)), "5.0c").unwrap();
    assert!(out_c.iter().all(|&v| (v - 12.35).abs() < 1e-5));
}

#[test]
fn template_5_2_complex_and_5_3_spatial_differencing_with_missing_values() {
    let s1 = build_sec1(2026, 4, 15, 0);
    let s3 = build_sec3_latlon(3, 2, 10_000_000, 0, 1_000_000, 1_000_000, 0);
    let s4 = build_sec4_pdt0(0, 0, 0, 1, 0);
    let s6 = build_sec6(255, &[]);

    // Template 5.2 with NG=2 groups (len 4 and len 2 via true_last_group_length):
    // Group 0: ref=10, width=3 (ref_w=1 + stored=2), vals=[0, 1, 7(missing!), 3] -> [10, 11, NaN, 13]
    // Group 1: ref=15(all_ones for 4 bits!), width=0 -> entire group is primary missing [NaN, NaN]!
    let mut s5_2_body = Vec::new();
    s5_2_body.extend_from_slice(&6u32.to_be_bytes());
    s5_2_body.extend_from_slice(&2u16.to_be_bytes()); // 5.2
    s5_2_body.extend_from_slice(&0.0_f32.to_be_bytes());
    s5_2_body.extend_from_slice(&encode_i16_sm(0));
    s5_2_body.extend_from_slice(&encode_i16_sm(0));
    s5_2_body.push(4); // bits_per_value = 4 (all_ones = 15)
    s5_2_body.push(0);
    s5_2_body.push(1); // general splitting
    s5_2_body.push(1); // missing_value_mgmt = 1 (primary)
    s5_2_body.extend_from_slice(&(-9999.0_f32).to_be_bytes());
    s5_2_body.extend_from_slice(&0.0_f32.to_be_bytes());
    s5_2_body.extend_from_slice(&2u32.to_be_bytes()); // NG = 2
    s5_2_body.push(0); // ref_group_width = 0
    s5_2_body.push(2); // bits_group_width = 2
    s5_2_body.extend_from_slice(&2u32.to_be_bytes()); // ref_group_length = 2
    s5_2_body.push(2); // len_inc = 2 -> group 0 len = 2 + 2*1 = 4
    s5_2_body.extend_from_slice(&2u32.to_be_bytes()); // true_last_group_length = 2
    s5_2_body.push(1); // bits_scaled_group_length = 1
    let s5_2 = wrap_section(5, &s5_2_body);

    let mut bw = BitWriter::new();
    // Group refs (2 x 4 bits): 10, 15
    bw.push_bits(10, 4);
    bw.push_bits(15, 4);
    bw.align_byte();
    // Group widths (2 x 2 bits): 3, 0
    bw.push_bits(3, 2);
    bw.push_bits(0, 2);
    bw.align_byte();
    // Group lengths (2 x 1 bit): 1, 0
    bw.push_bits(1, 1);
    bw.push_bits(0, 1);
    bw.align_byte();
    // Group 0 values (4 x 3 bits): 0, 1, 7, 3
    bw.push_bits(0, 3);
    bw.push_bits(1, 3);
    bw.push_bits(7, 3);
    bw.push_bits(3, 3);
    let s7_2 = build_sec7(&bw.finish());

    let msg2 = assemble_grib2_message(0, &[&s1, &s3, &s4, &s5_2, &s6, &s7_2]);
    let out2 = crate::grib2::unpack_grib2_submessage(&msg2, 0, Some((3, 2)), "5.2").unwrap();
    assert_eq!(out2[0], 10.0);
    assert_eq!(out2[1], 11.0);
    assert!(out2[2].is_nan());
    assert_eq!(out2[3], 13.0);
    assert!(out2[4].is_nan());
    assert!(out2[5].is_nan());

    // Template 5.3 (2nd-order spatial differencing with negative g_min and missing sample skipped):
    // Target non-missing X: [100, 102, 101, 97, 90] with missing at slot 2 -> [100, 102, NaN, 101, 97, 90]
    // 2nd diffs of [100, 102, 101, 97, 90]:
    // k=2 (slot 3): (101 - 102) - (102 - 100) = -1 - 2 = -3
    // k=3 (slot 4): (97 - 101) - (101 - 102) = -4 - (-1) = -3
    // k=4 (slot 5): (90 - 97) - (97 - 101) = -7 - (-4) = -3
    // With g_min = -4, shifted diffs h = [0, 0, (missing), 1, 1, 1]
    let mut s5_3_body = Vec::new();
    s5_3_body.extend_from_slice(&6u32.to_be_bytes());
    s5_3_body.extend_from_slice(&3u16.to_be_bytes()); // 5.3
    s5_3_body.extend_from_slice(&0.0_f32.to_be_bytes());
    s5_3_body.extend_from_slice(&encode_i16_sm(0));
    s5_3_body.extend_from_slice(&encode_i16_sm(0));
    s5_3_body.push(4);
    s5_3_body.push(0);
    s5_3_body.push(1);
    s5_3_body.push(1); // missing mgmt = 1
    s5_3_body.extend_from_slice(&(-9999.0_f32).to_be_bytes());
    s5_3_body.extend_from_slice(&0.0_f32.to_be_bytes());
    s5_3_body.extend_from_slice(&1u32.to_be_bytes()); // NG = 1
    s5_3_body.push(0);
    s5_3_body.push(2);
    s5_3_body.extend_from_slice(&6u32.to_be_bytes());
    s5_3_body.push(0);
    s5_3_body.extend_from_slice(&6u32.to_be_bytes());
    s5_3_body.push(1);
    s5_3_body.push(2); // 2nd-order spatial differencing
    s5_3_body.push(2); // 2 octets per extra descriptor
    let s5_3 = wrap_section(5, &s5_3_body);

    let mut s7_3_payload = Vec::new();
    s7_3_payload.extend_from_slice(&100u16.to_be_bytes()); // x1
    s7_3_payload.extend_from_slice(&102u16.to_be_bytes()); // x2
    s7_3_payload.extend_from_slice(&encode_i16_sm(-4)); // g_min = -4 (signed-magnitude!)
    let mut bw3 = BitWriter::new();
    bw3.push_bits(0, 4); // group ref = 0
    bw3.align_byte();
    bw3.push_bits(2, 2); // group width = 2 (val_all_ones = 3)
    bw3.align_byte();
    bw3.push_bits(0, 1);
    bw3.align_byte();
    for v in [0u64, 0, 3 /* missing */, 1, 1, 1] {
        bw3.push_bits(v, 2);
    }
    s7_3_payload.extend_from_slice(&bw3.finish());
    let s7_3 = build_sec7(&s7_3_payload);

    let msg3 = assemble_grib2_message(0, &[&s1, &s3, &s4, &s5_3, &s6, &s7_3]);
    let out3 = crate::grib2::unpack_grib2_submessage(&msg3, 0, Some((3, 2)), "5.3").unwrap();
    assert_eq!(out3[0], 100.0);
    assert_eq!(out3[1], 102.0);
    assert!(out3[2].is_nan());
    assert_eq!(out3[3], 101.0);
    assert_eq!(out3[4], 97.0);
    assert_eq!(out3[5], 90.0);
}

#[test]
fn template_5_41_png_16bit_24bit_4bit_and_5_40_returns_unsupported() {
    let s1 = build_sec1(2026, 4, 15, 0);
    let s3 = build_sec3_latlon(2, 2, 10_000_000, 0, 1_000_000, 1_000_000, 0);
    let s4 = build_sec4_pdt0(0, 0, 0, 1, 0);
    let s6 = build_sec6(255, &[]);

    // 16-bit PNG (verifying exact low byte preservation!)
    let mut s5_41_16 = Vec::new();
    s5_41_16.extend_from_slice(&4u32.to_be_bytes());
    s5_41_16.extend_from_slice(&41u16.to_be_bytes());
    s5_41_16.extend_from_slice(&0.0_f32.to_be_bytes());
    s5_41_16.extend_from_slice(&encode_i16_sm(0));
    s5_41_16.extend_from_slice(&encode_i16_sm(2)); // 10^-2
    s5_41_16.push(16);
    s5_41_16.push(0);
    let s5_16 = wrap_section(5, &s5_41_16);
    let raw16: Vec<u8> = [1000u16, 1001, 65535, 42]
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect();
    let png16 = make_png(2, 2, 16, 0, &raw16);
    let msg16 = assemble_grib2_message(0, &[&s1, &s3, &s4, &s5_16, &s6, &build_sec7(&png16)]);
    let out16 = crate::grib2::unpack_grib2_submessage(&msg16, 0, Some((2, 2)), "5.41_16").unwrap();
    for (got, exp) in out16.iter().zip([10.0_f32, 10.01, 655.35, 0.42]) {
        assert!((got - exp).abs() < 1e-5, "{got} != {exp}");
    }

    // 24-bit RGB PNG (color_type=2, bit_depth=8)
    let mut s5_41_24 = Vec::new();
    s5_41_24.extend_from_slice(&4u32.to_be_bytes());
    s5_41_24.extend_from_slice(&41u16.to_be_bytes());
    s5_41_24.extend_from_slice(&0.0_f32.to_be_bytes());
    s5_41_24.extend_from_slice(&encode_i16_sm(0));
    s5_41_24.extend_from_slice(&encode_i16_sm(0));
    s5_41_24.push(24);
    s5_41_24.push(0);
    let s5_24 = wrap_section(5, &s5_41_24);
    let raw24 = [0x01, 0x02, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x05, 0x10, 0x00, 0x01];
    let png24 = make_png(2, 2, 8, 2, &raw24);
    let msg24 = assemble_grib2_message(0, &[&s1, &s3, &s4, &s5_24, &s6, &build_sec7(&png24)]);
    let out24 = crate::grib2::unpack_grib2_submessage(&msg24, 0, Some((2, 2)), "5.41_24").unwrap();
    assert_eq!(out24, vec![66051.0, 256.0, 5.0, 1_048_577.0]);

    // 4-bit grayscale PNG (no * 17 contrast scaling!)
    let mut s5_41_4 = s5_41_24.clone();
    s5_41_4[14] = 4; // bits_per_value (body starts at octet 6, i.e. index 0 = octet 6)
    let s5_4 = wrap_section(5, &s5_41_4);
    let png4 = make_png(2, 2, 4, 0, &[0x12, 0x34]);
    let msg4 = assemble_grib2_message(0, &[&s1, &s3, &s4, &s5_4, &s6, &build_sec7(&png4)]);
    let out4 = crate::grib2::unpack_grib2_submessage(&msg4, 0, Some((2, 2)), "5.41_4").unwrap();
    assert_eq!(out4, vec![1.0, 2.0, 3.0, 4.0]);

    // Template 5.40 (JPEG2000) -> explicit UnsupportedCodec (HTTP 501)
    let mut s5_40 = s5_41_24;
    s5_40[4..6].copy_from_slice(&40u16.to_be_bytes());
    let msg40 = assemble_grib2_message(0, &[&s1, &s3, &s4, &wrap_section(5, &s5_40), &s6, &build_sec7(&[0])]);
    let err = crate::grib2::unpack_grib2_submessage(&msg40, 0, Some((2, 2)), "5.40").unwrap_err();
    assert!(
        matches!(&err, ZarrError::UnsupportedCodec { codec, .. } if codec == "grib2:template_5.40_jpeg2000"),
        "{err}"
    );
}

#[test]
fn template_5_42_ccsds_aec_all_block_modes_and_preprocess() {
    // 16 samples (J = 4, RSI = 4 -> 4 blocks covering Zero, SE, Split-Sample k=1, Uncompressed)
    // with AEC_DATA_PREPROCESS (0x08) | AEC_PAD_RSI (0x20), n = 8 bits.
    let s1 = build_sec1(2026, 4, 15, 0);
    let s3 = build_sec3_latlon(4, 4, 10_000_000, 0, 1_000_000, 1_000_000, 0);
    let s4 = build_sec4_pdt0(0, 0, 0, 1, 0);
    let s6 = build_sec6(255, &[]);

    let mut s5_42 = Vec::new();
    s5_42.extend_from_slice(&16u32.to_be_bytes());
    s5_42.extend_from_slice(&42u16.to_be_bytes());
    s5_42.extend_from_slice(&200.0_f32.to_be_bytes());
    s5_42.extend_from_slice(&encode_i16_sm(0));
    s5_42.extend_from_slice(&encode_i16_sm(1)); // 10^-1
    s5_42.push(8); // bits_per_value = 8 -> id_len = 3, no_comp = 7
    s5_42.push(0);
    s5_42.push(0x08 | 0x20); // PREPROCESS | PAD_RSI
    s5_42.push(4); // J = 4
    s5_42.extend_from_slice(&4u16.to_be_bytes()); // RSI = 4

    // Construct a 16-sample sequence across 4 blocks of J=4:
    // Block 0 (RSI start, Zero-Block, run=1): ref=50 -> [50, 50, 50, 50]
    // Block 1 (SE, pairs (0, 2), (1, 0) -> deltas [0, 2, 1, 0]):
    //   prev=50 -> d=0 -> 50; d=2(+1) -> 51; d=1(-1) -> 50; d=0 -> 50
    //   Cantor(0,2) = 2*3/2 + 2 = 5; Cantor(1,0) = 1*2/2 + 0 = 1
    // Block 2 (Split-Sample k=1, id=2): deltas [2, 3, 4, 5] -> q=[1,1,2,2], r=[0,1,0,1]
    //   prev=50 -> 51, 49, 51, 48
    // Block 3 (Uncompressed, id=7): raw [10, 20, 30, 40]
    let mut bw = BitWriter::new();
    // Block 0: Zero-Block (id=000 + sub=0), fs(run=1 -> 0 zeros -> '1'), ref=50 (8 bits)
    bw.push_bits(0, 3);
    bw.push_bit(0);
    bw.push_fs(0);
    bw.push_bits(50, 8);
    // Block 1: SE (id=000 + sub=1), fs(5), fs(1)
    bw.push_bits(0, 3);
    bw.push_bit(1);
    bw.push_fs(5);
    bw.push_fs(1);
    // Block 2: Split-Sample k=1 (id=2), fs=[1,1,2,2], r=[0,1,0,1]
    bw.push_bits(2, 3);
    for q in [1, 1, 2, 2] {
        bw.push_fs(q);
    }
    for r in [0, 1, 0, 1] {
        bw.push_bits(r, 1);
    }
    // Block 3: Uncompressed (id=7), raw=[10, 20, 30, 40]
    bw.push_bits(7, 3);
    for raw in [10, 20, 30, 40] {
        bw.push_bits(raw, 8);
    }
    bw.align_byte(); // PAD_RSI

    let msg = assemble_grib2_message(
        0,
        &[&s1, &s3, &s4, &wrap_section(5, &s5_42), &s6, &build_sec7(&bw.finish())],
    );
    let out = crate::grib2::unpack_grib2_submessage(&msg, 0, Some((4, 4)), "5.42").unwrap();
    let expected_x = [50, 50, 50, 50, 50, 51, 50, 50, 51, 49, 51, 48, 10, 20, 30, 40];
    for (got, x) in out.iter().zip(expected_x.iter()) {
        let exp = (200.0 + *x as f64) * 0.1;
        assert!(((*got as f64) - exp).abs() < 1e-5, "{got} != {exp}");
    }
}

#[test]
fn section6_bitmap_254_reuse_and_boustrophedonic_scan_normalization() {
    let s1 = build_sec1(2026, 4, 15, 0);
    // 3x2 grid, boustrophedonic +i/-i (0x10)
    let s3 = build_sec3_latlon(3, 2, 10_000_000, 0, 1_000_000, 1_000_000, 0x10);
    let s4a = build_sec4_pdt0(0, 0, 0, 1, 0);
    let s4b = build_sec4_pdt0(2, 2, 0, 1, 0);
    // MSB-first bitmap for 6 points: 1, 0, 1, 1, 1, 0 -> 0b1011_1000 = 0xB8 (4 packed points)
    let s6a = build_sec6(0, &[0xB8]);
    let s5a = build_sec5_simple(4, 0.0, 0, 0, 8);
    let s7a = build_sec7(&[10, 20, 30, 40]);

    // Second submessage inherits Section 3 and Section 6 (`254`)!
    let s6b = build_sec6(254, &[]);
    let s5b = build_sec5_simple(4, 100.0, 0, 0, 8);
    let s7b = build_sec7(&[1, 2, 3, 4]);

    let msg = assemble_grib2_message(
        0,
        &[&s1, &s3, &s4a, &s5a, &s6a, &s7a, &s4b, &s5b, &s6b, &s7b],
    );

    // Raw row 0 (+i): [10, NaN, 20] -> normalized [10, NaN, 20]
    // Raw row 1 (-i because boustrophedonic): [30, 40, NaN] -> reversed [NaN, 40, 30]
    let out0 = crate::grib2::unpack_grib2_submessage(&msg, 0, Some((3, 2)), "sub0").unwrap();
    assert_eq!(out0[0], 10.0);
    assert!(out0[1].is_nan());
    assert_eq!(out0[2], 20.0);
    assert!(out0[3].is_nan());
    assert_eq!(out0[4], 40.0);
    assert_eq!(out0[5], 30.0);

    let out1 = crate::grib2::unpack_grib2_submessage(&msg, 1, Some((3, 2)), "sub1").unwrap();
    assert_eq!(out1[0], 101.0);
    assert!(out1[1].is_nan());
    assert_eq!(out1[2], 102.0);
    assert!(out1[3].is_nan());
    assert_eq!(out1[4], 104.0);
    assert_eq!(out1[5], 103.0);
}

#[test]
fn projections_spherical_lcc_mercator_polar_stereo_and_0_360_work_with_zarr_geo() {
    let s1 = build_sec1(2026, 4, 15, 0);
    let s4 = build_sec4_pdt0(0, 0, 0, 103, 2);
    let s5 = build_sec5_simple(4, 280.0, 0, 0, 8);
    let s6 = build_sec6(255, &[]);
    let s7 = build_sec7(&[1, 2, 3, 4]);

    // 1. HRRR-style Lambert Conformal Conic (R = 6,371,229 m, +j scan 0x40)
    let s3_lcc = build_sec3_lcc(
        2,
        2,
        21_138_123,
        237_280_472,
        38_500_000,
        262_500_000,
        3_000_000,
        3_000_000,
        38_500_000,
        38_500_000,
        0x40,
    );
    let msg_lcc = assemble_grib2_message(0, &[&s1, &s3_lcc, &s4, &s5, &s6, &s7]);
    let mut mem_lcc = MemoryStore::new();
    mem_lcc.insert("hrrr.grib2", msg_lcc);
    let store_lcc = run_async(Grib2Store::open(mem_lcc, "hrrr.grib2")).unwrap();
    assert!(!store_lcc.used_sidecar());
    let h_lcc = store_lcc.hierarchy();
    let g_lcc = h_lcc.group(None).unwrap();
    let sv_lcc = select_variable(h_lcc, None, Some("TMP_2m")).unwrap();
    let geo_lcc = run_async(resolve_geo(&store_lcc, &g_lcc, sv_lcc.meta)).unwrap();
    assert!(geo_lcc.affine.e > 0.0); // +j south-to-north preserved
    match geo_lcc.crs.model {
        CrsModel::LambertConformalConic(lcc) => {
            assert!((lcc.a - 6_371_229.0).abs() < 1e-6);
            assert_eq!(lcc.e, 0.0, "spherical GRIB2 LCC must have zero eccentricity");
        }
        other => panic!("expected LambertConformalConic, got {other:?}"),
    }

    // 2. Mercator 3.10 with standard_parallel != 0 and spherical Earth
    let s3_merc = build_sec3_mercator(2, 2, 10_000_000, -100_000_000, 20_000_000, 5_000_000, 5_000_000, 0x40);
    let msg_merc = assemble_grib2_message(0, &[&s1, &s3_merc, &s4, &s5, &s6, &s7]);
    let mut mem_merc = MemoryStore::new();
    mem_merc.insert("merc.grib2", msg_merc);
    let store_merc = run_async(Grib2Store::open(mem_merc, "merc.grib2")).unwrap();
    let g_merc = store_merc.hierarchy().group(None).unwrap();
    let crs_merc = resolve_crs(&g_merc, g_merc.array("TMP_2m").unwrap()).unwrap();
    match crs_merc.model {
        CrsModel::Mercator(m) => {
            assert_eq!(m.e, 0.0);
            let expected_k0 = 20.0_f64.to_radians().cos();
            assert!((m.ak - 6_371_229.0 * expected_k0).abs() < 1e-3);
        }
        other => panic!("expected Mercator, got {other:?}"),
    }

    // 3. Polar Stereographic 3.20
    let s3_ps = build_sec3_polar_stereo(2, 2, 40_000_000, -120_000_000, 60_000_000, -105_000_000, 10_000_000, 10_000_000, false, 0x40);
    let msg_ps = assemble_grib2_message(0, &[&s1, &s3_ps, &s4, &s5, &s6, &s7]);
    let mut mem_ps = MemoryStore::new();
    mem_ps.insert("ps.grib2", msg_ps);
    let store_ps = run_async(Grib2Store::open(mem_ps, "ps.grib2")).unwrap();
    let g_ps = store_ps.hierarchy().group(None).unwrap();
    let crs_ps = resolve_crs(&g_ps, g_ps.array("TMP_2m").unwrap()).unwrap();
    assert!(matches!(crs_ps.model, CrsModel::PolarStereographic(_)));

    // 4. Global 0..360 Lat/Lon (Template 3.0)
    let s3_gfs = build_sec3_latlon(4, 2, 85_000_000, 0, 90_000_000, 170_000_000, 0);
    let mut s5_gfs = build_sec5_simple(8, 250.0, 0, 0, 8);
    let s7_gfs = build_sec7(&[1, 2, 3, 4, 5, 6, 7, 8]);
    let msg_gfs = assemble_grib2_message(0, &[&s1, &s3_gfs, &s4, &s5_gfs, &s6, &s7_gfs]);
    let _ = &mut s5_gfs;
    let mut mem_gfs = MemoryStore::new();
    mem_gfs.insert("gfs.grib2", msg_gfs);
    let store_gfs = run_async(Grib2Store::open(mem_gfs, "gfs.grib2")).unwrap();
    let g_gfs = store_gfs.hierarchy().group(None).unwrap();
    let geo_gfs = run_async(resolve_geo(&store_gfs, &g_gfs, g_gfs.array("TMP_2m").unwrap())).unwrap();
    assert!(geo_gfs.lon_0_360);
    assert_eq!(geo_gfs.lon_wrap_shift, 2);
}

#[test]
fn idx_ecmwf_index_shared_offset_submessages_and_caps() {
    assert!(is_grib2_path("https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.grib2?X-Amz-Signature=1"));
    assert!(is_grib2_path("https://example.com/a.grib2.idx"));
    assert!(is_grib2_path("https://example.com/a.index"));
    assert!(!is_grib2_path("https://example.com/a.zarr"));

    let s1 = build_sec1(2026, 4, 15, 0);
    let s3 = build_sec3_latlon(2, 2, 40_000_000, -100_000_000, 1_000_000, 1_000_000, 0);
    let s4_u = build_sec4_pdt0(2, 2, 6, 100, 50_000);
    let s4_v = build_sec4_pdt0(2, 3, 6, 100, 50_000);
    let s6 = build_sec6(255, &[]);

    let s5_u = build_sec5_simple(4, 10.0, 0, 0, 8);
    let s7_u = build_sec7(&[1, 2, 3, 4]);
    let s5_v = build_sec5_simple(4, -5.0, 0, 0, 8);
    let s7_v = build_sec7(&[2, 4, 6, 8]);

    let msg_uv = assemble_grib2_message(
        0,
        &[&s1, &s3, &s4_u, &s5_u, &s6, &s7_u, &s4_v, &s5_v, &s6, &s7_v],
    );
    let s4_t = build_sec4_pdt0(0, 0, 6, 100, 50_000);
    let s5_t = build_sec5_simple(4, 250.0, 0, 0, 8);
    let s7_t = build_sec7(&[5, 6, 7, 8]);
    let msg_t = assemble_grib2_message(0, &[&s1, &s3, &s4_t, &s5_t, &s6, &s7_t]);

    let mut blob = Vec::new();
    blob.extend_from_slice(&msg_uv);
    let off_t = blob.len();
    blob.extend_from_slice(&msg_t);

    let idx_text = format!(
        "1.1:0:d=2026041500:UGRD:500 mb:6 hour fcst:\n\
         1.2:0:d=2026041500:VGRD:500 mb:6 hour fcst:\n\
         2:{off_t}:d=2026041500:TMP:500 mb:6 hour fcst:\n"
    );

    let mut mem = MemoryStore::new();
    mem.insert("https://cdn.example/run.grib2?sig=ok", blob.clone());
    mem.insert("https://cdn.example/run.grib2.idx?sig=ok", idx_text.as_bytes().to_vec());

    let store = run_async(Grib2Store::open(mem, "https://cdn.example/run.grib2?sig=ok")).unwrap();
    assert!(store.used_sidecar());
    assert_eq!(store.entry_count(), 3);

    let h = store.hierarchy();
    let v_sel = select_variable(h, None, Some("VGRD_isobaricInhPa")).unwrap();
    let wb = run_async(read_chunk_window_with_slices_and_caps(
        &store,
        &v_sel.store_prefix,
        v_sel.meta,
        &v_sel.dims,
        &[(0, 0), (1, 0)],
        0,
        0,
        2,
        2,
        4,
        &ZarrCaps::default(),
    ))
    .unwrap();
    let band = wb.blocks[0].as_ref().unwrap();
    assert_eq!(band.data.get_f32(0), -3.0);
    assert_eq!(band.data.get_f32(3), 3.0);

    // ECMWF `.index` parsing check
    let ecmwf_idx = format!(
        "{{\"param\":\"u\",\"levtype\":\"pl\",\"levelist\":\"500\",\"step\":\"6\",\"_offset\":0,\"_length\":{}}}\n\
         {{\"param\":\"t\",\"levtype\":\"pl\",\"levelist\":\"500\",\"step\":\"6\",\"_offset\":{off_t},\"_length\":{}}}\n",
        msg_uv.len(),
        msg_t.len()
    );
    let ecmwf_entries = parse_ecmwf_index(&ecmwf_idx, "ecmwf.index").unwrap();
    assert_eq!(ecmwf_entries.len(), 2);
    assert_eq!(ecmwf_entries[0].level_dim.as_deref(), Some("isobaricInhPa"));
    assert_eq!(ecmwf_entries[0].level_value, Some(500.0));

    // DoS cap: oversized Ni * Nj in Section 3 refuses before allocation.
    let mut bad_s3 = s3.clone();
    bad_s3[30..34].copy_from_slice(&100_000u32.to_be_bytes());
    bad_s3[34..38].copy_from_slice(&100_000u32.to_be_bytes());
    let err = crate::grib2::parse_section3(&bad_s3, "huge").unwrap_err();
    assert!(matches!(err, ZarrError::CapExceeded { kind: "grib2_grid_points", .. }));

    // Direct decode_chunk_bytes test for submessage 0 vs 1
    let u_sel = select_variable(h, None, Some("UGRD_isobaricInhPa")).unwrap();
    let decoded_u = decode_chunk_bytes(u_sel.meta, &msg_uv, "UGRD_isobaricInhPa/c/0/0/0/0").unwrap();
    assert_eq!(f32::from_ne_bytes(decoded_u[0..4].try_into().unwrap()), 11.0);
    let _ = parse_noaa_idx(&idx_text, "test").unwrap();
    let _ = BTreeMap::<String, String>::new();
    let _ = ZarrStore::is_remote_store(&store);
}

#[test]
fn templates_3_1_3_40_3_90_metadata_and_scan_message_cap() {
    // Template 3.1 (Rotated Lat/Lon): emits CF rotated_latitude_longitude metadata
    let mut b31 = Vec::new();
    b31.push(0);
    b31.extend_from_slice(&4u32.to_be_bytes());
    b31.extend_from_slice(&[0, 0]);
    b31.extend_from_slice(&1u16.to_be_bytes());
    b31.push(6);
    b31.extend_from_slice(&[0; 15]);
    b31.extend_from_slice(&2u32.to_be_bytes());
    b31.extend_from_slice(&2u32.to_be_bytes());
    b31.extend_from_slice(&0u32.to_be_bytes());
    b31.extend_from_slice(&0u32.to_be_bytes());
    b31.extend_from_slice(&encode_i32_sm(-10_000_000));
    b31.extend_from_slice(&encode_i32_sm(-10_000_000));
    b31.push(0);
    b31.extend_from_slice(&encode_i32_sm(10_000_000));
    b31.extend_from_slice(&encode_i32_sm(10_000_000));
    b31.extend_from_slice(&1_000_000u32.to_be_bytes());
    b31.extend_from_slice(&1_000_000u32.to_be_bytes());
    b31.push(0x40);
    b31.extend_from_slice(&encode_i32_sm(-39_250_000));
    b31.extend_from_slice(&encode_i32_sm(18_000_000));
    b31.extend_from_slice(&0.0_f32.to_be_bytes());
    let g31 = crate::grib2::parse_section3(&wrap_section(3, &b31), "3.1").unwrap();
    let (gm31, _, _) = g31.to_cf_coords_and_crs().unwrap();
    assert_eq!(gm31["grid_mapping_name"], "rotated_latitude_longitude");

    // Template 3.90 (Geostationary): emits CF geostationary metadata
    let mut b390 = Vec::new();
    b390.push(0);
    b390.extend_from_slice(&4u32.to_be_bytes());
    b390.extend_from_slice(&[0, 0]);
    b390.extend_from_slice(&90u16.to_be_bytes());
    b390.push(6);
    b390.extend_from_slice(&[0; 15]);
    b390.extend_from_slice(&2u32.to_be_bytes());
    b390.extend_from_slice(&2u32.to_be_bytes());
    b390.extend_from_slice(&encode_i32_sm(0));
    b390.extend_from_slice(&encode_i32_sm(-75_000_000));
    b390.push(0);
    b390.extend_from_slice(&1000u32.to_be_bytes());
    b390.extend_from_slice(&1000u32.to_be_bytes());
    b390.extend_from_slice(&encode_i32_sm(500));
    b390.extend_from_slice(&encode_i32_sm(500));
    b390.push(0);
    b390.extend_from_slice(&0u32.to_be_bytes());
    b390.extend_from_slice(&6_610_700u32.to_be_bytes());
    let g390 = crate::grib2::parse_section3(&wrap_section(3, &b390), "3.90").unwrap();
    let (gm390, _, _) = g390.to_cf_coords_and_crs().unwrap();
    assert_eq!(gm390["grid_mapping_name"], "geostationary");

    // Template 3.40 (Gaussian Lat/Lon): computes symmetric Gauss-Legendre latitudes
    let mut b340 = Vec::new();
    b340.push(0);
    b340.extend_from_slice(&8u32.to_be_bytes());
    b340.extend_from_slice(&[0, 0]);
    b340.extend_from_slice(&40u16.to_be_bytes());
    b340.push(6);
    b340.extend_from_slice(&[0; 15]);
    b340.extend_from_slice(&2u32.to_be_bytes());
    b340.extend_from_slice(&4u32.to_be_bytes()); // Nj = 4 (2 parallels per hemisphere)
    b340.extend_from_slice(&0u32.to_be_bytes());
    b340.extend_from_slice(&0u32.to_be_bytes());
    b340.extend_from_slice(&encode_i32_sm(59_444_408));
    b340.extend_from_slice(&encode_i32_sm(0));
    b340.push(0);
    b340.extend_from_slice(&encode_i32_sm(-59_444_408));
    b340.extend_from_slice(&encode_i32_sm(90_000_000));
    b340.extend_from_slice(&90_000_000u32.to_be_bytes());
    b340.extend_from_slice(&2u32.to_be_bytes()); // N = 2
    b340.push(0);
    let g340 = crate::grib2::parse_section3(&wrap_section(3, &b340), "3.40").unwrap();
    let (_, lats, _) = g340.to_cf_coords_and_crs().unwrap();
    assert_eq!(lats.len(), 4);
    assert!((lats[0] + lats[3]).abs() < 1e-10);
    assert!((lats[1] + lats[2]).abs() < 1e-10);
    assert!(lats[0] > 50.0 && lats[1] > 10.0);

    // Sidecar-less scan cap (> MAX_GRIB2_SCAN_MESSAGES = 4096) refuses cleanly
    let s1 = build_sec1(2026, 4, 15, 0);
    let s3 = build_sec3_latlon(2, 2, 10_000_000, 0, 1_000_000, 1_000_000, 0);
    let s4 = build_sec4_pdt0(0, 0, 0, 1, 0);
    let s5 = build_sec5_simple(4, 0.0, 0, 0, 8);
    let s6 = build_sec6(255, &[]);
    let s7 = build_sec7(&[1, 2, 3, 4]);
    let one_msg = assemble_grib2_message(0, &[&s1, &s3, &s4, &s5, &s6, &s7]);
    let mut big = Vec::with_capacity(one_msg.len() * (crate::grib2::MAX_GRIB2_SCAN_MESSAGES + 1));
    for _ in 0..=crate::grib2::MAX_GRIB2_SCAN_MESSAGES {
        big.extend_from_slice(&one_msg);
    }
    let mut mem = MemoryStore::new();
    mem.insert("too_many.grib2", big);
    let err = run_async(Grib2Store::open(mem, "too_many.grib2")).err().unwrap();
    assert!(matches!(err, ZarrError::CapExceeded { kind: "grib2_scan_messages", .. }), "{err}");
}
