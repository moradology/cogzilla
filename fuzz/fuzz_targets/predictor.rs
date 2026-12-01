//! TIFF predictor reconstruction (AVX2 and NEON kernels with scalar tails) against a
//! plain reference written here, and encode followed by decode against the input.
//!
//! Widths run from 1 to 80 so every vector width, its remainder and each band stride
//! (1 to 5 samples per pixel) is reached.
#![no_main]

use cogzilla_codec::predictor::{
    encode_predictor2_le, encode_predictor3_f32, reconstruct_predictor3, reconstruct_u8,
    reconstruct_u16,
};
use cogzilla_codec::{BandData, ByteOrder, DecodedBand};
use libfuzzer_sys::fuzz_target;

/// Sample `i` of a decoded band as bits that compare exactly.
fn sample(band: &DecodedBand, i: usize) -> u64 {
    match &band.data {
        BandData::F32(s) => {
            let v = s.as_slice()[i];
            if v.is_nan() { u64::MAX } else { u64::from(v.to_bits()) }
        }
        BandData::F64(s) => s[i].to_bits(),
        BandData::U16 { data, .. } => u64::from(data[i]),
        BandData::U8 { data, .. } => u64::from(data[i]),
        BandData::RgbU8Channel { rgb, channel, .. } => u64::from(rgb[i * 3 + *channel as usize]),
        other => panic!("unexpected band storage {other:?}"),
    }
}

fn f32_bits(v: f32) -> u64 {
    if v.is_nan() { u64::MAX } else { u64::from(v.to_bits()) }
}

/// As [`sample`] for a whole-number reference value, whatever storage the decoder chose.
fn whole_bits(band: &DecodedBand, v: u16) -> u64 {
    match &band.data {
        BandData::F32(_) => f32_bits(f32::from(v)),
        BandData::F64(_) => f64::from(v).to_bits(),
        _ => u64::from(v),
    }
}

fn check(what: &str, shape: (usize, usize, usize), bands: &[DecodedBand], want: impl Fn(&DecodedBand, usize, usize) -> u64) {
    let (w, h, n) = shape;
    assert_eq!(bands.len(), n, "{what} {shape:?}: band count");
    for (b, band) in bands.iter().enumerate() {
        assert_eq!(band.data.len(), w * h, "{what} {shape:?}: band {b} length");
        for i in 0..w * h {
            let got = sample(band, i);
            let exp = want(band, b, i);
            assert!(
                got == exp,
                "{what} {shape:?}: band {b} sample {i} (x={}, y={}) is {got:#x}, reference {exp:#x}",
                i % w,
                i / w,
            );
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let kind = data[0] % 6;
    let w = usize::from(data[1] % 80) + 1;
    let h = usize::from(data[2] % 3) + 1;
    let n = usize::from(data[3] % 5) + 1;
    let shape = (w, h, n);
    let (tw, th) = (w as u32, h as u32);
    let body = &data[4..];
    let fill = |len: usize| -> Vec<u8> {
        (0..len).map(|i| if body.is_empty() { 0 } else { body[i % body.len()] }).collect()
    };

    match kind {
        // Predictor 3 on float32: undo the byte differencing, then gather the four planes.
        0 => {
            let row = w * n * 4;
            let raw = fill(row * h);
            let mut plain = raw.clone();
            for line in plain.chunks_exact_mut(row) {
                for i in n..row {
                    line[i] = line[i].wrapping_add(line[i - n]);
                }
            }
            let mut input = raw;
            let Ok(bands) = reconstruct_predictor3(&mut input, tw, th, n, None) else {
                panic!("predictor 3 {shape:?}: refused a tile of the right size");
            };
            check("predictor 3", shape, &bands, |_, b, i| {
                let (x, y) = (i % w, i / w);
                let line = &plain[y * row..(y + 1) * row];
                let s = x * n + b;
                let spr = w * n;
                f32_bits(f32::from_be_bytes([line[s], line[spr + s], line[2 * spr + s], line[3 * spr + s]]))
            });
        }
        // Predictor 3 encode then decode gives the floats back.
        1 => {
            let original = fill(w * n * 4 * h);
            let mut buf = original.clone();
            encode_predictor3_f32(&mut buf, tw, th, n).expect("encode predictor 3");
            let bands = reconstruct_predictor3(&mut buf, tw, th, n, None).expect("decode predictor 3");
            check("predictor 3 round trip", shape, &bands, |_, b, i| {
                let o = (i * n + b) * 4;
                f32_bits(f32::from_le_bytes([original[o], original[o + 1], original[o + 2], original[o + 3]]))
            });
        }
        // Predictor 2 on uint8.
        2 => {
            let row = w * n;
            let raw = fill(row * h);
            let mut plain = raw.clone();
            for line in plain.chunks_exact_mut(row) {
                for i in n..row {
                    line[i] = line[i].wrapping_add(line[i - n]);
                }
            }
            let Ok(bands) = reconstruct_u8(&raw, tw, th, n, true, None) else {
                panic!("predictor 2 uint8 {shape:?}: refused a tile of the right size");
            };
            check("predictor 2 uint8", shape, &bands, |band, b, i| whole_bits(band, u16::from(plain[i * n + b])));
        }
        // Predictor 2 on uint16, both byte orders.
        3 | 4 => {
            let order = if kind == 3 { ByteOrder::Little } else { ByteOrder::Big };
            let raw = fill(w * n * 2 * h);
            let mut plain: Vec<u16> = raw
                .chunks_exact(2)
                .map(|c| match order {
                    ByteOrder::Little => u16::from_le_bytes([c[0], c[1]]),
                    ByteOrder::Big => u16::from_be_bytes([c[0], c[1]]),
                })
                .collect();
            for line in plain.chunks_exact_mut(w * n) {
                for i in n..w * n {
                    line[i] = line[i].wrapping_add(line[i - n]);
                }
            }
            let Ok(bands) = reconstruct_u16(&raw, tw, th, n, order, true, None) else {
                panic!("predictor 2 uint16 {shape:?}: refused a tile of the right size");
            };
            check("predictor 2 uint16", shape, &bands, |band, b, i| whole_bits(band, plain[i * n + b]));
        }
        // Predictor 2 encode then decode, uint8 and uint16.
        _ => {
            let wide = body.first().is_some_and(|b| b & 1 == 1);
            let bps = if wide { 2 } else { 1 };
            let original = fill(w * n * bps * h);
            let mut buf = original.clone();
            encode_predictor2_le(&mut buf, tw, th, n, bps).expect("encode predictor 2");
            let bands = if wide {
                reconstruct_u16(&buf, tw, th, n, ByteOrder::Little, true, None)
            } else {
                reconstruct_u8(&buf, tw, th, n, true, None)
            }
            .expect("decode predictor 2");
            check("predictor 2 round trip", shape, &bands, |band, b, i| {
                let o = (i * n + b) * bps;
                let v = if wide { u16::from_le_bytes([original[o], original[o + 1]]) } else { u16::from(original[o]) };
                whole_bits(band, v)
            });
        }
    }
});
